"""Engine behind the localhost app: ML prediction vs PyBullet simulation for one object.

For a chosen object:
  1. place it on the table at a reproducible random pose (seeded by the object id)
  2. generate candidate grasps and predict P(success) for each with the trained XGBoost model
  3. feasibility-check candidates from the highest P down until TOP_K feasible grasps are found
  4. simulate every one of those TOP_K grasps with the 7-DOF Panda  -> grasp-level validation
  5. the best feasible grasp G* is also attempted N_TRIALS times with small execution errors
     (+-3 mm, +-3 deg) -> a simulated success *percentage* to compare with the predicted percentage
Everything here is a plain function so it can run in worker processes (one PyBullet client each).
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zlib

import joblib
import numpy as np
import pybullet as p

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from graspml.features import ALL, ObjectGeometry, grasp_features  # noqa: E402
from graspml.geometry import R_to_quat  # noqa: E402
from graspml.metrics import ece  # noqa: E402
from graspml.objects import load_mesh, load_meta  # noqa: E402
from graspml.robot import TabletopScene  # noqa: E402
from graspml.sampling import perturb, sample_grasps  # noqa: E402
from graspml.tabletop import object_top, table_features  # noqa: E402

APP_DIR = os.path.join(ROOT, "results", "app")
MEDIA = os.path.join(APP_DIR, "media")
RECAL_PATH = os.path.join(APP_DIR, "tabletop_calibrator.joblib")
ROBOT_MODEL_PATH = os.path.join(ROOT, "results", "robot_model.joblib")
REAL_DIR = os.path.join(ROOT, "data_real")   # 407 real GraspGen / Objaverse objects (optional)
THRESHOLD = 0.5            # "ML says success" when P >= 50 %
DEFAULTS = dict(n_candidates=400, top_k=10, n_trials=5, render=False, use_recal=True, model="robot")


def robot_model_available():
    return os.path.exists(ROBOT_MODEL_PATH)


def real_available():
    return os.path.exists(os.path.join(REAL_DIR, "objects.json"))


def _real_meta():
    if "real_meta" not in _CACHE:
        ms = json.load(open(os.path.join(REAL_DIR, "objects.json")))
        for m in ms:
            m["mesh"] = os.path.join(REAL_DIR, m["mesh"])
            m["collision_mesh"] = os.path.join(REAL_DIR, m["collision_mesh"])
            m["real"] = True
        _CACHE["real_meta"] = {m["object_id"]: m for m in ms}
    return _CACHE["real_meta"]


def _real_grasps(object_id):
    if "real_grasps" not in _CACHE:
        d = np.load(os.path.join(REAL_DIR, "grasps.npz"))
        _CACHE["real_grasps"] = (d["object_id"], d["transforms"])
    oid, T = _CACHE["real_grasps"]
    return T[oid == object_id].astype(np.float64)
os.makedirs(MEDIA, exist_ok=True)

_CACHE = {}


# ----------------------------------------------------------------------------- objects
def object_index():
    """All selectable objects with shape, size and which split they belong to (cached on disk)."""
    path = os.path.join(APP_DIR, "objects_index_v2.json")
    if os.path.exists(path):
        return json.load(open(path))
    test_objs = set(joblib.load(os.path.join(ROOT, "results", "final_model.joblib"))["test_objects"])
    out = []
    for group, sub in (("library", "objects"), ("unseen", "objects_validation")):
        for m in load_meta(os.path.join(ROOT, "data", sub, "objects.json")):
            ext = load_mesh(m["mesh"]).extents * 100
            split = "unseen" if group == "unseen" else ("held-out" if m["object_id"] in test_objs else "training")
            out.append(dict(object_id=m["object_id"], group=group, kind=m["kind"], split=split,
                            dims_cm=[round(float(e), 1) for e in ext]))
    if real_available():
        for m in _real_meta().values():
            ext = load_mesh(m["mesh"]).extents * 100
            # 'unseen' = GraspGen's official validation split (never used to train the real robot-trained model)
            out.append(dict(object_id=m["object_id"], group="real", kind=m["kind"],
                            split="unseen" if m["split"] == "valid" else "training",
                            dims_cm=[round(float(e), 1) for e in ext]))
    json.dump(out, open(path, "w"))
    return out


def object_meta(object_id):
    if object_id.startswith("real_"):
        return _real_meta()[object_id]
    sub = "objects_validation" if object_id.startswith("new_") else "objects"
    for m in load_meta(os.path.join(ROOT, "data", sub, "objects.json")):
        if m["object_id"] == object_id:
            return m
    raise KeyError(object_id)


# ----------------------------------------------------------------------------- cached per process
def _bundle(real=False):
    key = "bundle_real" if real else "bundle"
    if key not in _CACHE:
        _CACHE[key] = joblib.load(os.path.join(REAL_DIR, "models", "floating_model.joblib") if real
                                  else os.path.join(ROOT, "results", "final_model.joblib"))
    return _CACHE[key]


def _robot(real=False):
    key = "robot_real" if real else "robot"
    if key not in _CACHE:
        _CACHE[key] = joblib.load(os.path.join(REAL_DIR, "models", "robot_model.joblib") if real else ROBOT_MODEL_PATH)
    return _CACHE[key]


def _recal():
    if not os.path.exists(RECAL_PATH):
        return None
    mt = os.path.getmtime(RECAL_PATH)
    if _CACHE.get("recal_mtime") != mt:
        _CACHE["recal"], _CACHE["recal_mtime"] = joblib.load(RECAL_PATH), mt
    return _CACHE["recal"]


def _scene(gui=False):
    key = "scene_gui" if gui else "scene"
    if key not in _CACHE:
        _CACHE[key] = TabletopScene(gui=gui)
    return _CACHE[key]


def _seed(object_id):
    return zlib.crc32(object_id.encode()) & 0x7FFFFFFF


def wilson(k, n, z=1.96):
    """95 % confidence interval of a success rate measured from n trials."""
    if n == 0:
        return 0.0, 1.0
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return float(max(0, c - h)), float(min(1, c + h))


# ----------------------------------------------------------------------------- core
def _setup(meta, n_candidates, use_recal, gui=False, model="robot"):
    """Deterministic scene + candidates + predictions (identical in DIRECT and GUI processes).
    model="robot":    XGBoost trained on the Panda's own tabletop executions (steps 9 / 11)
    model="floating": XGBoost trained on shake-test labels (procedural objects: optionally recalibrated)
    Real GraspGen objects: candidates are GraspGen's own grasp proposals; V-HACD collision; non-convex features."""
    real = bool(meta.get("real"))
    B = _bundle(real)
    mesh = load_mesh(meta["mesh"])
    geo = ObjectGeometry(mesh, meta["scale"], apply_scale=False, convex=not real)
    rng = np.random.default_rng(_seed(meta["object_id"]))
    S = _scene(gui)
    To = S.place_object(meta["mesh"], mesh, rng, collision_path=meta.get("collision_mesh") if real else None)
    Ts = _real_grasps(meta["object_id"]) if real else sample_grasps(mesh, n_candidates, rng)
    F = grasp_features(geo, Ts)
    p_base = B["calibrator"].predict(B["model"].predict_proba(F)[:, 1])
    if model == "robot" and (real or robot_model_available()):
        R = _robot(real)
        TF = table_features(np.einsum("ij,njk->nik", To, Ts), object_top(To, mesh))
        X = np.column_stack([F, TF, p_base])
        pr = R["model"].predict_proba(X)[:, 1]
        return S, mesh, To, Ts, F, p_base, pr, rng, "robot"
    rec = _recal() if (use_recal and not real) else None
    pr = rec.predict(p_base) if rec is not None else p_base
    return S, mesh, To, Ts, F, p_base, pr, rng, ("tabletop" if rec is not None else "base")


def evaluate_object(object_id, cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    t0 = time.time()
    meta = object_meta(object_id)
    S, mesh, To, Ts, F, p_base, pr, rng, calib = _setup(meta, cfg["n_candidates"], cfg["use_recal"], model=cfg["model"])
    we = F[:, ALL.index("width_exceeds_jaw")]
    order = np.argsort(-pr)

    # feasibility, highest predicted P first
    feas, reasons, top_overall = [], {}, None
    for k in order:
        ok, reason, qg, qp = S.feasibility(To @ Ts[k], we[k])
        if top_overall is None:
            top_overall = dict(cand=int(k), p=float(pr[k]), feasible=bool(ok), reason=reason)
        if not ok:
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            feas.append((int(k), qp))
            if len(feas) >= cfg["top_k"]:
                break
    info = dict(object_id=object_id, kind=meta["kind"], dims_cm=[round(float(e) * 100, 1) for e in mesh.extents],
                n_candidates=int(len(Ts)), real=bool(meta.get("real")), n_checked=int(sum(reasons.values()) + len(feas)),
                rejected=reasons, top_overall=top_overall, calibration=calib,
                mean_p_all=float(pr.mean()))
    if not feas:
        return {**info, "status": "no_feasible", "elapsed_s": round(time.time() - t0, 1),
                "message": "No candidate grasp passed the feasibility checks, so the robot cannot attempt this object."}

    # grasp-level: simulate each of the top-K feasible grasps once (exact pose)
    rows = []
    for rank, (k, qp) in enumerate(feas, 1):
        out = S.execute(To @ Ts[k], qp)
        ml = int(pr[k] >= THRESHOLD)
        rows.append(dict(rank=rank, cand=k, p=float(pr[k]), p_base=float(p_base[k]), ml_says=ml, sim=int(out),
                         match=int(ml == out)))

    # object-level: best grasp G* attempted N times with small execution errors
    k_star, qp_star = feas[0]
    trials = [rows[0]["sim"]]
    for _ in range(cfg["n_trials"] - 1):
        trials.append(attempt_with_error(S, To, Ts[k_star], rng))
    k_succ, n_tr = int(sum(trials)), len(trials)
    lo, hi = wilson(k_succ, n_tr)
    pred = float(pr[k_star])
    res = {**info, "status": "ok",
           "best": dict(cand=k_star, predicted=pred, ml_says=int(pred >= THRESHOLD)),
           "trials": trials, "sim_rate": k_succ / n_tr, "sim_ci": [lo, hi],
           "difference": pred - k_succ / n_tr, "consistent": bool(lo <= pred <= hi),
           "grasps": rows,
           "agreement": float(np.mean([r["match"] for r in rows])),
           "brier": float(np.mean([(r["p"] - r["sim"]) ** 2 for r in rows])),
           "mean_pred_topk": float(np.mean([r["p"] for r in rows])),
           "sim_rate_topk": float(np.mean([r["sim"] for r in rows]))}
    if cfg["render"]:
        try:
            res["video"] = render_episode(S, meta, mesh, To, Ts, pr, feas, k_star, qp_star, res)
        except Exception as e:  # a missing renderer must never break the prediction itself
            res["video_error"] = str(e)
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


EXEC_POS_ERR = 0.002       # m   (1-sigma) execution error of a real arm: calibration + control
EXEC_ANG_ERR = 2.0         # deg (1-sigma)


def attempt_with_error(S, To, T, rng):
    """The robot planned grasp T, but executes it with a small pose error (like a real arm).
    No feasibility re-check: the error happens during execution, physics decides the outcome."""
    Tp = To @ perturb(T, rng, pos_sigma=EXEC_POS_ERR, ang_sigma_deg=EXEC_ANG_ERR)
    pre = Tp.copy()
    pre[:3, 3] -= Tp[:3, 2] * 0.10
    q_pre = S.ik(pre)[0]
    return int(S.execute(Tp, q_pre))


# ----------------------------------------------------------------------------- aggregate validation
def aggregate(results):
    from sklearn.metrics import confusion_matrix, roc_auc_score
    ok = [r for r in results if r.get("status") == "ok"]
    out = dict(n_objects=len(results), n_with_feasible=len(ok), n_no_feasible=len(results) - len(ok))
    if not ok:
        return out
    rows = [g for r in ok for g in r["grasps"]]
    y = np.array([g["sim"] for g in rows]); pp = np.array([g["p"] for g in rows]); yh = (pp >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out["grasp_level"] = dict(
        n_grasps=len(rows), accuracy=float((yh == y).mean()), precision=float(prec), recall=float(rec),
        f1=float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        roc_auc=float(roc_auc_score(y, pp)) if len(set(y)) > 1 else None,
        brier=float(np.mean((pp - y) ** 2)), ece=float(ece(y, pp)),
        mean_predicted=float(pp.mean()), actual_rate=float(y.mean()),
        confusion=dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn)))
    bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(pp, bins) - 1, 0, 9)
    out["reliability"] = [dict(lo=float(bins[b]), hi=float(bins[b + 1]), n=int((idx == b).sum()),
                               predicted=float(pp[idx == b].mean()) if (idx == b).any() else None,
                               actual=float(y[idx == b].mean()) if (idx == b).any() else None) for b in range(10)]
    pred = np.array([r["best"]["predicted"] for r in ok]); sim = np.array([r["sim_rate"] for r in ok])
    out["object_level"] = dict(
        pick_success=float(np.mean([r["trials"][0] for r in ok])),          # first attempt of G*
        mean_predicted=float(pred.mean()), mean_simulated=float(sim.mean()),
        mae=float(np.abs(pred - sim).mean()),
        correlation=float(np.corrcoef(pred, sim)[0, 1]) if pred.std() > 0 and sim.std() > 0 else None,
        consistent_fraction=float(np.mean([r["consistent"] for r in ok])),
        agreement=float(np.mean([r["agreement"] for r in ok])))
    return out


def fit_tabletop_calibration(results):
    """Learn how the model's probabilities map to real tabletop outcomes from 'Test all objects'.
    Reports cross-validated (object-split) before/after numbers, then saves the full fit for later tests."""
    from sklearn.isotonic import IsotonicRegression
    ok = [r for r in results if r.get("status") == "ok"]
    if len(ok) < 10:
        return None
    rng = np.random.default_rng(0)
    ids = np.array([r["object_id"] for r in ok]); rng.shuffle(ids)
    halves = [set(ids[::2]), set(ids[1::2])]
    yb, pb_, pc = [], [], []
    for a, b in ((0, 1), (1, 0)):
        tr = [g for r in ok if r["object_id"] in halves[a] for g in r["grasps"]]
        te = [g for r in ok if r["object_id"] in halves[b] for g in r["grasps"]]
        iso = IsotonicRegression(out_of_bounds="clip").fit([g["p_base"] for g in tr], [g["sim"] for g in tr])
        yb += [g["sim"] for g in te]; pb_ += [g["p_base"] for g in te]; pc += list(iso.predict([g["p_base"] for g in te]))
    yb, pb_, pc = map(np.array, (yb, pb_, pc))
    allg = [g for r in ok for g in r["grasps"]]
    iso = IsotonicRegression(out_of_bounds="clip").fit([g["p_base"] for g in allg], [g["sim"] for g in allg])
    joblib.dump(iso, RECAL_PATH)
    return dict(n_grasps=len(allg), n_objects=len(ok),
                cv_before=dict(ece=float(ece(yb, pb_)), brier=float(np.mean((pb_ - yb) ** 2))),
                cv_after=dict(ece=float(ece(yb, pc)), brier=float(np.mean((pc - yb) ** 2))))


# ----------------------------------------------------------------------------- visuals
def _marker(cid, Tw, rgba, thick=0.003):
    he = [[thick, thick, 0.033], [0.045, thick, thick], [thick, thick, 0.023], [thick, thick, 0.023]]
    pos = [[0, 0, 0.033], [0, 0, 0.066], [0.042, 0, 0.089], [-0.042, 0, 0.089]]
    vs = p.createVisualShapeArray([p.GEOM_BOX] * 4, halfExtents=he, visualFramePositions=pos, physicsClientId=cid)
    b = p.createMultiBody(0, -1, vs, Tw[:3, 3].tolist(), R_to_quat(Tw[:3, :3]).tolist(), physicsClientId=cid)
    p.changeVisualShape(b, -1, rgbaColor=rgba, physicsClientId=cid)
    return b


def _colour(v):
    c = np.array([0.85, 0.2, 0.2]) * (1 - v) + np.array([0.15, 0.75, 0.3]) * v
    return [*c, 0.9]


def render_episode(S, meta, mesh, To, Ts, pr, feas, k_star, qp_star, res, W=560, H=360):
    from PIL import Image, ImageDraw, ImageFont
    cid = S.cid
    font = small = None
    for f in ("arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            font, small = ImageFont.truetype(f, 15), ImageFont.truetype(f, 12)
            break
        except OSError:
            continue
    font = font or ImageFont.load_default(); small = small or font
    frames, state = [], {"cap": "", "sub": "", "yaw": 30.0}
    target = (To[:3, 3] + np.array([-0.08, 0, 0.10])).tolist()

    def snap(n=1, spin=0.0):
        for _ in range(n):
            state["yaw"] += spin
            view = p.computeViewMatrixFromYawPitchRoll(target, 0.62, state["yaw"], -32, 0, 2, physicsClientId=cid)
            proj = p.computeProjectionMatrixFOV(50, W / H, 0.01, 5, physicsClientId=cid)
            img = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=cid)[2]
            im = Image.fromarray(np.reshape(img, (H, W, 4))[:, :, :3].astype(np.uint8))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, W, 46], fill=(20, 24, 33))
            d.text((10, 6), state["cap"], font=font, fill=(255, 255, 255))
            d.text((10, 27), state["sub"], font=small, fill=(190, 200, 215))
            frames.append(im)

    p.restoreState(S.save, physicsClientId=cid); S.reset_robot()
    state["cap"] = f"{meta['object_id']} ({meta['kind']}) on the table"
    state["sub"] = "size " + " x ".join(f"{e * 100:.1f}" for e in mesh.extents) + " cm"
    snap(8, 0.6)
    order = np.argsort(-pr)
    rng = np.random.default_rng(1)
    show = list(order[:25]) + list(rng.choice(order[25:], min(15, len(order) - 25), replace=False))
    feas_set = {k for k, _ in feas}
    marks = {int(k): _marker(cid, To @ Ts[k], _colour(pr[k])) for k in show}
    state["cap"] = f"{len(pr)} candidate grasps scored by the ML model"
    state["sub"] = "colour = predicted P(success): red low -> green high"
    snap(10, 0.6)
    top = res["top_overall"]
    for k, b in marks.items():
        if k not in feas_set and (k == top["cand"] or pr[k] >= pr[k_star]):
            p.changeVisualShape(b, -1, rgbaColor=[0.55, 0.55, 0.55, 0.35], physicsClientId=cid)
    state["cap"] = "Feasibility check (reach / table / collision / width)"
    state["sub"] = ("grey = rejected; highest-P grasp rejected: " + top["reason"]) if not top["feasible"] else "highest-P grasp is feasible"
    snap(8, 0.5)
    for k, b in marks.items():
        if k != k_star:
            p.removeBody(b, physicsClientId=cid)
    if k_star not in marks:
        marks[k_star] = _marker(cid, To @ Ts[k_star], [0.1, 0.45, 1.0, 1])
    p.changeVisualShape(marks[k_star], -1, rgbaColor=[0.1, 0.45, 1.0, 1], physicsClientId=cid)
    state["cap"] = f"Best feasible grasp G*: ML predicts {res['best']['predicted'] * 100:.0f}% success"
    state["sub"] = ""
    snap(8, 0.3)
    p.removeBody(marks[k_star], physicsClientId=cid)
    state["cap"] = "Panda executes G* in PyBullet"
    state["sub"] = "pre-grasp -> approach -> close -> lift 15 cm"
    out = S.execute(To @ Ts[k_star], qp_star, record={"every": 10, "cb": lambda: snap(1)})
    state["cap"] = "Simulation result: " + ("SUCCESS - object lifted" if out else "FAILED - object not lifted")
    state["sub"] = f"ML predicted {res['best']['predicted'] * 100:.0f}%"
    snap(8, 0.4)

    name = f"{meta['object_id']}_{int(time.time())}"
    ff = shutil.which("ffmpeg")
    if ff:
        tmp = os.path.join(MEDIA, name + "_frames")
        os.makedirs(tmp, exist_ok=True)
        for i, im in enumerate(frames):
            im.save(os.path.join(tmp, f"{i:04d}.png"))
        r = subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "12", "-i", os.path.join(tmp, "%04d.png"),
                            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            os.path.join(MEDIA, name + ".mp4")])
        shutil.rmtree(tmp, ignore_errors=True)
        if r.returncode == 0:
            return name + ".mp4"
    frames[0].save(os.path.join(MEDIA, name + ".gif"), save_all=True, append_images=frames[1:], duration=85, loop=0)
    return name + ".gif"


def run_gui_episode(object_id, cfg=None, k_star=None):
    """Separate process: open a live PyBullet window and replay the same scene and grasp at real speed."""
    cfg = {**DEFAULTS, **(cfg or {})}
    meta = object_meta(object_id)
    S, mesh, To, Ts, F, p_base, pr, rng, _ = _setup(meta, cfg["n_candidates"], cfg["use_recal"], gui=True, model=cfg["model"])
    cid = S.cid
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)
    p.resetDebugVisualizerCamera(0.7, 40, -30, (To[:3, 3] + np.array([-0.1, 0, 0.1])).tolist(), physicsClientId=cid)
    we = F[:, ALL.index("width_exceeds_jaw")]
    if k_star is None:
        for k in np.argsort(-pr):
            if S.feasibility(To @ Ts[k], we[k])[0]:
                k_star = int(k)
                break
    ok, _, _, qp = S.feasibility(To @ Ts[k_star], we[k_star])
    p.restoreState(S.save, physicsClientId=cid); S.reset_robot()
    marks = [_marker(cid, To @ Ts[k], _colour(pr[k])) for k in np.argsort(-pr)[:30]]
    txt = p.addUserDebugText(f"{object_id}: {len(pr)} candidates scored by ML", (To[:3, 3] + [0, 0, 0.25]).tolist(),
                             [0, 0, 0], 1.3, physicsClientId=cid)
    time.sleep(3)
    for b in marks:
        p.removeBody(b, physicsClientId=cid)
    star = _marker(cid, To @ Ts[k_star], [0.1, 0.45, 1.0, 1])
    p.removeUserDebugItem(txt, physicsClientId=cid)
    txt = p.addUserDebugText(f"G*: ML predicts {pr[k_star] * 100:.0f}% success", (To[:3, 3] + [0, 0, 0.25]).tolist(),
                             [0, 0, 0.8], 1.3, physicsClientId=cid)
    time.sleep(2.5)
    p.removeBody(star, physicsClientId=cid)
    S.realtime = True
    out = S.execute(To @ Ts[k_star], qp) if ok else 0
    p.removeUserDebugItem(txt, physicsClientId=cid)
    p.addUserDebugText("SUCCESS - object lifted" if out else "FAILED", (To[:3, 3] + [0, 0, 0.3]).tolist(),
                       [0, 0.6, 0] if out else [0.8, 0, 0], 1.6, physicsClientId=cid)
    t_end = time.time() + 8
    while time.time() < t_end and p.isConnected(cid):
        time.sleep(0.1)
    try:
        p.disconnect(cid)
    except Exception:
        pass
