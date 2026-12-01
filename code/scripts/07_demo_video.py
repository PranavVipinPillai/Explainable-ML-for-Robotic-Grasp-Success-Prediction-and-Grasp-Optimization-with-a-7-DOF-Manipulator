"""Step 7 - final demo (slide 6): object -> candidate grasps -> P(success) -> feasibility -> G* -> Panda executes.

Searches new objects for an episode that shows the slide-5 situation (highest-P grasp is infeasible,
the selected feasible G* succeeds) and renders it to figures/demo.mp4 (+ demo.gif).
"""
import os, subprocess, sys, json, warnings
import joblib
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from graspml.features import ALL, ObjectGeometry, grasp_features
from graspml.geometry import R_to_quat
from graspml.objects import load_mesh, load_meta
from graspml.robot import TabletopScene
from graspml.sampling import sample_grasps

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG, RES = os.path.join(ROOT, "figures"), os.path.join(ROOT, "results")
W, H = 800, 520
FONT = None
for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
    if os.path.exists(f):
        FONT = ImageFont.truetype(f, 17); SMALL = ImageFont.truetype(f, 13); break
if FONT is None:
    FONT = SMALL = ImageFont.load_default()


def gripper_marker(cid, Tw, rgba, thick=0.003):
    """Visual-only gripper glyph (stem + palm + two fingers) at grasp pose Tw."""
    he = [[thick, thick, 0.033], [0.045, thick, thick], [thick, thick, 0.023], [thick, thick, 0.023]]
    pos = [[0, 0, 0.033], [0, 0, 0.066], [0.042, 0, 0.089], [-0.042, 0, 0.089]]
    vs = p.createVisualShapeArray([p.GEOM_BOX] * 4, halfExtents=he, visualFramePositions=pos, physicsClientId=cid)
    b = p.createMultiBody(0, -1, vs, Tw[:3, 3].tolist(), R_to_quat(Tw[:3, :3]).tolist(), physicsClientId=cid)
    p.changeVisualShape(b, -1, rgbaColor=rgba, physicsClientId=cid)
    return b


def colour(pv):
    c = np.array([0.85, 0.2, 0.2]) * (1 - pv) + np.array([0.15, 0.75, 0.3]) * pv
    return [*c, 0.9]


class Recorder:
    def __init__(self, cid, target):
        self.cid, self.frames, self.caption, self.sub = cid, [], "", ""
        self.target, self.yaw = target, 35

    def snap(self, n=1, spin=0.0):
        for _ in range(n):
            self.yaw += spin
            view = p.computeViewMatrixFromYawPitchRoll(self.target, 0.62, self.yaw, -32, 0, 2, physicsClientId=self.cid)
            proj = p.computeProjectionMatrixFOV(50, W / H, 0.01, 5, physicsClientId=self.cid)
            img = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER, lightDirection=[1, 1, 2],
                                   shadow=1, physicsClientId=self.cid)[2]
            im = Image.fromarray(np.reshape(img, (H, W, 4))[:, :, :3].astype(np.uint8))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, W, 54], fill=(20, 24, 33))
            d.text((14, 8), self.caption, font=FONT, fill=(255, 255, 255))
            d.text((14, 32), self.sub, font=SMALL, fill=(190, 200, 215))
            self.frames.append(im)


if __name__ == "__main__":
    B = joblib.load(os.path.join(RES, "final_model.joblib"))
    model, iso = B["model"], B["calibrator"]
    meta = load_meta(os.path.join(ROOT, "data", "objects_validation", "objects.json"))
    rng = np.random.default_rng(2024)
    S = TabletopScene()
    cid = S.cid
    chosen = None
    for m in meta:
        mesh = load_mesh(m["mesh"])
        To = S.place_object(m["mesh"], mesh, rng)
        Ts = sample_grasps(mesh, 300, rng)
        F = grasp_features(ObjectGeometry(mesh, m["scale"], apply_scale=False), Ts)
        P = iso.predict(model.predict_proba(F)[:, 1])
        we = F[:, ALL.index("width_exceeds_jaw")]
        order = np.argsort(-P)
        feas = {}
        for k in order[:60]:
            feas[k] = S.feasibility(To @ Ts[k], we[k])
        ok = [k for k in order[:60] if feas[k][0]]
        if not ok or feas[order[0]][0] or len(ok) < 5:
            continue
        gstar = ok[0]
        if S.execute(To @ Ts[gstar], feas[gstar][3]) == 1:
            chosen = (m, mesh, To, Ts, P, order, feas, ok, gstar)
            break
    m, mesh, To, Ts, P, order, feas, ok, gstar = chosen
    p.restoreState(S.save, physicsClientId=cid); S.reset_robot()
    R = Recorder(cid, (To[:3, 3] + np.array([-0.08, 0, 0.10])).tolist())
    R.caption, R.sub = "1. New object (never seen in training)", f"{m['kind']}, size " + " x ".join(f"{e*100:.1f}" for e in mesh.extents) + " cm"
    R.snap(24, spin=0.6)
    rest = order[40:]
    show = list(order[:22]) + list(rng.choice(rest, 18, replace=False))
    markers = {k: gripper_marker(cid, To @ Ts[k], colour(P[k])) for k in show}
    R.caption, R.sub = "2. Candidate grasps G1..Gn scored by XGBoost", "colour = predicted P(success): red low  ->  green high"
    R.snap(36, spin=0.6)
    for k in show:
        if not feas.get(k, (False, "not checked"))[0]:
            p.changeVisualShape(markers[k], -1, rgbaColor=[0.55, 0.55, 0.55, 0.35], physicsClientId=cid)
    top = order[0]
    R.caption = "3. Feasibility check: reach / table / collision / width"
    R.sub = f"highest-P grasp (P={P[top]:.2f}) rejected: {feas[top][1]}   |   grey = infeasible"
    R.snap(30, spin=0.6)
    for k in show:
        if k != gstar:
            p.removeBody(markers[k], physicsClientId=cid)
    p.changeVisualShape(markers[gstar], -1, rgbaColor=[0.1, 0.45, 1.0, 1], physicsClientId=cid)
    R.caption, R.sub = "4. G* = argmax P(success) over feasible set F", f"selected grasp P = {P[gstar]:.2f}"
    R.snap(24, spin=0.3)
    p.removeBody(markers[gstar], physicsClientId=cid)
    R.caption, R.sub = "5. Panda executes G*: pre-grasp -> approach -> close -> lift", ""
    out = S.execute(To @ Ts[gstar], feas[gstar][3], record={"every": 6, "cb": lambda: R.snap(1)})
    R.caption, R.sub = ("Result: object lifted - SUCCESS" if out else "Result: FAILED"), f"predicted P={P[gstar]:.2f}"
    R.snap(24, spin=0.5)
    fdir = os.path.join(FIG, "demo_frames"); os.makedirs(fdir, exist_ok=True)
    for i, im in enumerate(R.frames):
        im.save(os.path.join(fdir, f"{i:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", os.path.join(fdir, "%04d.png"),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", os.path.join(FIG, "demo.mp4")], check=True)
    R.frames[0].save(os.path.join(FIG, "demo.gif"), save_all=True, append_images=R.frames[1::2], duration=133, loop=0)
    for idx, name in ((50, "demo_still_candidates.png"), (85, "demo_still_feasibility.png")):
        R.frames[min(idx, len(R.frames) - 1)].save(os.path.join(FIG, name))
    print("demo:", m["object_id"], "frames", len(R.frames), "success", out)
