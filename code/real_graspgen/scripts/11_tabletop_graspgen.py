"""Step 11 (real objects) - robot-labelled tabletop data on GraspGen objects.

Candidates are GraspGen's own grasp proposals (400 per object), so the setting mirrors deployment:
a generator proposes grasps, our model chooses. For each table placement every candidate gets the
38 features + 6 table features + the floating model's P; feasibility is checked; then
  train-split objects: a random subset of feasible candidates is executed (unbiased labels, bounded cost)
  valid-split objects: EVERY feasible candidate is executed (so any model's top pick can be scored).
"""
import argparse, json, os, sys, time, zlib
from multiprocessing import Pool
import joblib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from graspml.features import ALL, ObjectGeometry, grasp_features
from graspml.objects import load_mesh
from graspml.robot import TabletopScene
from graspml.tabletop import TABLE, object_top, table_features

ROOT = os.path.join(os.path.dirname(__file__), "..")


CACHE = os.path.join(ROOT, "data", "tabletop_gg_parts")


def run(args):
    metas, placements, max_exec, seed_tag = args
    os.makedirs(CACHE, exist_ok=True)
    B = joblib.load(os.path.join(ROOT, "results", "final_model.joblib"))
    d = np.load(os.path.join(ROOT, "data", "grasps.npz"))
    S = TabletopScene()
    rows = []
    for m in metas:
        part = os.path.join(CACHE, f"{seed_tag}_{m['object_id']}.npy")
        if os.path.exists(part):
            continue
        mrows = []
        Ts = d["transforms"][d["object_id"] == m["object_id"]].astype(np.float64)
        mesh = load_mesh(m["mesh"])
        geo = ObjectGeometry(mesh, 1.0, apply_scale=False, convex=False)
        F = grasp_features(geo, Ts)
        pf = B["calibrator"].predict(B["model"].predict_proba(F)[:, 1])
        we = F[:, ALL.index("width_exceeds_jaw")]
        for pl in range(placements):
            rng = np.random.default_rng(zlib.crc32(f"{seed_tag}-{m['object_id']}-{pl}".encode()))
            try:
                To = S.place_object(m["mesh"], mesh, rng, collision_path=m.get("collision_mesh"))
            except Exception:
                continue
            Tws = np.einsum("ij,njk->nik", To, Ts)
            TF = table_features(Tws, object_top(To, mesh))
            feas = []
            for k in range(len(Ts)):
                ok, reason, qg, qp = S.feasibility(Tws[k], we[k])
                if ok:
                    feas.append((k, qp))
            if max_exec and len(feas) > max_exec:
                feas = [feas[i] for i in sorted(rng.choice(len(feas), max_exec, replace=False))]
            for k, qp in feas:
                y = S.execute(Tws[k], qp)
                mrows.append([m["object_id"], m["kind"], m["split"], pl, k, len(Ts), *F[k], *TF[k], pf[k], int(y)])
        np.save(part, np.array(mrows, dtype=object), allow_pickle=True)
    S.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--split", choices=["train", "valid"], required=True)
    ap.add_argument("--placements", type=int, default=2)
    ap.add_argument("--max_exec", type=int, default=30, help="0 = execute every feasible candidate")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    meta = [m for m in json.load(open(os.path.join(ROOT, "data", "objects", "objects.json"))) if m["split"] == a.split]
    if a.limit:
        meta = meta[: a.limit]
    t0 = time.time()
    chunks = [meta[i::a.workers * 6] for i in range(a.workers * 6)]
    with Pool(a.workers) as pool:
        pool.map(run, [(c, a.placements, a.max_exec, a.split) for c in chunks])
    rows = []
    for m in meta:
        part = os.path.join(CACHE, f"{a.split}_{m['object_id']}.npy")
        if os.path.exists(part):
            rows += [list(r) for r in np.load(part, allow_pickle=True)]
    cols = ["object_id", "kind", "split", "placement", "cand", "n_candidates"] + ALL + TABLE + ["p_float", "robot_success"]
    df = pd.DataFrame(rows, columns=cols).sort_values(["object_id", "placement", "cand"])
    out = os.path.join(ROOT, "data", f"tabletop_gg_{a.split}{'_test' if a.limit else ''}.csv")
    df.to_csv(out, index=False)
    print(f"{a.split}: {len(df)} executed grasps on {df.object_id.nunique()} objects, success {df.robot_success.mean():.3f}, "
          f"{df.groupby(['object_id', 'placement']).size().mean():.1f} executed per placement, {time.time() - t0:.0f}s", flush=True)
