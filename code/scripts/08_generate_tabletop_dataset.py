"""Step 8 - robot-labelled dataset: the Panda arm itself labels every grasp.

The original labels (step 1) come from GraspGen's floating-gripper shake test. Deployment is different:
a 7-DOF Panda picks the object off a table. This script creates labels from the deployment setting:

  for each object (library: 2 random table placements, unseen: 1 placement)
    sample 400 candidate grasps, compute the 38 features + 6 table-aware features
    + the floating-trained model's P (for stacking), run the feasibility checks,
    and EXECUTE every feasible candidate with the arm  ->  label = object lifted (1) / not (0)

Output: data/tabletop_library.csv (training pool) and data/tabletop_unseen.csv (final test only).
usage: python scripts/08_generate_tabletop_dataset.py --workers 2
"""
import argparse, os, sys, time, zlib
from multiprocessing import Pool
import joblib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from graspml.features import ALL, ObjectGeometry, grasp_features
from graspml.objects import load_meta, load_mesh
from graspml.robot import TabletopScene
from graspml.sampling import sample_grasps

ROOT = os.path.join(os.path.dirname(__file__), "..")
from graspml.tabletop import TABLE, object_top, table_features


def run(args):
    metas, placements, n_cand, seed_tag = args
    B = joblib.load(os.path.join(ROOT, "results", "final_model.joblib"))
    S = TabletopScene()
    rows = []
    for m in metas:
        mesh = load_mesh(m["mesh"])
        geo = ObjectGeometry(mesh, m["scale"], apply_scale=False)
        for pl in range(placements):
            rng = np.random.default_rng(zlib.crc32(f"{seed_tag}-{m['object_id']}-{pl}".encode()))
            To = S.place_object(m["mesh"], mesh, rng)
            zmax = object_top(To, mesh)
            Ts = sample_grasps(mesh, n_cand, rng)
            F = grasp_features(geo, Ts)
            Tws = np.einsum("ij,njk->nik", To, Ts)
            TF = table_features(Tws, zmax)
            pf = B["calibrator"].predict(B["model"].predict_proba(F)[:, 1])
            we = F[:, ALL.index("width_exceeds_jaw")]
            for k in range(n_cand):
                ok, reason, qg, qp = S.feasibility(Tws[k], we[k])
                if not ok:
                    continue
                y = S.execute(Tws[k], qp)
                rows.append([m["object_id"], m["kind"], pl, k, *F[k], *TF[k], pf[k], int(y)])
    S.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n_candidates", type=int, default=400)
    ap.add_argument("--library_placements", type=int, default=2)
    a = ap.parse_args()
    cols = ["object_id", "kind", "placement", "cand"] + ALL + TABLE + ["p_float", "robot_success"]
    for name, sub, pls, tag in (("library", "objects", a.library_placements, "lib"), ("unseen", "objects_validation", 1, "uns")):
        meta = load_meta(os.path.join(ROOT, "data", sub, "objects.json"))
        t0 = time.time()
        chunks = [meta[i::a.workers * 6] for i in range(a.workers * 6)]
        with Pool(a.workers) as pool:
            rows = [r for part in pool.map(run, [(c, pls, a.n_candidates, tag) for c in chunks]) for r in part]
        df = pd.DataFrame(rows, columns=cols).sort_values(["object_id", "placement", "cand"])
        df.to_csv(os.path.join(ROOT, "data", f"tabletop_{name}.csv"), index=False)
        print(f"{name}: {len(df)} robot-labelled grasps on {df.object_id.nunique()} objects, "
              f"success {df.robot_success.mean():.3f}, {time.time() - t0:.0f}s", flush=True)
