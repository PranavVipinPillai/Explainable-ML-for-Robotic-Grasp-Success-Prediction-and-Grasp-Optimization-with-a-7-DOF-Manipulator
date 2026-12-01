"""Step 2 - compute features for every grasp -> data/features.csv"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from graspml.features import ALL, ObjectGeometry, grasp_features
from graspml.objects import load_mesh, load_meta

def one(args):
    m, T, synthetic, convex = args
    geo = ObjectGeometry(load_mesh(m["mesh"]), scale=m["scale"], apply_scale=not synthetic, convex=convex)
    return grasp_features(geo, T)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--graspgen", action="store_true", help="meshes are unscaled GraspGen/Objaverse meshes")
    ap.add_argument("--nonconvex", action="store_true", help="real (non-convex, possibly open) meshes: surface-based depth")
    a = ap.parse_args()
    d = np.load(os.path.join(a.data, "grasps.npz"))
    meta = {m["object_id"]: m for m in load_meta(os.path.join(a.data, "objects", "objects.json"))}
    oid = d["object_id"]; T = d["transforms"]; y = d["object_in_gripper"]
    objs = list(dict.fromkeys(oid))
    jobs = [(meta[o], T[oid == o], not a.graspgen, not a.nonconvex) for o in objs]
    t0 = time.time()
    with Pool(a.workers) as p: feats = p.map(one, jobs)
    df = pd.DataFrame(np.concatenate(feats), columns=ALL)
    df.insert(0, "object_id", np.concatenate([[o] * (oid == o).sum() for o in objs]))
    df.insert(1, "kind", df.object_id.map(lambda o: meta[o].get("kind", "")))
    df["object_in_gripper"] = np.concatenate([y[oid == o] for o in objs])
    if "sim_collision" in d: df["sim_collision"] = np.concatenate([d["sim_collision"][oid == o] for o in objs])
    df.to_csv(os.path.join(a.data, "features.csv"), index=False)
    print(df.shape, f"{time.time()-t0:.0f}s"); print(df.describe().T.round(3).to_string())
