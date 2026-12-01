"""Step 1 - build the object library and label candidate grasps in PyBullet.

Produces data/grasps.npz with the SAME schema as the GraspGen loader
(object_id, transforms[N,4,4], object_in_gripper[N], object scale, mesh path),
so every later script runs unchanged on real GraspGen data.

usage: python scripts/01_generate_dataset.py --n_objects 300 --grasps_per_object 150 --workers 2
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from graspml.objects import build_object_library, load_mesh
from graspml.sampling import sample_grasps
from graspml.sim import GraspLabeler


def work(args):
    metas, gpo, seed = args
    rng = np.random.default_rng(seed)
    L = GraspLabeler()
    out = []
    for m in metas:
        mesh = load_mesh(m["mesh"])
        L.load_object(m["mesh"], mesh.volume)
        Ts = sample_grasps(mesh, gpo, rng)
        r = [L.evaluate(T) for T in Ts]
        out.append(dict(object_id=m["object_id"], transforms=Ts,
                        label=np.array([x["label"] for x in r], np.int8),
                        collision=np.array([x["collision"] for x in r], np.int8)))
    L.close()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_objects", type=int, default=300)
    ap.add_argument("--grasps_per_object", type=int, default=150)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    n = a.n_objects
    meta = build_object_library(os.path.join(a.out, "objects"), n_blobs=int(n * .62), n_box=int(n * .16),
                                n_cyl=int(n * .12), n_ell=n - int(n * .62) - int(n * .16) - int(n * .12), seed=a.seed)
    chunks = [meta[i::a.workers * 4] for i in range(a.workers * 4)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = [r for part in pool.map(work, [(c, a.grasps_per_object, a.seed + 1000 + i) for i, c in enumerate(chunks)]) for r in part]
    res.sort(key=lambda r: r["object_id"])
    oid = np.concatenate([[r["object_id"]] * len(r["label"]) for r in res])
    np.savez_compressed(os.path.join(a.out, "grasps.npz"), object_id=oid,
                        transforms=np.concatenate([r["transforms"] for r in res]).astype(np.float32),
                        object_in_gripper=np.concatenate([r["label"] for r in res]),
                        sim_collision=np.concatenate([r["collision"] for r in res]))
    y = np.concatenate([r["label"] for r in res])
    print(f"{len(y)} grasps on {len(res)} objects, success rate {y.mean():.3f}, {time.time()-t0:.0f}s")
