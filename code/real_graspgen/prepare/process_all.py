"""Align each Objaverse mesh to GraspGen's grasp frame using the recorded finger contacts (ICP),
simplify it, and save it. Rejects objects whose contacts don't fit the mesh."""
import json, os, sys, tarfile, time
from multiprocessing import Pool
import numpy as np, trimesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align import align_fast as align

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "processed")
meta = json.load(open(os.path.join(ROOT, "subset", "subset_meta.json")))
paths = json.load(open(os.path.join(ROOT, "meshes", "map_uuid_to_path.json")))

def contacts_for(ids):
    want, out = set(ids), {}
    with tarfile.open(os.path.join(ROOT, "grasp_data", "franka_panda", "shard_000.tar")) as tf:
        for m in tf:
            u = m.name.split(".")[0]
            if u in want and m.name.endswith("grasps.json"):
                d = json.load(tf.extractfile(m)); y = np.array(d["grasps"]["object_in_gripper"])
                c = np.array(d["grasps"]["contact_locations"], dtype=float)[y == 1].reshape(-1, 3)
                c = c[np.isfinite(c).all(1)]
                rng = np.random.default_rng(0)
                out[u] = c[rng.choice(len(c), min(1500, len(c)), replace=False)] if len(c) else c
    return out

def work(args):
    u, c = args
    dst = os.path.join(OUT, u + ".obj")
    if os.path.exists(dst + ".v2.json"):
        return json.load(open(dst + ".v2.json"))
    rec = {"uuid": u, "category": meta[u]["source_file"].split("/")[-2], "split": meta[u]["split"]}
    try:
        t0 = time.time()
        mesh = trimesh.load(os.path.join(ROOT, "meshes", os.path.basename(paths[u].replace("\\", "/"))), force="mesh")
        rec["raw_faces"] = int(len(mesh.faces))
        mesh.apply_scale(meta[u]["scale"]); mesh.apply_translation(-mesh.centroid)
        if len(c) < 50:
            rec["status"] = "too_few_contacts"
        else:
            med, p90, R, t = align(mesh.sample(200000, seed=0), c)
            rec.update(contact_median_mm=float(med * 1000), contact_p90_mm=float(p90 * 1000))
            # contacts map into the mesh frame by x_m = R x_g + t  ->  move the mesh into the grasp frame
            mesh.vertices = (np.asarray(mesh.vertices) - t) @ R
            if len(mesh.faces) > 10000:
                mesh = mesh.simplify_quadric_decimation(face_count=10000)
            mesh.remove_unreferenced_vertices()
            rec["faces"] = int(len(mesh.faces)); rec["extents_cm"] = [round(float(e) * 100, 2) for e in mesh.extents]
            rec["status"] = "ok" if (med < 0.003 and p90 < 0.008) else "rejected_alignment"
            if rec["status"] == "ok":
                mesh.export(dst)
        rec["seconds"] = round(time.time() - t0, 1)
    except Exception as e:
        rec["status"] = "error"; rec["error"] = str(e)[:200]
    json.dump(rec, open(dst + ".v2.json", "w"))
    return rec

def _limit():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1_400_000_000, 1_400_000_000))


def mark(u, status):
    json.dump({"uuid": u, "category": meta[u]["source_file"].split("/")[-2], "split": meta[u]["split"], "status": status},
              open(os.path.join(OUT, u + ".obj.v2.json"), "w"))


if __name__ == "__main__":
    # runs in chunks (the sandbox stops background jobs): results cached per object
    BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 120
    T0 = time.time()
    for f in os.listdir(OUT):          # an object that was running when a previous chunk died: skip it
        if f.endswith(".started"):
            u = f[:-8]
            if not os.path.exists(os.path.join(OUT, u + ".obj.v2.json")):
                mark(u, "skipped_crash")
    ids = [u for u in meta if not os.path.exists(os.path.join(OUT, u + ".obj.v2.json"))]
    print("remaining before this chunk:", len(ids), flush=True)
    C = contacts_for(ids[:120])
    with Pool(2, initializer=_limit, maxtasksperchild=4) as pool:
        i = 0
        while i < len(ids[:120]) and time.time() - T0 < BUDGET:
            batch = ids[i:i + 2]
            for u in batch:
                open(os.path.join(OUT, u + ".started"), "w").close()
            jobs = [(u, pool.apply_async(work, ((u, C.get(u, np.zeros((0, 3)))),))) for u in batch]
            for u, j in jobs:
                try:
                    j.get(timeout=45)
                except Exception as e:
                    if not os.path.exists(os.path.join(OUT, u + ".obj.v2.json")):
                        mark(u, "skipped_" + type(e).__name__)
            i += 2
    left = sum(not os.path.exists(os.path.join(OUT, u + ".obj.v2.json")) for u in meta)
    print("remaining after this chunk:", left, f"({time.time() - T0:.0f}s)", flush=True)
