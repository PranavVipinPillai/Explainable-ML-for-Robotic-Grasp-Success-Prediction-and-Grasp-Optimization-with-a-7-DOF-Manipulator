"""Step 10 (real objects) - convex decomposition (V-HACD) so PyBullet simulates non-convex shapes
(handles, cavities) correctly. PyBullet treats each convex part of the output OBJ as one collision shape."""
import json, os, sys
import pybullet as p

ROOT = os.path.join(os.path.dirname(__file__), "..")
if __name__ == "__main__":
    meta = json.load(open(os.path.join(ROOT, "data", "objects", "objects.json")))
    out_dir = os.path.join(ROOT, "data", "objects_vhacd")
    os.makedirs(out_dir, exist_ok=True)
    p.connect(p.DIRECT)
    for i, m in enumerate(meta):
        out = os.path.join(out_dir, m["object_id"] + ".obj")
        if not os.path.exists(out):
            p.vhacd(m["mesh"], out, os.path.join(out_dir, "vhacd.log"), resolution=50000,
                    maxNumVerticesPerCH=64, concavity=0.0025)
        m["collision_mesh"] = out
        if i % 50 == 0:
            print(i, "done", flush=True, file=sys.stderr)
    json.dump(meta, open(os.path.join(ROOT, "data", "objects", "objects.json"), "w"), indent=1)
    print("vhacd finished", len(meta), file=sys.stderr)
