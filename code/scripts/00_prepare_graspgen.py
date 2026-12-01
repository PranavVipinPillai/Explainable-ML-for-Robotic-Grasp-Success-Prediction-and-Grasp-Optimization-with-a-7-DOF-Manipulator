"""Use the REAL NVIDIA GraspGen franka_panda data instead of the PyBullet-generated set.

1. git lfs clone https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GraspGen  (or download 1-2 shards)
2. download the Objaverse meshes for the uuids (GraspGen repo: scripts/download_objects.py) and write
   a json {uuid: "/abs/path/mesh.obj"}  (GraspGen's visualize_dataset.py auto-generates this file)
3. python scripts/00_prepare_graspgen.py --shards <clone>/grasp_data/franka_panda --uuid_to_mesh paths.json
4. python scripts/02_extract_features.py --graspgen   then steps 03-07 exactly as in run_all.sh
   (steps 05/07 use procedurally generated new objects for the arm validation either way)
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from graspml.graspgen_loader import build_subset

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True); ap.add_argument("--uuid_to_mesh", required=True)
    ap.add_argument("--max_objects", type=int, default=500); ap.add_argument("--grasps_per_object", type=int, default=400)
    a = ap.parse_args()
    root = os.path.join(os.path.dirname(__file__), "..", "data"); os.makedirs(os.path.join(root, "objects"), exist_ok=True)
    n, k = build_subset(a.shards, a.uuid_to_mesh, os.path.join(root, "grasps.npz"), a.max_objects, a.grasps_per_object)
    print(f"wrote {n} grasps from {k} GraspGen objects -> data/grasps.npz")
