"""Reader for the real NVIDIA GraspGen dataset (franka_panda).

Expected layout after `git clone https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GraspGen`:
    grasp_data/franka_panda/shard_{0..7}.tar    (WebDataset; one json per object uuid)
    splits/franka_panda/{train,valid}_scenes.json
Object meshes are downloaded separately (Objaverse; GraspGen's scripts/download_objects.py)
and mapped uuid -> mesh path in a json file.

Each json: {'object': {'scale': float, ...}, 'grasps': {'transforms': [N,4,4], 'object_in_gripper': [N]}}
GraspGen's Franka frame convention (z approach, x closing) is the convention used throughout this project.
"""
import glob
import io
import json
import os
import tarfile

import numpy as np


def iter_graspgen(shard_dir, max_objects=None, uuids=None):
    """Yield (uuid, scale, transforms[N,4,4], labels[N]) from the WebDataset tar shards
    without needing the `webdataset` package."""
    n = 0
    want = set(uuids) if uuids else None
    for shard in sorted(glob.glob(os.path.join(shard_dir, "*.tar"))):
        with tarfile.open(shard) as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".json"):
                    continue
                uuid = os.path.basename(m.name).split(".")[0]
                if want and uuid not in want:
                    continue
                d = json.load(io.TextIOWrapper(tf.extractfile(m)))
                if "grasps" not in d:          # some shards nest the payload one level deeper
                    d = next(iter(d.values()))
                g = d["grasps"]
                yield (uuid, float(d["object"].get("scale", 1.0)),
                       np.asarray(g["transforms"], dtype=np.float32),
                       np.asarray(g["object_in_gripper"]).astype(np.int8).ravel())
                n += 1
                if max_objects and n >= max_objects:
                    return


def build_subset(shard_dir, uuid_to_mesh_json, out_npz, max_objects=500, grasps_per_object=400, seed=0):
    """Write a manageable subset in the project's common schema (data/grasps.npz).
    Grasps are sub-sampled per object with class balance preserved."""
    rng = np.random.default_rng(seed)
    paths = json.load(open(uuid_to_mesh_json))
    oid, T, y, mesh, scale = [], [], [], {}, {}
    for uuid, s, tr, lab in iter_graspgen(shard_dir, uuids=list(paths)):
        if uuid not in paths or len(lab) == 0:
            continue
        k = min(grasps_per_object, len(lab))
        idx = rng.choice(len(lab), k, replace=False)
        oid += [uuid] * k
        T.append(tr[idx]); y.append(lab[idx])
        mesh[uuid], scale[uuid] = paths[uuid], s
        if len(mesh) >= max_objects:
            break
    np.savez_compressed(out_npz, object_id=np.array(oid), transforms=np.concatenate(T),
                        object_in_gripper=np.concatenate(y))
    meta = [{"object_id": u, "mesh": mesh[u], "scale": scale[u], "kind": "objaverse"} for u in mesh]
    with open(os.path.join(os.path.dirname(out_npz), "objects", "objects.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return len(oid), len(mesh)
