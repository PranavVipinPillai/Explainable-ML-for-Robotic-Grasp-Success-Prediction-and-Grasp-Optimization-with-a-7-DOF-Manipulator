"""Procedural object library (stand-in for GraspGen's Objaverse meshes).

Every object is stored as a convex, centred, metre-scale .obj so that the
geometry used for features is *exactly* the geometry PyBullet collides with.
"""
import glob
import json
import os

import numpy as np
import pybullet_data
import trimesh


def _blob(path, rng):
    m = trimesh.load(path, force="mesh")
    return m.convex_hull


def _box(rng):
    return trimesh.creation.box(extents=rng.uniform(0.3, 1.0, size=3))


def _cylinder(rng):
    return trimesh.creation.cylinder(radius=rng.uniform(0.2, 0.5), height=rng.uniform(0.4, 1.0), sections=24)


def _ellipsoid(rng):
    m = trimesh.creation.icosphere(subdivisions=2)
    m.apply_scale(rng.uniform(0.3, 1.0, size=3))
    return m


def build_object_library(out_dir, n_blobs=160, n_box=40, n_cyl=25, n_ell=15, seed=0, blob_start=0, prefix="obj"):
    """Create meshes + metadata. Returns list of dicts."""
    shuffle_rng = np.random.default_rng(0)   # fixed: blob order is identical for every library
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    blob_files = sorted(glob.glob(os.path.join(pybullet_data.getDataPath(), "random_urdfs", "*", "*.obj")))
    shuffle_rng.shuffle(blob_files)
    # blob_start > 0 draws meshes that were never used in the training library
    specs = [("blob", f) for f in blob_files[blob_start:blob_start + n_blobs]]
    specs += [("box", None)] * n_box + [("cylinder", None)] * n_cyl + [("ellipsoid", None)] * n_ell

    meta = []
    for i, (kind, src) in enumerate(specs):
        if kind == "blob":
            m = _blob(src, rng)
        elif kind == "box":
            m = _box(rng)
        elif kind == "cylinder":
            m = _cylinder(rng)
        else:
            m = _ellipsoid(rng)
        # scale so that the largest extent is 4-18 cm (some objects become too wide for the 8 cm jaw)
        target = rng.uniform(0.04, 0.16)
        scale = target / m.extents.max()
        mn = m.extents.min() * scale
        # keep ~10% deliberately ungraspable (every axis wider than the jaw); shrink the rest
        if mn > 0.07 and rng.random() > 0.10:
            scale *= rng.uniform(0.03, 0.07) / mn
        m.apply_scale(scale)
        m.apply_translation(-m.center_mass)
        m = m.convex_hull
        oid = f"{prefix}_{i:04d}"
        path = os.path.join(out_dir, f"{oid}.obj")
        m.export(path)
        meta.append({"object_id": oid, "kind": kind, "mesh": os.path.basename(path), "scale": float(scale),
                     "source": os.path.basename(src) if src else kind})
    with open(os.path.join(out_dir, "objects.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return load_meta(os.path.join(out_dir, "objects.json"))


def load_meta(json_path):
    """Read objects.json and make every mesh path valid on THIS computer.
    Meshes of the procedural library live next to objects.json, so a stored path that does
    not exist here (e.g. written on another machine) is resolved by file name in that folder."""
    folder = os.path.dirname(os.path.abspath(json_path))
    meta = json.load(open(json_path))
    for m in meta:
        p = m["mesh"]
        if not os.path.isfile(p):
            local = os.path.join(folder, os.path.basename(p.replace("\\", "/")))
            if os.path.isfile(local):
                m["mesh"] = local
    return meta


def load_mesh(path, scale=1.0):
    m = trimesh.load(path, force="mesh")
    if scale != 1.0:
        m.apply_scale(scale)
    return m
