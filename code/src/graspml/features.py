"""Feature extraction: grasp pose + object geometry -> tabular features.

Groups (used for the ablation study):
  RAW   : what the slides list as direct inputs - TCP position, 3x3 rotation, object scale
  OBJ   : object-level geometry (oriented-bbox extents, volume, aspect ratio)
  GEOM  : grasp-object relationships that do not depend on the arbitrary object frame
  JAW   : local geometry *between the fingers* from a surface point cloud
Only quantities computable from (mesh, grasp transform) are used - nothing from the
simulator outcome - so there is no label leakage and the same code runs on GraspGen.
"""
import numpy as np
import trimesh

from .geometry import FINGER_THICK, MAX_OPENING, TCP_OFFSET, tcp_of, unit

RAW = ["tcp_x", "tcp_y", "tcp_z"] + [f"r{i}{j}" for i in range(3) for j in range(3)] + ["obj_scale"]
OBJ = ["ext_1", "ext_2", "ext_3", "volume", "aspect_ratio", "min_width_vs_jaw"]
GEOM = ["d_center", "d_center_norm", "tcp_signed_depth", "approach_to_center_cos",
        "approach_pc1", "approach_pc3", "closing_pc1", "closing_pc3", "approach_vs_normal",
        "approach_world_up"]
JAW = ["jaw_frac", "jaw_width", "jaw_width_ratio", "jaw_offset", "jaw_zspan", "jaw_antipodal",
       "palm_collision_pts", "finger_collision_pts", "width_exceeds_jaw"]
ALL = RAW + OBJ + GEOM + JAW
INVARIANT = OBJ + GEOM + JAW   # no raw object-frame coordinates

# finger-pad region along approach (grasp frame z)
Z_PAD_LO, Z_PAD_HI = 0.060, TCP_OFFSET + 0.010


class ObjectGeometry:
    """Pre-computes per-object quantities once."""

    def __init__(self, mesh, scale=1.0, n_points=4096, seed=0, apply_scale=True, convex=True):
        """scale is recorded as the obj_scale feature; it is applied to the mesh only if
        apply_scale (GraspGen meshes are stored unscaled, ours are pre-scaled)."""
        if apply_scale and scale != 1.0:
            mesh = mesh.copy()
            mesh.apply_scale(scale)
        self.mesh = mesh
        self.scale = scale
        self.hull = mesh.convex_hull
        self.center = mesh.center_mass if mesh.is_watertight else mesh.centroid
        obb = mesh.bounding_box_oriented
        ext = np.asarray(obb.primitive.extents)
        order = np.argsort(-ext)
        self.ext = ext[order]
        axes = np.asarray(obb.primitive.transform)[:3, :3][:, order]
        self.pc1, self.pc3 = axes[:, 0], axes[:, 2]
        self.volume = float(abs(mesh.volume)) if mesh.is_watertight else float(self.hull.volume)
        pts, fidx = trimesh.sample.sample_surface_even(mesh, n_points, seed=seed) if hasattr(trimesh.sample, "sample_surface_even") else mesh.sample(n_points, return_index=True)
        if len(pts) < n_points // 2:
            pts, fidx = mesh.sample(n_points, return_index=True, seed=seed)
        self.pts, self.nrm = pts, mesh.face_normals[fidx]
        # half-space description of the hull for a fast signed distance
        self.planes_n = self.hull.face_normals
        self.planes_d = np.einsum("ij,ij->i", self.hull.face_normals, self.hull.triangles[:, 0])

        self.convex = convex
        if not convex:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.pts)

    def signed_depth(self, q):
        """>0 inside, <0 outside.
        convex objects: exact w.r.t. the convex hull (half-space test).
        non-convex objects (real GraspGen / Objaverse meshes, often not watertight): distance to the nearest
        surface sample, signed by that sample's outward normal."""
        if self.convex:
            return -(q @ self.planes_n.T - self.planes_d).max(axis=1)
        d, i = self._tree.query(q)
        side = np.einsum("ij,ij->i", q - self.pts[i], self.nrm[i])
        return np.where(side > 0, -d, d)


def grasp_features(geo: ObjectGeometry, Ts):
    """Ts: (N,4,4) grasps in object frame -> (N, len(ALL)) float array."""
    Ts = np.asarray(Ts, dtype=float)
    N = len(Ts)
    R = Ts[:, :3, :3]
    a = R[:, :, 2]                       # approach
    x = R[:, :, 0]                       # closing axis
    tcp = Ts[:, :3, 3] + a * TCP_OFFSET
    F = {}
    F["tcp_x"], F["tcp_y"], F["tcp_z"] = tcp.T
    for i in range(3):
        for j in range(3):
            F[f"r{i}{j}"] = R[:, i, j]
    F["obj_scale"] = np.full(N, geo.scale)

    e = geo.ext
    F["ext_1"], F["ext_2"], F["ext_3"] = [np.full(N, v) for v in e]
    F["volume"] = np.full(N, geo.volume)
    F["aspect_ratio"] = np.full(N, e[0] / max(e[2], 1e-6))
    F["min_width_vs_jaw"] = np.full(N, e[2] / MAX_OPENING)

    v = geo.center - tcp
    d = np.linalg.norm(v, axis=1)
    F["d_center"] = d
    F["d_center_norm"] = d / (0.5 * e[0])
    F["tcp_signed_depth"] = geo.signed_depth(tcp)
    F["approach_to_center_cos"] = np.einsum("ij,ij->i", a, unit(v))
    F["approach_pc1"] = np.abs(a @ geo.pc1)
    F["approach_pc3"] = np.abs(a @ geo.pc3)
    F["closing_pc1"] = np.abs(x @ geo.pc1)
    F["closing_pc3"] = np.abs(x @ geo.pc3)
    # surface normal at the point the approach ray hits (closest surface point to TCP)
    idx = np.argmin(((geo.pts[None, :, :] - tcp[:, None, :]) ** 2).sum(-1), axis=1)
    F["approach_vs_normal"] = -np.einsum("ij,ij->i", a, geo.nrm[idx])
    F["approach_world_up"] = a[:, 2]     # meaningful when object frames are gravity-aligned

    # ---- local point cloud in the grasp frame
    jaw = {k: np.zeros(N) for k in JAW}
    P, Nn = geo.pts, geo.nrm
    for k in range(N):
        q = (P - Ts[k, :3, 3]) @ R[k]            # points expressed in grasp frame
        qn = Nn @ R[k]
        inslab = np.abs(q[:, 1]) < FINGER_THICK / 2 + 0.005
        inz = (q[:, 2] > Z_PAD_LO) & (q[:, 2] < Z_PAD_HI)
        injaw = inslab & inz & (np.abs(q[:, 0]) < MAX_OPENING / 2)
        jaw["jaw_frac"][k] = injaw.mean()
        if injaw.any():
            qx = q[injaw, 0]
            w = qx.max() - qx.min()
            jaw["jaw_width"][k] = w
            jaw["jaw_offset"][k] = abs(qx.max() + qx.min()) / 2
            jaw["jaw_zspan"][k] = np.ptp(q[injaw, 2])
            jaw["jaw_antipodal"][k] = np.abs(qn[injaw, 0]).mean()
        # whole-object width along the closing axis inside the pad slab (does it fit at all?)
        band = inslab & inz
        if band.any():
            jaw["width_exceeds_jaw"][k] = float(np.ptp(q[band, 0]) > MAX_OPENING)
        palm = (q[:, 2] < Z_PAD_LO) & (q[:, 2] > -0.01) & (np.abs(q[:, 0]) < 0.105) & (np.abs(q[:, 1]) < 0.03)
        fing = inslab & inz & (np.abs(q[:, 0]) >= MAX_OPENING / 2) & (np.abs(q[:, 0]) < MAX_OPENING / 2 + 0.012)
        jaw["palm_collision_pts"][k] = palm.sum()
        jaw["finger_collision_pts"][k] = fing.sum()
    jaw["jaw_width_ratio"] = jaw["jaw_width"] / MAX_OPENING
    F.update(jaw)
    return np.column_stack([F[c] for c in ALL])
