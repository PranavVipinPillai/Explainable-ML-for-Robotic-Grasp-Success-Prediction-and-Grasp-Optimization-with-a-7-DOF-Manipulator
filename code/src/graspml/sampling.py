"""Candidate 6-DOF grasp generation G1..Gn around a mesh (object frame)."""
import numpy as np

from .geometry import TCP_OFFSET, frame_from_approach, make_T, unit


def sample_grasps(mesh, n, rng, frac_surface=0.8):
    """Mixture sampler: surface-normal-guided grasps (+ angular noise) and
    near-uniform grasps around the object, giving both good and bad candidates
    (GraspGen samples uniformly around the mesh; pure uniform gives very few
    positives on small datasets, so we bias towards plausible ones)."""
    n_s = int(round(n * frac_surface))
    pts, fidx = mesh.sample(n_s, return_index=True, seed=int(rng.integers(1 << 31)))
    normals = mesh.face_normals[fidx]
    Ts = []
    for pt, nrm in zip(pts, normals):
        a = -nrm
        ang = min(abs(rng.normal(0, np.deg2rad(25))), np.deg2rad(75))
        perp = unit(np.cross(a, rng.normal(size=3)))
        a = unit(np.cos(ang) * a + np.sin(ang) * perp)
        depth = rng.uniform(-0.02, 0.025)
        tcp = pt + a * depth
        R = frame_from_approach(a, rng.uniform(0, np.pi))
        Ts.append(make_T(R, tcp - a * TCP_OFFSET))
    ext = mesh.extents
    for _ in range(n - n_s):
        a = unit(rng.normal(size=3))
        tcp = mesh.center_mass + rng.normal(0, 0.3, size=3) * ext
        R = frame_from_approach(a, rng.uniform(0, np.pi))
        Ts.append(make_T(R, tcp - a * TCP_OFFSET))
    return np.array(Ts)


def perturb(T, rng, pos_sigma=0.005, ang_sigma_deg=5.0):
    """Small pose perturbation (used for robustness scoring)."""
    w = rng.normal(0, np.deg2rad(ang_sigma_deg), size=3)
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(th, 1e-12)
    dR = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    T2 = T.copy()
    T2[:3, :3] = dR @ T[:3, :3]
    T2[:3, 3] = T[:3, 3] + rng.normal(0, pos_sigma, size=3)
    return T2
