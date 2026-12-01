import json, tarfile, numpy as np, trimesh, itertools
from scipy.spatial import cKDTree

def rotations24():
    Rs = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[i, p] = s
            if np.isclose(np.linalg.det(R), 1):
                Rs.append(R)
    return Rs

def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca

def align(mesh_pts, contacts, iters=40):
    """Find rigid T (contacts frame -> mesh frame) minimising contact-to-surface distance."""
    tree = cKDTree(mesh_pts)
    best = None
    for R0 in rotations24():
        R, t = R0, mesh_pts.mean(0) - R0 @ contacts.mean(0)
        for _ in range(iters):
            P = contacts @ R.T + t
            d, idx = tree.query(P)
            keep = d < np.percentile(d, 90) + 1e-9
            dR, dt = kabsch(P[keep], mesh_pts[idx[keep]])
            R, t = dR @ R, dR @ t + dt
        d = tree.query(contacts @ R.T + t)[0]
        score = np.median(d)
        if best is None or score < best[0]:
            best = (score, np.percentile(d, 90), R, t)
    return best


def icp(tree, mesh_pts, contacts, R, t, iters):
    for _ in range(iters):
        P = contacts @ R.T + t
        d, idx = tree.query(P)
        keep = d < np.percentile(d, 90) + 1e-9
        dR, dt = kabsch(P[keep], mesh_pts[idx[keep]])
        R, t = dR @ R, dR @ t + dt
    d = tree.query(contacts @ R.T + t)[0]
    return np.median(d), np.percentile(d, 90), R, t


def align_fast(mesh_pts, contacts, seed=0):
    """Coarse: all 24 axis orientations, 300 contacts, 15 iterations. Fine: best 2, all contacts, 50 iterations."""
    tree = cKDTree(mesh_pts)
    rng = np.random.default_rng(seed)
    sub = contacts[rng.choice(len(contacts), min(300, len(contacts)), replace=False)]
    coarse = []
    for R0 in rotations24():
        t0 = mesh_pts.mean(0) - R0 @ sub.mean(0)
        coarse.append(icp(tree, mesh_pts, sub, R0, t0, 15))
    coarse.sort(key=lambda r: r[0])
    fine = [icp(tree, mesh_pts, contacts, r[2], r[3], 50) for r in coarse[:2]]
    return min(fine, key=lambda r: r[0])
