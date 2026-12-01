"""Table-aware features: only exist once the object rests on a table (world frame, table at z = 0)."""
import numpy as np

from .geometry import TCP_OFFSET
from .robot import _CP

TABLE = ["tcp_height", "approach_down", "closing_horizontal", "obj_height", "tcp_rel_height", "finger_clearance"]


def object_top(To, mesh):
    return float(((To[:3, :3] @ mesh.vertices.T).T + To[:3, 3])[:, 2].max())


def table_features(Tws, mesh_world_zmax):
    a = Tws[:, :3, 2]
    x = Tws[:, :3, 0]
    tcp = Tws[:, :3, 3] + a * TCP_OFFSET
    cps = np.einsum("nij,kj->nki", Tws[:, :3, :3], _CP) + Tws[:, None, :3, 3]
    h = np.full(len(Tws), mesh_world_zmax)
    return np.column_stack([tcp[:, 2], -a[:, 2], 1 - np.abs(x[:, 2]), h, tcp[:, 2] / h, cps[:, :, 2].min(1)])
