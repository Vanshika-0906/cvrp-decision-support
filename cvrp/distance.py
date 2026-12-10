from __future__ import annotations

import math
import numpy as np

from cvrp.models import CVRPInstance


def euc_2d_edge(x1: float, y1: float, x2: float, y2: float) -> int:
    """Compute TSPLIB EUC_2D integer edge distance: floor(sqrt(dx^2 + dy^2) + 0.5)."""
    return math.floor(math.hypot(x1 - x2, y1 - y2) + 0.5)


def build_euc_2d_matrix(instance: CVRPInstance) -> np.ndarray:
    """Build an N x N int64 EUC_2D distance matrix indexed by 0-based node index."""
    if instance.edge_weight_type.upper() != "EUC_2D":
        raise ValueError(
            f"Unsupported EDGE_WEIGHT_TYPE '{instance.edge_weight_type}'; expected EUC_2D."
        )
    coords_arr = np.array(
        [instance.coords[nid] for nid in instance.idx_to_id],
        dtype=np.float64,
    )
    dx = coords_arr[:, 0:1] - coords_arr[:, 0:1].T
    dy = coords_arr[:, 1:2] - coords_arr[:, 1:2].T
    dist = np.floor(np.hypot(dx, dy) + 0.5).astype(np.int64)
    np.fill_diagonal(dist, 0)
    return dist
