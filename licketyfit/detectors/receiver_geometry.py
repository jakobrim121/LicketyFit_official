"""Match receiver-atlas PMTs to a detector without relying on row order.

A fixed, geometry-only neighborhood for primary-light support.
"""

from itertools import product
import numpy as np
from numba import njit
from scipy.spatial import cKDTree

@njit(cache=True)
def expand_neighborhood(supported, offsets, neighbors):
    """Mark neighbors of the original support, without recursively expanding."""
    expanded = supported.copy()
    for receiver in range(len(supported)):
        if supported[receiver]:
            for edge in range(offsets[receiver], offsets[receiver + 1]):
                expanded[neighbors[edge]] = True
    return np.flatnonzero(expanded).astype(np.int32)

class ReceiverNeighbors:
    def __init__(self, positions, radius_mm=100.0):
        groups = cKDTree(positions).query_ball_point(positions, float(radius_mm))
        # Store the variable-length neighbor lists in a single flat array.
        # Receiver i owns neighbors[offsets[i]:offsets[i+1]]. This avoids
        # thousands of Python indexing operations in each optical hypothesis.
        self.offsets = np.r_[0, np.cumsum([len(group) for group in groups])].astype(np.int64)
        self.neighbors = (np.concatenate(groups).astype(np.int32) if len(groups) else np.empty(0, np.int32))

    def expand(self, supported):
        """One neighborhood expansion, not a recursive connected component."""
        return expand_neighborhood(np.asarray(supported, dtype=bool), self.offsets, self.neighbors)

def match_receivers(
    position, normal, stored_position, stored_normal, *, position_tolerance_mm=0.1, normal_tolerance=1e-5
):
    """Return unused atlas rows, or raise if any position/normal pair differs.

    Spatial cells only accelerate the search. Every neighbour is examined, then the actual position and normal are
    checked. Each stored PMT may be used once, so duplicated runtime rows cannot pass as separate channels.
    """
    p, n, tp, tn = (np.asarray(a, dtype=np.float64) for a in (position, normal, stored_position, stored_normal))
    if (
        p.ndim != 2 or p.shape[1] != 3 or n.shape != p.shape or tp.ndim != 2 or tp.shape[1] != 3 or tn.shape != tp.shape
        or len(tp) < len(p) or not all(np.all(np.isfinite(a)) for a in (p, n, tp, tn))
    ):
        raise ValueError("Invalid runtime or atlas PMT geometry")
    if position_tolerance_mm <= 0 or normal_tolerance <= 0:
        raise ValueError("Geometry tolerances must be positive")
    cell_size = max(1.0, 8.0 * position_tolerance_mm)
    cells = {}
    for index, cell in enumerate(np.floor(tp / cell_size).astype(np.int64)):
        cells.setdefault(tuple(int(v) for v in cell), []).append(index)
    used = np.zeros(len(tp), dtype=bool)
    neighbours = tuple(product((-1, 0, 1), repeat=3))
    for i in range(len(p)):
        base = np.floor(p[i] / cell_size).astype(np.int64)
        candidates = []
        for dx, dy, dz in neighbours:
            candidates.extend(cells.get((int(base[0] + dx), int(base[1] + dy), int(base[2] + dz)), ()))
        best, best_metric = -1, np.inf
        for j in candidates:
            if used[j]:
                continue
            position_difference = float(np.max(np.abs(p[i] - tp[j])))
            if position_difference > position_tolerance_mm:
                continue
            normal_difference = float(np.max(np.abs(n[i] - tn[j])))
            if normal_difference > normal_tolerance:
                continue
            metric = (position_difference / position_tolerance_mm + normal_difference / normal_tolerance)
            if metric < best_metric:
                best, best_metric = j, metric
        if best < 0:
            raise ValueError(f"Runtime PMT {i} has no matching atlas position/normal pair")
        used[best] = True
    return np.flatnonzero(~used).astype(np.int64)
