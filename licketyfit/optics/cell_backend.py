"""Fast cell integration with the supplied scalar fallback.

The native kernel projects all eight cell corners together, then sums those corners in order. That final reduction is
deliberately not a BLAS dot product: the supplied speed-up uses this ordering, which can differ in the last bit.
"""

import ctypes
from licketyfit.numerics.native import array_address
import numpy as np
from .receiver_cell_integral import integrate_cells

class CellIntegral:
    def __init__(self, compiler=None):
        self.native = None
        self.fallback_counts = {}
        if compiler is not None:
            self.native = compiler.function(
                "receiver_cells.cpp",
                [ctypes.c_int] * 6 + [ctypes.c_void_p] * 13 + [ctypes.c_double] + [ctypes.c_void_p] * 3, required=False
            )

    def __call__(
        self, rays, x_grid, y_grid, z_grid, moments, reference_attenuation, quadrature_nodes, quadrature_weights
    ):
        grids = (x_grid, y_grid, z_grid)
        shape = tuple(len(grid) for grid in grids) + (3, 7)
        supported = (
            moments.dtype in (np.dtype("float32"), np.dtype("float64")) and moments.flags.c_contiguous
            and moments.shape == shape
        )
        if self.native is not None and supported:
            arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in (*rays[:8], *grids)]
            channel = np.ascontiguousarray(rays[11], dtype=np.int64)
            nodes = np.ascontiguousarray(quadrature_nodes, dtype=np.float64)
            weights = np.ascontiguousarray(quadrature_weights, dtype=np.float64)
            output = np.empty(6)
            status = self.native(
                len(rays[3]), *[len(g) for g in grids], len(nodes), moments.dtype.itemsize,
                *map(array_address, arrays[:8]), array_address(channel), *map(array_address, arrays[8:]),
                array_address(moments), float(reference_attenuation), array_address(nodes), array_address(weights),
                array_address(output)
            )
            if status == 0:
                return (*map(float, output[:4]), int(output[4]), int(output[5]))
            self.fallback_counts[status] = self.fallback_counts.get(status, 0) + 1
        # A negative projected corner requires the complete inherited scalar calculation. It is never clipped away or
        # treated as zero light.
        return integrate_cells(
            tuple(rays), *grids, moments, reference_attenuation, quadrature_nodes, quadrature_weights
        )
