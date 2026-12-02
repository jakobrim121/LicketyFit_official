"""Molecular zero-interaction probability and its surviving group index.

This is the inherited seed/indirect-source approximation. The curved primary model uses the separate wavelength-resolved
absorption and Geant4 clock in primary_spectrum.py. Keeping those two uses explicit avoids applying a water loss twice
or silently changing the reference fitter's approximations.

Bilinear molecular survival table; input arrays have already been bounded.

The four-corner sum is deliberately ordered to reproduce the supplied fit. The beta grid can be nonuniform; the distance
grid is uniform.
"""

import ctypes
import numpy as np
from .molecular_spectrum import spectral_arrays, detected_spectrum
import math
from numba import njit

@njit(cache=True, fastmath=True)
def interpolate_survival(beta, distance, beta_grid, distance_grid, survival_table, group_table):
    n = beta.size
    survival = np.empty(n, dtype=np.float64)
    group_index = np.empty(n, dtype=np.float64)
    beta_count = beta_grid.size
    distance_count = distance_grid.size
    distance_origin = distance_grid[0]
    distance_step = (distance_grid[distance_count - 1] - distance_origin) / (distance_count - 1)
    for index in range(n):
        speed = beta[index]
        length = distance[index]
        lo = 0
        hi = beta_count
        while lo < hi:
            mid = (lo + hi) // 2
            if beta_grid[mid] < speed:
                lo = mid + 1
            else:
                hi = mid
        beta_cell = lo - 1
        if beta_cell < 0:
            beta_cell = 0
        elif beta_cell > beta_count - 2:
            beta_cell = beta_count - 2
        beta_step = beta_grid[beta_cell + 1] - beta_grid[beta_cell]
        beta_fraction = ((speed - beta_grid[beta_cell]) / beta_step if beta_step > 0.0 else 0.0)
        distance_coordinate = (length - distance_origin) / distance_step
        distance_cell = int(math.floor(distance_coordinate))
        if distance_cell < 0:
            distance_cell = 0
        elif distance_cell > distance_count - 2:
            distance_cell = distance_count - 2
        distance_fraction = distance_coordinate - distance_cell
        if distance_fraction < 0.0:
            distance_fraction = 0.0
        elif distance_fraction > 1.0:
            distance_fraction = 1.0
        s00 = survival_table[beta_cell, distance_cell]
        s10 = survival_table[beta_cell + 1, distance_cell]
        s01 = survival_table[beta_cell, distance_cell + 1]
        s11 = survival_table[beta_cell + 1, distance_cell + 1]
        g00 = group_table[beta_cell, distance_cell]
        g10 = group_table[beta_cell + 1, distance_cell]
        g01 = group_table[beta_cell, distance_cell + 1]
        g11 = group_table[beta_cell + 1, distance_cell + 1]
        survival[index] = (1.0 - beta_fraction) * (
            (1.0 - distance_fraction) * s00 + distance_fraction * s01
        ) + beta_fraction * ((1.0 - distance_fraction) * s10 + distance_fraction * s11)
        group_index[index] = (1.0 - beta_fraction) * (
            (1.0 - distance_fraction) * g00 + distance_fraction * g01
        ) + beta_fraction * ((1.0 - distance_fraction) * g10 + distance_fraction * g11)
    return (survival, group_index)

FALLBACK_GROUP_INDEX = 1.384730463081079

class DirectSurvival:
    def __init__(self, settings, quantum_efficiency, *, table=None, compiler=None, photon_scattering=True):
        self.settings = settings
        self.quantum_efficiency = quantum_efficiency
        self.photon_scattering = photon_scattering
        self.table = table if photon_scattering else None
        self.arrays = spectral_arrays(settings, quantum_efficiency)
        self.native = None
        if compiler is not None and photon_scattering:
            self.native = compiler.function(
                "direct_survival.cpp", [ctypes.c_int] * 2 + [ctypes.c_void_p] * 11, required=False
            )

    def __call__(self, beta, distance_mm):
        beta, distance = np.broadcast_arrays(
            np.asarray(beta, dtype=np.float64), np.asarray(distance_mm, dtype=np.float64)
        )
        shape = beta.shape
        beta, distance = np.ascontiguousarray(beta.ravel()), np.ascontiguousarray(distance.ravel())
        table = self.table
        if table is not None:
            bg, rg = table.direct_beta, table.direct_distance_mm
            inside = ((beta >= bg[0]) & (beta <= bg[-1]) & (distance >= rg[0]) & (distance <= rg[-1]))
            # Preserve the reference's all-or-none table choice. Mixing table and quadrature values within one call
            # changes its arithmetic.
            if np.all(inside):
                survival, group = interpolate_survival(
                    beta, distance, bg, rg, table.direct_survival, table.direct_group_index
                )
                return survival.reshape(shape), group.reshape(shape)
        if (self.native is not None and np.all(np.isfinite(beta)) and np.all(np.isfinite(distance))):
            survival, group = np.empty(beta.size), np.empty(beta.size)
            arrays = [beta, distance, *self.arrays[:7], survival, group]
            status = self.native(beta.size, self.arrays[0].size, *(ctypes.c_void_p(a.ctypes.data) for a in arrays))
            if status:
                raise RuntimeError(f"Molecular survival kernel failed: {status}")
        else:
            weights, arrays, _ = detected_spectrum(beta, self.settings, self.quantum_efficiency)
            _, _, group_index, rayleigh, raman, _ = arrays
            physical_distance = np.maximum(distance, 0.0)
            arrived = (
                weights * np.exp(-physical_distance[:, None] *
                                 (rayleigh + raman)[None, :] / 1000.0) if self.photon_scattering else weights
            )
            total = np.sum(arrived, axis=1)
            survival = total.copy()
            survival[(np.sum(weights, axis=1) <= 0.0) | (distance <= 0.0)] = 1.0
            group = np.divide(
                np.sum(arrived * group_index[None, :], axis=1), total, out=np.full(total.shape, FALLBACK_GROUP_INDEX),
                where=total > 0.0
            )
            if not self.photon_scattering:
                survival.fill(1.0)
        return survival.reshape(shape), group.reshape(shape)
