"""Positive interpolation of complete electron-cascade emission measures.

At neighboring energies let X_i be the random emission measure and mu_i its
mean total mass. At an intermediate energy, mu is the linear mean mass.
Choose i with probability w_i*mu_i/mu and use X_i*mu/mu_i. This preserves
every linearly interpolated first moment, while interpolating fluctuations
relative to the mean instead of inventing a mixture of different energies.
A homogeneous moment of degree p is mu**(p-1) sum_i w_i F_i/mu_i**(p-1).
The zero-light probability has degree zero. Positivity and all moment
inequalities follow from the explicit positive mixture, not from clipping.
"""

import numpy as np

MODE = "photon_weighted_normalized_v1"

def prepare(points, grid, mean_mass):
    """Share fixed brackets among scalar, angular and family source moments."""
    points = np.asarray(points, dtype=float)
    grid = np.asarray(grid, dtype=float)
    mean_mass = np.asarray(mean_mass, dtype=float)
    if (
        grid.ndim != 1 or len(grid) < 2 or mean_mass.shape != grid.shape or np.any(np.diff(grid) <= 0)
        or np.any(mean_mass <= 0) or np.any(~np.isfinite(mean_mass)) or np.any(~np.isfinite(points))
    ):
        raise ValueError("Invalid positive cascade interpolation grid")
    if np.any(points < grid[0]) or np.any(points > grid[-1]):
        raise ValueError("Cascade source grid does not cover the physical transfer")
    index = np.minimum(np.searchsorted(grid, points, side="right") - 1, len(grid) - 2)
    fraction = (points - grid[index]) / (grid[index + 1] - grid[index])
    mu = np.interp(points, grid, mean_mass)

    def interpolate(values, degree=1):
        values = np.asarray(values)
        if values.shape[0] != len(grid) or degree not in (0, 1, 2, 3):
            raise ValueError("Invalid cascade moment values or homogeneous degree")
        extra = (None, ) * (values.ndim - 1)
        a = mean_mass[index][(..., ) + extra]
        b = mean_mass[index + 1][(..., ) + extra]
        mass = mu[(..., ) + extra]
        w = fraction[(..., ) + extra]
        q = degree - 1
        first, last = values[index], values[index + 1]
        if degree == 1:
            # Retain np.interp slope-first arithmetic for all physical means.
            if values.ndim == 1:
                return np.interp(points, grid, values)
            result = (
                first + (last - first) / (grid[index + 1] - grid[index])[(..., ) + extra] *
                (points - grid[index])[(..., ) + extra]
            )
        else:
            result = mass**q * ((1 - w) * first / a**q + w * last / b**q)
        result = np.where((points == grid[index])[(..., ) + extra], first, result)
        return np.where((points == grid[-1])[(..., ) + extra], values[-1], result)

    return interpolate

def enabled(table):
    return str(table.get("cascade_interpolation", "")) == MODE
