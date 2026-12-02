"""Exact Legendre integrals over equal-width angular bins."""

from functools import lru_cache
import numpy as np

@lru_cache(maxsize=6)
def bin_basis(n, degree):
    edges = np.linspace(-1.0, 1.0, n + 1)
    p = np.polynomial.legendre.legvander(edges, degree + 1)
    b = np.empty((degree + 1, n))
    b[0] = 0.5
    for ell in range(1, degree + 1):
        b[ell] = 0.5 * np.diff(p[:, ell + 1] - p[:, ell - 1]) / (2 / n)
    b = np.ascontiguousarray(b)
    b.flags.writeable = False
    return b
