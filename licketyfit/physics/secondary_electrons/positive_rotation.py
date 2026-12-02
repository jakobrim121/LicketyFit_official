"""Positive, normalized numerical angular projection on SO(3).

This is a resolution-controlled representation, not a scattering process or an energy calibration. A plain finite
harmonic cutoff need not preserve positivity, even when every native charged-step cone has positive mass.

For integer-spin characters chi_j, let
  K(R) = (sum_j c_j chi_j(R))**2 / sum_j c_j**2.
Character orthogonality gives integral K dR = 1; its square gives K >= 0.
The product chi_j chi_k contains chi_l once for |j-k| <= l <= j+k.
Consequently convolution multiplies every component of angular degree l
by the same multiplier below, including signed electric and Stokes moments.
It is a positive mixture of rotations of physical photon/electric pairs.

The c_j below maximize the first-degree multiplier among all such kernels of degree 2*N: they are the principal
eigenvector of the tridiagonal matrix with off-diagonal 1 and diagonal (0,1,...,1). There is no tuned bandwidth. For
every fixed l the multiplier tends to 1 as N tends to infinity. Numerical smoothing errors must still be checked against
native controls.
"""

from functools import lru_cache
import numpy as np

@lru_cache(maxsize=12)
def character_coefficients(degree):
    if not isinstance(degree, int) or degree < 2 or degree % 2:
        raise ValueError("Positive projection needs a positive even degree")
    n = degree // 2
    c = np.sin((np.arange(n + 1) + 0.5) * np.pi / (n + 1.5))
    c /= np.linalg.norm(c)
    c.flags.writeable = False
    return c

@lru_cache(maxsize=12)
def multipliers(degree):
    c = character_coefficients(degree)
    n = len(c) - 1
    j = np.arange(n + 1)
    prefix = np.r_[0.0, np.cumsum(c)]
    weights = np.empty(degree + 1)
    for ell in range(degree + 1):
        low, high = abs(j - ell), np.minimum(n, j + ell)
        valid = low <= high
        weights[ell] = np.dot(c[valid], prefix[high[valid] + 1] - prefix[low[valid]]) / (2 * ell + 1)
    # The exact zeroth multiplier is one. Writing it exactly preserves every source mass bit for bit; it is not a fitted
    # normalization.
    assert abs(weights[0] - 1.0) < 1e-13
    weights[0] = 1.0
    assert np.all((weights >= 0.0) & (weights <= 1.0))
    exact_first = (1 + 2 * np.cos(np.pi / (n + 1.5))) / 3
    assert abs(weights[1] - exact_first) < 1e-13
    weights.flags.writeable = False
    return weights
