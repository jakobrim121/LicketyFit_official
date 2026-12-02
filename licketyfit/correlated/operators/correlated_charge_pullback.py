"""Reverse positive shared-rate factors to physical light and its response.

The count-conditioned selected-charge reverse is batched in the native kernel.
This module differentiates the common variance-matched lognormal mapping.
"""

import numpy as np

def factor_pullback(total, rate_jacobian, score):
    """Reverse variance-matched lognormal factors A = alpha(v)*J/T."""
    relative = np.divide(rate_jacobian, total[:, None], out=np.zeros_like(rate_jacobian), where=total[:, None] > 0.0)
    variance = np.sum(relative**2, axis=1)
    alpha, slope = np.ones_like(variance), np.full_like(variance, -0.25)
    small = variance < 1e-5
    v = variance[small]
    alpha[small] = 1.0 - v / 4.0 + 13 * v * v / 96.0 - 35 * v * v * v / 384.0
    slope[small] = -0.25 + 13 * v / 48.0 - 35 * v * v / 128.0
    v = variance[~small]
    alpha[~small] = np.sqrt(np.log1p(v) / v)
    slope[~small] = 0.5 * alpha[~small] * (1.0 / ((1.0 + v) * np.log1p(v)) - 1.0 / v)
    radial = np.sum(score * relative, axis=1)
    relative_score = (alpha[:, None] * score + 2 * slope[:, None] * relative * radial[:, None])
    jacobian_score = np.divide(
        relative_score, total[:, None], out=np.zeros_like(relative_score), where=total[:, None] > 0.0
    )
    total_score = -np.sum(jacobian_score * relative, axis=1)
    return total_score, jacobian_score
