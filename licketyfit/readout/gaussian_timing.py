"""Numerical Gaussian density and prompt-window integrals used by timing.

The density uses the supplied 32769-point lookup table for |z|<8. In the far tail it uses exp directly. Prompt
acceptance uses erfc differences to avoid cancellation when both window endpoints are in the same tail.
"""

import math
import numpy as np
from numba import njit

GAUSSIAN_GRID_SIZE = 32769
GAUSSIAN_SHAPE = np.exp(-0.5 * np.linspace(0.0, 8.0, GAUSSIAN_GRID_SIZE)**2).astype(np.float64)
GAUSSIAN_SHAPE.flags.writeable = False

@njit(cache=True, inline="always")
def density_shape(z):
    """Return exp(-z²/2), without the 1/(sigma sqrt(2 pi)) factor."""
    absolute_z = abs(z)
    if absolute_z >= 8.0:
        if absolute_z >= 38.5:
            return 0.0
        return math.exp(-0.5 * absolute_z * absolute_z)
    coordinate = absolute_z * ((GAUSSIAN_GRID_SIZE - 1) / 8.0)
    index = int(coordinate)
    fraction = coordinate - index
    return GAUSSIAN_SHAPE[index] + fraction * (GAUSSIAN_SHAPE[index + 1] - GAUSSIAN_SHAPE[index])

@njit(cache=True, inline="always")
def interval_probability(lower_z, upper_z):
    """Standard-normal probability between two finite standardized times."""
    if not math.isfinite(lower_z) or not math.isfinite(upper_z) or upper_z <= lower_z:
        return 0.0
    inverse_sqrt_two = 1.0 / math.sqrt(2.0)
    if upper_z <= 0.0:
        return 0.5 * (math.erfc(-upper_z * inverse_sqrt_two) - math.erfc(-lower_z * inverse_sqrt_two))
    if lower_z >= 0.0:
        return 0.5 * (math.erfc(lower_z * inverse_sqrt_two) - math.erfc(upper_z * inverse_sqrt_two))
    return 0.5 * (math.erf(upper_z * inverse_sqrt_two) - math.erf(lower_z * inverse_sqrt_two))

@njit(cache=True, inline="always")
def zero_support_nll(total, occupancy_mixture, prompt_lower, prompt_upper):
    """Continuous zero-light limit of the uniform timing mixture.

    Charge still penalizes an observed hit where the model predicts no light. Its time supplies only the uniform density
    within the selected window.
    """
    if (
        total == 0.0 and occupancy_mixture and math.isfinite(prompt_lower) and math.isfinite(prompt_upper)
        and prompt_upper > prompt_lower
    ):
        return math.log(prompt_upper - prompt_lower)
    return -math.log(1.0e-300)
