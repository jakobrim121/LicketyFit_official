"""Photoelectron-count probabilities used by the first-photon likelihood.

A measured charge is not an integer photon count. For a predicted mean lambda and a detector response R(q | n), Bayes'
rule gives

    P(n | q, lambda) proportional to lambda**n / n! * R(q | n).

The common exp(-lambda) cancels when the posterior is normalized. The response row is supplied by the detector's charge
model; no IWCD PMT parameters occur in this module. Both WCSim PMT types and a calibrated real-data response can
therefore use the same calculation.
"""

import math

import numpy as np
from numba import njit

@njit(cache=True)
def positive_suffix(values, count):
    """Sum positive finite source masses from the end, preserving sum order.

    Computing the remaining intensity by repeated subtraction from the total can leave a small residual. Fractional
    count powers amplify that residual.
    """
    tail = np.zeros(count + 1, dtype=np.float64)
    for index in range(count - 1, -1, -1):
        value = float(values[index])
        tail[index] = tail[index + 1]
        if math.isfinite(value) and value > 0.0:
            tail[index] += value
    return tail

@njit(cache=True)
def effective_count_first_source_weight(source_mass, later_mass, total_mass, count):
    """Frozen seed-model weight: hi**count - lo**count, computed stably.

    The observed charge divided by output efficiency supplies a fractional effective count in the seed model. Final
    refinement uses the native posterior over integer counts. Keeping these two paths explicit preserves the supplied
    fitter's seed ranking and its recovery decisions.
    """
    if source_mass <= 0.0 or total_mass <= 0.0:
        return 0.0
    if later_mass <= 0.0:
        return (source_mass / total_mass)**count
    upper_power = ((source_mass + later_mass) / total_mass)**count
    return upper_power * (-math.expm1(-count * math.log1p(source_mass / later_mass)))
