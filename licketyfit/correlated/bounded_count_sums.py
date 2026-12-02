"""Guarded count sums for IWCD's fixed charge coefficients.

Same finite-count probability law. Omitted positive terms are bounded using an upper bound on every coefficient and a
geometric Poisson tail. The bound controls probability and all first three raw/central moments. Full-width summation
remains available when no earlier prefix meets the bound.
"""

import math
import numpy as np
from numba import njit

@njit(cache=True)
def rate_rows(rates, coefficients, coefficient_bounds, third=False):
    channels, width = coefficients.shape
    values = np.empty(channels)
    scores = np.empty(channels)
    curvatures = np.empty(channels)
    means = np.empty(channels)
    variances = np.empty(channels)
    thirds = np.empty(channels)
    used = np.empty(channels, np.int64)
    logfactorial = math.lgamma(width + 1.0)
    for c in range(channels):
        mu = rates[c]
        vacuum = np.exp(-mu)
        # Preserve the full reference count-support guard independently of the shorter prefix. Near its threshold,
        # perform the original test.
        if mu >= width:
            raise ValueError("Insufficient count support for correlated rate")
        logtail = width * np.log(mu) - logfactorial - math.log1p(-mu / (width + 1.0))
        if logtail > math.log(1e-12) - 1e-10:
            p = vacuum
            for n in range(1, width):
                p *= mu / n
            bound = p * (mu / width) / max(1.0 - mu / (width + 1.0), 1e-300)
            if bound > 1e-12 * max(vacuum, 1e-300):
                raise ValueError("Insufficient count support for correlated rate")
        p = vacuum
        probability = p * coefficients[c, 0]
        count = 0.0
        square = 0.0
        end = width
        for n in range(1, width):
            p *= mu / n
            term = p * coefficients[c, n]
            probability += term
            count += n * term
            square += n * n * term
            if n % 4 == 0 and mu < n + 2.0 and probability > 0.0:
                tail = (p * (mu / (n + 1.0)) / (1.0 - mu / (n + 2.0)) * coefficient_bounds[c])
                # |N-E N|^3 <= width^3; extra factor eight also bounds
                # changes in normalization/centering in the third moment.
                if tail * (8.0 * width**3) < 1e-14 * probability:
                    end = n + 1
                    break
        if probability <= 0.0 or not np.isfinite(probability):
            raise ValueError("Unsupported selected digit")
        mean = count / probability
        values[c] = -np.log(probability)
        scores[c] = mu - mean
        curvatures[c] = mu - (square / probability - mean * mean)
        means[c] = mean
        if third:
            p = vacuum
            variance = 0.0
            third_moment = 0.0
            for n in range(end):
                if n:
                    p *= mu / n
                weight = p * coefficients[c, n] / probability
                delta = n - mean
                variance += weight * delta * delta
                third_moment += weight * delta * delta * delta
            variances[c] = variance
            thirds[c] = third_moment
        used[c] = end
    return values, scores, curvatures, means, variances, thirds, used

def rows(log_rate, coefficients, coefficient_bounds, third=False):
    return rate_rows(np.exp(log_rate), coefficients, coefficient_bounds, third)

def installed():
    """Install only for the IWCD context; preserve its fixed count law."""
    from contextlib import ExitStack, contextmanager
    from unittest.mock import patch
    from weakref import ref
    import licketyfit.correlated.operators.correlated_charge as correlated_charge
    from . import iwcd_posterior as iwcd_objective, iwcd_charge_adjoint

    cached = {}

    def bounds(coefficients):
        key = id(coefficients)
        item = cached.get(key)
        if item is None or item[0]() is not coefficients:
            # Arrays are unhashable: use identity plus a checked weak reference.
            item = (
                ref(coefficients,
                    lambda unused, k=key: cached.pop(k, None)), np.max(coefficients, axis=1) * (1.0 + 1e-12)
            )
            cached[key] = item
        return item[1]

    def conditional(log_rate, coefficients):
        return rows(log_rate, coefficients, bounds(coefficients), False)[:3]

    def moments(rates, coefficients):
        return rate_rows(rates, coefficients, bounds(coefficients), True)[3:6]

    @contextmanager
    def context():
        with ExitStack() as stack:
            for module in (correlated_charge, iwcd_objective):
                stack.enter_context(patch.object(module, "conditional_rows", conditional))
            stack.enter_context(patch.object(iwcd_charge_adjoint, "count_moments", moments))
            yield

    return context()
