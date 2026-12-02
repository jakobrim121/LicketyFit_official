"""Compound-Poisson charge likelihood and its exact expectation derivative.

For predicted PE mean lambda, sum P(N | lambda) P(Q | N). The common
exp(-lambda) is kept outside the recurrence; this avoids most underflow.
The conditional moments give dNLL/dlambda = 1 - E[N | Q, lambda]/lambda.
Do not reorder these sums: the fit's last iterations resolve tiny differences.
"""

import math
import numpy as np
from numba import njit, prange

@njit(cache=True, inline="always")
def log_probability_and_moments(mean_pe, response, charge_bound, count_cap, response_bound):
    """Return log P(Q), posterior E[N], and posterior Var[N] for one PMT.

    Every fourth term, stop if subsequent terms cannot change any of the three positive accumulators at the supplied
    model's rounding precision. Exceptional recurrences are recomputed with a log-sum-exp calculation.
    """
    if mean_pe < 0.0 or not math.isfinite(mean_pe):
        return -1.0e300, 0.0, 0.0
    if mean_pe == 0.0:
        probability = response[0]
        if probability > 0.0 and math.isfinite(probability):
            return math.log(probability), 0.0, 0.0
        return -1.0e300, 0.0, 0.0

    mean_bound = int(math.ceil(mean_pe + 12.0 * math.sqrt(mean_pe + 1.0) + 12.0))
    count_limit = min(count_cap, max(20, mean_bound, charge_bound))
    poisson_polynomial = 1.0
    weight_sum = response[0]
    count_sum = 0.0
    count_squared_sum = 0.0
    recurrence_ok = math.isfinite(weight_sum)
    for count in range(1, count_limit + 1):
        poisson_polynomial *= mean_pe / count
        weight = poisson_polynomial * response[count]
        weight_sum += weight
        count_sum += count * weight
        count_squared_sum += count * count * weight
        if not (
            math.isfinite(poisson_polynomial) and math.isfinite(weight_sum) and math.isfinite(count_sum)
            and math.isfinite(count_squared_sum)
        ):
            recurrence_ok = False
            break
        if count % 4 == 0 and count >= mean_pe and math.isfinite(response_bound):
            bound = poisson_polynomial * response_bound
            rounding_margin = 5.551115123125783e-17
            if (
                bound < rounding_margin * weight_sum and count_limit * bound < rounding_margin * count_sum
                and count_limit * count_limit * bound < rounding_margin * count_squared_sum
            ):
                break

    if recurrence_ok and weight_sum > 0.0:
        mean = count_sum / weight_sum
        second_moment = count_squared_sum / weight_sum
        variance = second_moment - mean * mean
        if variance < 0.0 and variance > -1.0e-12 * max(second_moment, 1.0):
            variance = 0.0
        if variance >= 0.0 and math.isfinite(variance):
            return -mean_pe + math.log(weight_sum), mean, variance

    log_mean = math.log(mean_pe)
    largest_log_weight = -1.0e300
    for count in range(count_limit + 1):
        if response[count] <= 0.0:
            continue
        log_weight = (-mean_pe + count * log_mean - math.lgamma(count + 1.0) + math.log(response[count]))
        if log_weight > largest_log_weight:
            largest_log_weight = log_weight
    if largest_log_weight <= -1.0e299:
        return -1.0e300, 0.0, 0.0

    weight_sum = 0.0
    count_sum = 0.0
    count_squared_sum = 0.0
    for count in range(count_limit + 1):
        if response[count] <= 0.0:
            continue
        log_weight = (-mean_pe + count * log_mean - math.lgamma(count + 1.0) + math.log(response[count]))
        weight = math.exp(log_weight - largest_log_weight)
        weight_sum += weight
        count_sum += count * weight
        count_squared_sum += count * count * weight
    if weight_sum <= 0.0 or not math.isfinite(weight_sum):
        return -1.0e300, 0.0, 0.0
    mean = count_sum / weight_sum
    variance = count_squared_sum / weight_sum - mean * mean
    if variance < 0.0 and variance > -1.0e-12:
        variance = 0.0
    return largest_log_weight + math.log(weight_sum), mean, max(variance, 0.0)

@njit(cache=True, parallel=True)
def charge_nll_and_score(mean_pe, response, charge_bounds, count_cap, response_bounds):
    """Evaluate PMTs independently, then sum NLL in detector order."""
    score = np.zeros(mean_pe.size, dtype=np.float64)
    log_probabilities = np.zeros(mean_pe.size, dtype=np.float64)
    invalid = np.zeros(mean_pe.size, dtype=np.uint8)
    for channel in prange(mean_pe.size):
        expectation = mean_pe[channel]
        log_probability, posterior_mean, _ = log_probability_and_moments(
            expectation, response[channel], int(charge_bounds[channel]), count_cap, response_bounds[channel]
        )
        if log_probability <= -1.0e299 or not math.isfinite(log_probability):
            invalid[channel] = 1
            continue
        log_probabilities[channel] = log_probability
        if expectation > 1.0e-300:
            score[channel] = 1.0 - posterior_mean / expectation
        else:
            # The analytic lambda->0 limit avoids division by zero.
            p0 = response[channel, 0]
            p1 = response[channel, 1] if response.shape[1] > 1 else 0.0
            if p0 > 0.0 and math.isfinite(p0) and math.isfinite(p1):
                score[channel] = 1.0 - p1 / p0
    nll = 0.0
    for channel in range(mean_pe.size):
        if invalid[channel] != 0:
            return 1.0e30, np.zeros(mean_pe.size, dtype=np.float64)
        nll -= log_probabilities[channel]
    return nll, score

def response_upper_bounds(response):
    """Conservative maxima for recurrence stopping, prepared once per event."""
    bounds = np.max(response, axis=1)
    bounds[~np.all(np.isfinite(response) & (response >= 0), axis=1)] = np.inf
    return np.ascontiguousarray(bounds)
