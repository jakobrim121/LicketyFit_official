"""Selected-digit count law shared by literal and cached readout.

The cache stores timing-window integrals, never photon probabilities. Initializer and correlated numerical policies
retain their count bounds and multiplication order. Both differentiate the same source-order law.
"""
from licketyfit import NATIVE_INITIALIZER
import math
import numpy as np
from numba import njit
from .gaussian_timing import GAUSSIAN_SHAPE

@njit(cache=True, inline="always")
def table_value_slope(table, n, x):
    if x <= -7.0:
        return 0.0, 0.0
    if x >= 7.0:
        return table[n, -1], 0.0
    coordinate = (x + 7.0) * 100.0
    i = int(coordinate)
    slope = (table[n, i + 1] - table[n, i]) * 100.0
    return table[n, i] + (coordinate - i) * slope / 100.0, slope

@njit(cache=True, inline="always")
def window(table, n, lower, upper):
    hi, dhi = table_value_slope(table, n, upper)
    lo, dlo = table_value_slope(table, n, lower)
    return max(hi - lo, 0.0), dlo - dhi

@njit(cache=True, inline="always")
def high_window(lower, upper, sigma):
    a, b = lower / sigma, upper / sigma
    value = 0.5 * (math.erf(b / math.sqrt(2.0)) - math.erf(a / math.sqrt(2.0)))
    derivative = (math.exp(-a * a / 2) - math.exp(-b * b / 2)) / (sigma * math.sqrt(2 * math.pi))
    return max(value, 0.0), derivative

@njit(cache=True, inline="always")
def density_derivative(observed, arrival, inverse_sigma):
    z = (observed - arrival) * inverse_sigma
    absolute = abs(z)
    if absolute >= 38.5:
        return 0.0
    if absolute >= 8.0:
        slope = -z * math.exp(-0.5 * z * z)
    else:
        factor = (len(GAUSSIAN_SHAPE) - 1) / 8.0
        i = int(absolute * factor)
        slope = np.sign(z) * factor * (GAUSSIAN_SHAPE[i + 1] - GAUSSIAN_SHAPE[i])
    return -slope * inverse_sigma**2 / math.sqrt(2 * math.pi)

if not NATIVE_INITIALIZER:

    @njit(cache=True, inline="always")
    def count_limit(mu, observed_bound):
        """Bound the count tail with 25% brightness headroom.

        Bounding the unweighted Poisson series also controls error relative to the empty-channel vacuum probability. The
        extra n factor controls the omitted charge mean. Rare larger normalization steps rebuild this bound.
        """
        upper = 1.25 * mu
        if upper <= 0.0:
            return max(1, int(observed_bound))
        n = max(int(observed_bound), int(np.ceil(upper)))
        if n >= 256:
            return 256
        exponent = n * math.log(upper) - math.lgamma(n + 1.0)
        if exponent > 700.0:
            return 256
        term = math.exp(exponent)
        while n < 256:
            following = term * upper / (n + 1.0)
            tail = following / max(1.0 - upper / (n + 2.0), 1e-30)
            if tail * (n + 1.0) < 1e-18:
                break
            n += 1
            term = following
        return n

    @njit(cache=True)
    def count_workspace(amplitude, offsets, packed, observed, bounds, scale):
        """Allocate only the count columns required by this optical hypothesis."""
        channels, largest = len(observed), 0
        total, limits = np.zeros(channels), np.zeros(channels, np.int64)
        for c in range(channels):
            begin, end = offsets[c], offsets[c + 1]
            if begin == end:
                continue
            mass = packed[0, begin] + amplitude * packed[1, begin]
            total[c] = mass + packed[2, begin] + amplitude * packed[3, begin]
            limits[c] = count_limit(scale * total[c], bounds[c] if observed[c] > 0.0 else 0)
            largest = max(largest, limits[c])
        return total, limits, np.zeros((5, channels, largest + 1))

def make_count_kernels(cached=False):
    """Compile the two cache policies from one physical formula."""
    @njit(cache=True)
    def count_moments(
        amplitude, offsets, packed, observed, bounds, scale, lower, upper, probability_table, charge_table, mean_charge,
        high_sigma, gate_cache=None
    ):
        """Count-conditioned selection, selected PE, and observed joint density."""
        channels = len(observed)
        if NATIVE_INITIALIZER:
            moments = np.zeros((5, channels, 257))
            total, limits = np.zeros(channels), np.zeros(channels, np.int64)
        else:
            total, limits, moments = count_workspace(amplitude, offsets, packed, observed, bounds, scale)
        maximum_span = 0.0
        for c in range(channels):
            begin, end = offsets[c], offsets[c + 1]
            if begin == end:
                continue
            if NATIVE_INITIALIZER:
                mass = packed[0, begin] + amplitude * packed[1, begin]
                total[c] = mass + packed[2, begin] + amplitude * packed[3, begin]
            limit = ((
                min(
                    256,
                    max(
                        24, int(bounds[c]),
                        int(math.ceil(2 * scale * total[c] + 12 * math.sqrt(2 * scale * total[c] + 1) + 12))
                    )
                )
            ) if NATIVE_INITIALIZER else (limits[c]))
            if NATIVE_INITIALIZER:
                limits[c] = limit
            first, last = math.inf, -math.inf
            for j in range(begin, end):
                m = packed[0, j] + amplitude * packed[1, j]
                if m <= 0:
                    continue
                t = packed[7, j]
                if m > 1e-12 * total[c]:
                    first, last = min(first, t), max(last, t)
                tail = packed[2, j] + amplitude * packed[3, j]
                a, b = (tail + m) / total[c], tail / total[c]
                pa, pb = 1.0, 1.0
                high = gate_cache[0, j, 0] if cached else high_window(lower - t, upper - t, high_sigma)[0]
                for n in range(1, limit + 1):
                    pa *= a
                    pb *= b
                    weight = max(pa - pb, 0.0)
                    if n <= 24:
                        if cached:
                            accept, charge = gate_cache[0, j, n], gate_cache[1, j, n]
                        else:
                            accept, _ = window(probability_table, n, lower - t, upper - t)
                            charge, _ = window(charge_table, n, lower - t, upper - t)
                    else:
                        accept, charge = high, n * mean_charge * high
                    moments[0, c, n] += weight * accept
                    if observed[c] <= 0:
                        moments[4, c, n] += weight * max(1.0 - accept, 0.0)
                    moments[1, c, n] += weight * charge
                    if observed[c] > 0:
                        moments[2, c, n] += weight * packed[5, j]
                        moments[3, c, n] += weight * packed[4, j]
            maximum_span = max(maximum_span, last - first)
        return total, limits, moments, maximum_span

    @njit(cache=True)
    def reverse(
        scale, amplitude, posterior, offsets, packed, observed, observed_time, inverse_sigma, totals, limits, response,
        lower, upper, probability_table, charge_table, mean_charge, high_sigma, coefficients, normalization_score,
        packed_gradient, time_gradient, gate_cache=None
    ):
        """Reverse the same count law; a cache changes only repeated readout work."""
        for c in range(len(totals)):
            if totals[c] <= 0:
                continue
            begin, end = offsets[c], offsets[c + 1]
            total_score = 0.0
            if cached and not NATIVE_INITIALIZER:
                probability = np.empty(limits[c] + 1)
                count_factor = np.empty(limits[c] + 1)
                scale_probability = np.empty(limits[c] + 1)
                probability[0] = math.exp(-scale * totals[c])
                for n in range(1, limits[c] + 1):
                    probability[n] = probability[n - 1] * (scale * totals[c] / n)
                    count_factor[n] = probability[n] * n / totals[c]
                    scale_probability[n] = scale * probability[n]
            for j in range(begin, end):
                mass = packed[0, j] + amplitude * packed[1, j]
                tail = packed[2, j] + amplitude * packed[3, j]
                a, b = (tail + mass) / totals[c], tail / totals[c]
                pa, pb = 1.0, 1.0
                poisson = math.exp(-scale * totals[c])
                gm, gr, gt = 0.0, 0.0, 0.0
                arrival = packed[7, j]
                if cached:
                    high, dhigh = gate_cache[0, j, 0], gate_cache[2, j, 0]
                    ddensity, daccept = gate_cache[1, j, 0], gate_cache[3, j, 0]
                else:
                    high, dhigh = high_window(lower - arrival, upper - arrival, high_sigma)
                    ddensity = density_derivative(observed_time[c], arrival,
                                                  inverse_sigma[c]) if observed[c] > 0 else 0.0
                    _, daccept = high_window(lower - arrival, upper - arrival, 1.0 /
                                             inverse_sigma[c]) if observed[c] > 0 else (0.0, 0.0)
                for n in range(1, limits[c] + 1):
                    if cached and not NATIVE_INITIALIZER:
                        poisson = probability[n]
                        dm = count_factor[n] * pa
                        dr = count_factor[n] * (pa - pb)
                    else:
                        poisson *= scale * totals[c] / n
                        dm = n * pa / totals[c]
                        dr = n * (pa - pb) / totals[c]
                    pa *= a
                    pb *= b
                    weight = max(pa - pb, 0.0)
                    if n <= 24:
                        if cached:
                            accept, da = gate_cache[0, j, n], gate_cache[2, j, n]
                            charge, dq = gate_cache[1, j, n], gate_cache[3, j, n]
                        else:
                            accept, da = window(probability_table, n, lower - arrival, upper - arrival)
                            charge, dq = window(charge_table, n, lower - arrival, upper - arrival)
                    else:
                        accept, da = high, dhigh
                        charge, dq = n * mean_charge * high, n * mean_charge * dhigh
                    term = coefficients[0, c] * accept + normalization_score * charge
                    dt = coefficients[0, c] * da + normalization_score * dq
                    if observed[c] > 0:
                        term += response[c, n] * (coefficients[2, c] * packed[5, j] + coefficients[3, c] * packed[4, j])
                        dt += response[c, n] * (coefficients[2, c] * daccept + coefficients[3, c] * ddensity)
                    if cached and not NATIVE_INITIALIZER:
                        gm += dm * term
                        gr += dr * term
                        total_score -= scale_probability[n] * weight * term
                    else:
                        gm += poisson * dm * term
                        gr += poisson * dr * term
                        total_score -= scale * poisson * weight * term
                    gt += poisson * weight * dt
                packed_gradient[0, j] += posterior * gm
                packed_gradient[1, j] += posterior * amplitude * gm
                packed_gradient[2, j] += posterior * gr
                packed_gradient[3, j] += posterior * amplitude * gr
                time_gradient[j] += posterior * gt
            for j in range(begin, end):
                packed_gradient[0, j] += posterior * total_score
                packed_gradient[1, j] += posterior * amplitude * total_score

    return count_moments, reverse
