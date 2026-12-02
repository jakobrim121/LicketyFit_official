"""Cache amplitude-independent selected-window probabilities and time slopes.

All cached values call the unchanged physical readout helpers in the same arithmetic order. No quadrature, source
distribution or probability changes.
"""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from numba import njit
from .selected_counts import make_count_kernels, window, high_window, density_derivative

count_moments_cached, reverse_cached = make_count_kernels(cached=True)

if not NATIVE_INITIALIZER:

    @njit(cache=True)
    def prepare_fixed_windows(
        offsets, packed, observed, observed_time, inverse_sigma, lower, upper, probability_table, high_sigma
    ):
        """Store count-dependent CDFs only at empty atoms near a gate boundary.

        Positive digits need two measured-charge timing slopes. Empty atoms far from a boundary use the CDF's exact
        clamped edge. This avoids allocating four 25-column arrays for every photon atom in a fixed-scale likelihood.
        """
        size = packed.shape[1]
        # Rows hold the boundary-table index, end of an equal-CDF block, and clamped gate region. These depend on source
        # times, never brightness.
        index = np.full((3, size), -1, np.int64)
        count = 0
        for c in range(len(observed)):
            if observed[c] > 0:
                continue
            for j in range(offsets[c], offsets[c + 1]):
                t = packed[7, j]
                region = (1 if t <= lower - 7 else 2 if lower + 7 <= t <= upper - 7 else 3 if t >= upper + 7 else 0)
                index[2, j] = region
                if region == 0:
                    index[0, j] = count
                    count += 1
            for j in range(offsets[c + 1] - 1, offsets[c] - 1, -1):
                same = j + 1 < offsets[c + 1] and index[2, j] == index[2, j + 1]
                index[1, j] = index[1, j + 1] if same and index[2, j] != 0 else j + 1
        values = np.empty((2, count, 24))
        base = np.empty((2, size))
        for c in range(len(observed)):
            for j in range(offsets[c], offsets[c + 1]):
                t = packed[7, j]
                if observed[c] > 0:
                    base[0, j] = density_derivative(observed_time[c], t, inverse_sigma[c])
                    _, base[1, j] = high_window(lower - t, upper - t, 1 / inverse_sigma[c])
                else:
                    base[0, j], base[1, j] = high_window(lower - t, upper - t, high_sigma)
                    k = index[0, j]
                    if k >= 0:
                        for n in range(1, 25):
                            values[0, k, n - 1], values[1, k,
                                                        n - 1] = window(probability_table, n, lower - t, upper - t)
        return values, base, index

    @njit(cache=True)
    def source_span(offsets, packed):
        """Conservative time span for every nonnegative brightness amplitude.

        The union of fixed and electron atoms contains the live sources at every amplitude. If this bound fits inside
        one digit group, repeated amplitude-specific span checks cannot change the answer.
        """
        maximum = 0.0
        for c in range(len(offsets) - 1):
            first, last = np.inf, -np.inf
            for j in range(offsets[c], offsets[c + 1]):
                if packed[0, j] > 0 or packed[1, j] > 0:
                    first = min(first, packed[7, j])
                    last = max(last, packed[7, j])
            maximum = max(maximum, last - first)
        return maximum

@njit(cache=True)
def prepare_windows(
    offsets, packed, observed, observed_time, inverse_sigma, lower, upper, probability_table, charge_table, mean_charge,
    high_sigma, fixed_scale=False
):
    cache = np.zeros((4, packed.shape[1], 25))
    for c in range(len(observed)):
        for j in range(offsets[c], offsets[c + 1]):
            t = packed[7, j]
            high, dh = high_window(lower - t, upper - t, high_sigma)
            cache[0, j, 0] = high
            cache[2, j, 0] = dh
            if (observed[c] > 0):
                cache[1, j, 0] = density_derivative(observed_time[c], t, inverse_sigma[c])
                _, cache[3, j, 0] = high_window(lower - t, upper - t, 1.0 / inverse_sigma[c])
                if not NATIVE_INITIALIZER:
                    if fixed_scale:
                        continue  # Positive-Q timing uses its measured charge.
            else:
                if not NATIVE_INITIALIZER:
                    if fixed_scale and (lower + 7 <= t <= upper - 7 or t <= lower - 7 or t >= upper + 7):
                        continue  # The native law uses the exact clamped CDF edge.
            if NATIVE_INITIALIZER:
                for n in range(1, 25):
                    cache[0, j, n], cache[2, j, n] = window(probability_table, n, lower - t, upper - t)
                    cache[1, j, n], cache[3, j, n] = window(charge_table, n, lower - t, upper - t)
            else:
                if lower + 7 <= t <= upper - 7:
                    # Both CDF endpoints are clamped. Use those same table values directly; their derivatives are
                    # exactly zero.
                    for n in range(1, 25):
                        cache[0, j, n] = probability_table[n, -1]
                        cache[1, j, n] = charge_table[n, -1]
                elif t <= lower - 7 or t >= upper + 7:
                    continue  # Both endpoints coincide; this gate is exactly zero.
                else:
                    for n in range(1, 25):
                        cache[0, j, n], cache[2, j, n] = window(probability_table, n, lower - t, upper - t)
                        cache[1, j, n], cache[3, j, n] = window(charge_table, n, lower - t, upper - t)
    return cache
