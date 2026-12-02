"""Event-local charge workspace and guarded native execution.

The response matrix and its packed SIMD layout are constant during a fit. Each workspace owns them, so concurrent events
never replace a global cache. The first native call is checked exactly against the reference calculation.
"""

import ctypes
from pathlib import Path

import numpy as np
from numba import njit

from .charge_mixture import (charge_nll_and_score, log_probability_and_moments, response_upper_bounds)

@njit(cache=True)
def finish_native(mean_pe, response, charge_bounds, count_cap, bounds, log_probability, score, needs_fallback):
    """Repair exceptional lanes and accumulate in the original PMT order."""
    nll = 0.0
    for channel in range(len(mean_pe)):
        if needs_fallback[channel]:
            log_value, posterior_mean, _ = log_probability_and_moments(
                mean_pe[channel], response[channel], charge_bounds[channel], count_cap, bounds[channel]
            )
            log_probability[channel] = log_value
            if mean_pe[channel] > 1e-300:
                score[channel] = 1.0 - posterior_mean / mean_pe[channel]
            else:
                p0 = response[channel, 0]
                p1 = response[channel, 1] if response.shape[1] > 1 else 0.0
                score[channel] = (1.0 - p1 / p0 if p0 > 0 and np.isfinite(p0) and np.isfinite(p1) else 0.0)
        if log_probability[channel] <= -1e299 or not np.isfinite(log_probability[channel]):
            return 1e30, np.zeros(len(mean_pe))
        nll -= log_probability[channel]
    return nll, score

class ChargeWorkspace:
    def __init__(self, response, charge_bounds, compiler=None):
        self.response = np.ascontiguousarray(response, dtype=np.float64)
        self.charge_bounds = np.ascontiguousarray(charge_bounds, dtype=np.int64)
        self.count_cap = response.shape[1] - 1
        self.bounds = response_upper_bounds(self.response)
        self.native = None
        self.native_checked = False
        self.fallback_channels = 0
        self.native_check = None
        self.packed = None
        if compiler is not None and self.count_cap >= 1:
            source = Path(__file__).parents[1] / "numerics/native/charge.cpp"
            library = compiler.load(source)
            if library is not None:
                self.native = library.charge_mixtures
                self.native.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7
                self.native.restype = ctypes.c_int
                channel_count = len(response)
                padded = np.zeros((((channel_count + 7) // 8) * 8, self.count_cap + 1))
                padded[:channel_count] = response
                self.packed = np.ascontiguousarray(padded.reshape(-1, 8, self.count_cap + 1).transpose(0, 2, 1))

    def reference(self, mean_pe):
        return charge_nll_and_score(mean_pe, self.response, self.charge_bounds, self.count_cap, self.bounds)

    def evaluate(self, mean_pe):
        """Return NLL and its derivative with respect to predicted PE means."""
        mean_pe = np.asarray(mean_pe)
        if (self.native is None or mean_pe.dtype != np.float64 or not mean_pe.flags.c_contiguous):
            return self.reference(mean_pe)
        log_probability, score = np.empty(len(mean_pe)), np.empty(len(mean_pe))
        needs_fallback = np.zeros(len(mean_pe), dtype=np.uint8)
        arrays = (mean_pe, self.packed, self.charge_bounds, self.bounds, log_probability, score, needs_fallback)
        self.fallback_channels += self.native(
            len(mean_pe), self.count_cap, *[ctypes.c_void_p(a.ctypes.data) for a in arrays]
        )
        result = finish_native(
            mean_pe, self.response, self.charge_bounds, self.count_cap, self.bounds, log_probability, score,
            needs_fallback
        )
        if not self.native_checked:
            reference = self.reference(mean_pe)
            exact = result[0] == reference[0] and np.array_equal(result[1], reference[1])
            self.native_check = {"exact": bool(exact), "nll_difference": float(result[0] - reference[0])}
            self.native_checked = True
            if not exact:
                self.native = None
                return reference
        return result
