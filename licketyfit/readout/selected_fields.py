"""Use the final selected-digit law for the initializer's optical atom arrays.

There is no electron-amplitude integration in this adapter: every atom is fixed light. The common likelihood still
solves and differentiates the selected-charge normalization. This avoids a second readout implementation.
"""

import math
import numpy as np
from numba import njit
from .selected_amplitude import SelectedLikelihood
from .gaussian_timing import density_shape, interval_probability
from ..detectors.transit_time import sigma_ns

@njit(cache=True)
def pack(mass, times, reflected, reflected_moment, charge, observed, sigma, lower, upper, t0):
    """Sort each PMT's atoms and retain their original row for the reverse pass."""
    sources, channels = mass.shape
    walls = reflected.shape[1]
    stride = sources + walls
    packed = np.zeros((9, channels * stride))
    offsets = np.zeros(channels + 1, dtype=np.int64)
    identity = np.empty(stride, dtype=np.int64)
    values = np.empty(stride)
    arrivals = np.empty(stride)
    count = 0
    for c in range(channels):
        live = 0
        for j in range(stride):
            m = mass[j, c] if j < sources else reflected[c, j - sources]
            t = (times[j, c] if j < sources else (reflected_moment[c, j - sources] / m if m > 0 else np.inf))
            if m <= 0 or not np.isfinite(t):
                continue
            values[live], arrivals[live], identity[live] = m, t + t0, j
            live += 1
        order = np.argsort(arrivals[:live], kind="mergesort")
        later = 0.0
        for j in range(live - 1, -1, -1):
            k = count + j
            original = order[j]
            m, t = values[original], arrivals[original]
            packed[0, k], packed[2, k] = m, later
            packed[7, k], packed[8, k] = t, identity[original]
            if charge[c] > 0:
                packed[4, k] = (density_shape((observed[c] - t) / sigma[c]) / sigma[c] / math.sqrt(2 * np.pi))
            packed[5, k] = interval_probability((lower - t) / sigma[c], (upper - t) / sigma[c])
            later += m
        count += live
        offsets[c + 1] = count
    return offsets, np.ascontiguousarray(packed[:, :count])

@njit(cache=True)
def unpack(offsets, packed, gradient, timing, gate, base_count):
    channels = len(offsets) - 1
    gm = np.zeros((base_count, channels))
    gt = np.zeros_like(gm)
    for c in range(channels):
        prefix = 0.0
        for k in range(offsets[c], offsets[c + 1]):
            source = int(packed[8, k])
            if source < base_count:
                gm[source, c] = gradient[0, k] + prefix + gate[c]
                gt[source, c] = timing[k]
            prefix += gradient[2, k]
    return gm, gt

class SelectedFields(SelectedLikelihood):
    def __init__(self, event, mass, times, workspace, time_shift):
        self.event = event
        self.na = len(event.charge)
        self.base_count = len(mass)
        sigma = sigma_ns(event.charge, event.settings.digitizer_output_factor, event.settings.timing_model)
        self.offsets, self.packed = pack(
            mass, times, workspace.mass, workspace.time_moment, event.charge, event.times, sigma, event.prompt_lower,
            event.prompt_upper, time_shift
        )
        direct = np.where(np.isfinite(times) & (mass > 0), mass, 0.0).sum(0)
        wall = workspace.total
        self.raw_charge = direct + wall
        self.delta = np.zeros(self.na)
        self.response = event.charge_workspace.response
        self.charge_bounds = event.charge_workspace.charge_bounds
        self.totals = np.array([self.raw_charge, self.delta, direct, self.delta, event.charge > 0])
        self.reflected = np.array([wall, self.delta])
        self.relocation = (None, 1.0 / sigma / np.sqrt(2 * np.pi))
        self.quadrature = (np.array([1.0]), np.array([1.0]))
        self.initialize_selected()

    def field_gradient(self):
        """Return the joint NLL sensitivities in the original base-atom order."""
        gradient, timing, _ = self.pullback()
        return unpack(self.offsets, self.packed, gradient["packed"], timing, gradient["totals"][0], self.base_count)
