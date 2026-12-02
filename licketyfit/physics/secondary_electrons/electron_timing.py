"""Pack reflected electron photons only where their times are distinguishable.

Whole time bins inside a constant readout region contribute through their total photon mass. Empty WCTE channels have an
exactly clamped interior CDF. Positive channels use the same negligible-density tails as the existing likelihood packer.
All charge and first-photon probability mass is retained.
"""

import numpy as np
from numba import njit
from ...detectors.transit_time import sigma_ns
from ...readout.atom_pullback import moment_scores
from ..reflections.curved_reflection import gaussian_nodes

def pack(light, time, transfer, delay, lower, upper, bins, event, active):
    """Build a sparse patch list, then pack this event's time measure."""
    patch, source = np.nonzero(light.T > 0)
    offsets = np.r_[0, np.cumsum(np.bincount(patch, minlength=light.shape[1]))]
    total = light.sum(0)
    earliest = np.min(np.where(light > 0, time, np.inf), axis=0)
    latest = np.max(np.where(light > 0, time, -np.inf), axis=0)
    q, observed = event.charge[active], event.times[active]
    sigma = sigma_ns(q, event.settings.digitizer_output_factor, event.settings.timing_model)
    bin_pool, pool_time = constant_bins(
        q, observed, sigma, lower, upper, bins, event.prompt_lower, event.prompt_upper,
        getattr(event, "requires_all_source_channels", False)
    )
    histogram_kernel = histogram
    if getattr(event, "fast_return_timing", False):
        from ..reflections.selected_return_timing import histogram as histogram_kernel
    mass, moment, moments, patch_pool = histogram_kernel(
        light, time, transfer, delay, lower, upper, bins, offsets, source, total, earliest, latest, bin_pool
    )
    times = np.divide(moment, mass, out=np.full_like(moment, np.inf), where=mass > 0)
    times[-2:] = pool_time
    cache = moments, bin_pool, patch_pool, offsets, source
    return np.ascontiguousarray(mass), np.ascontiguousarray(times), cache

@njit(cache=True)
def constant_bins(q, observed, sigma, lower, upper, bins, gate_lower, gate_upper, selected):
    """Pool a bin only if its entire time interval has the same readout law."""
    labels = np.full((len(q), bins), -1, np.int8)
    times = np.full((2, len(q)), np.inf)
    width = max(upper - lower, 1e-12) / bins
    for i in range(len(q)):
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        if q[i] <= 0:
            if selected:
                lo[0], hi[0] = gate_lower + 7.0, gate_upper - 7.0
        elif np.isfinite(observed[i]):
            # The original packer's 1e-16 density cutoff, with a small margin to keep floating-point rounding away from
            # its branch boundary.
            cut = (sigma[i] * np.sqrt(-2 * np.log(1e-16 * np.sqrt(2 * np.pi) * sigma[i])) + 1e-8)
            a, b = gate_lower + 9 * sigma[i], gate_upper - 9 * sigma[i]
            lo[0], hi[0] = a, min(b, observed[i] - cut)
            lo[1], hi[1] = max(a, observed[i] + cut), b
        for pool in range(2):
            if hi[pool] <= lo[pool]:
                continue
            times[pool, i] = 0.5 * (lo[pool] + hi[pool])
            for j in range(bins):
                a, b = lower + j * width, lower + (j + 1) * width
                if a >= lo[pool] + 1e-10 and b <= hi[pool] - 1e-10:
                    labels[i, j] = pool
    return labels, times

def make_histogram(sparse=False):
    """Specialize the same moment map for all patches or the positive patch list.

    The sparse policy retains the supplied reciprocal-width arithmetic. The ordinary policy retains division; both
    preserve source order, all photon mass, constant readout pools, and Gaussian moment atoms.
    """
    @njit(cache=True)
    def histogram(light, time, transfer, delay, lower, upper, bins, offsets, source, total, earliest, latest, labels):
        channels, patches = transfer.shape
        moments = np.zeros((4, bins, channels))
        pooled = np.zeros((2, channels))
        shortcuts = np.full((channels, patches), -2, np.int8)
        width = max(upper - lower, 1e-12) / bins
        patches_to_visit = np.flatnonzero(total > 0.0) if sparse else np.arange(patches)
        inverse_width = 1.0 / width
        for i in range(channels):
            # Keep one receiver's bins contiguous while accumulating photons. The source order and all floating-point
            # operations stay unchanged.
            local = np.zeros((4, bins))
            for p in patches_to_visit:
                tr = transfer[i, p]
                if tr <= 0 or offsets[p] == offsets[p + 1]:
                    continue
                first = min(
                    max(
                        int((earliest[p] + delay[i, p] - lower) *
                            inverse_width if sparse else (earliest[p] + delay[i, p] - lower) / width), 0
                    ), bins - 1
                )
                last = min(
                    max(
                        int((latest[p] + delay[i, p] - lower) *
                            inverse_width if sparse else (latest[p] + delay[i, p] - lower) / width), 0
                    ), bins - 1
                )
                pool = labels[i, first]
                if pool >= 0 and labels[i, last] == pool:
                    shortcuts[i, p] = pool
                    pooled[pool, i] += tr * total[p]
                    continue
                shortcuts[i, p] = -1
                for k in range(offsets[p], offsets[p + 1]):
                    s = source[k]
                    weight = light[s, p] * tr
                    tau = time[s, p] + delay[i, p]
                    b = min(max(int((tau - lower) * inverse_width if sparse else (tau - lower) / width), 0), bins - 1)
                    pool = labels[i, b]
                    if pool >= 0:
                        pooled[pool, i] += weight
                        continue
                    x = tau - (lower + (b + 0.5) * width)
                    local[0, b] += weight
                    local[1, b] += weight * x
                    local[2, b] += weight * x * x
                    local[3, b] += weight * x * x * x
            moments[:, :, i] = local
        mass, moment = gaussian_nodes(moments, lower, upper)
        return (np.vstack((mass, pooled)), np.vstack((moment, np.zeros_like(pooled))), moments, shortcuts)

    return histogram

histogram = make_histogram()

@njit(cache=True)
def pullback(light, time, transfer, delay, lower, upper, bins, gmass, gtime, cache):
    """Reverse the identical moment map, with one mass score per pooled patch."""
    moments, labels, shortcuts, offsets, source = cache
    output, arrival = np.zeros_like(light), np.zeros_like(light)
    pooled_score = np.zeros(light.shape[1])
    width = max(upper - lower, 1e-12) / bins
    for i in range(transfer.shape[0]):
        gradient = moment_scores(moments[:, :, i], gmass[:, i], gtime[:, i], width)
        for p in range(transfer.shape[1]):
            shortcut, tr = shortcuts[i, p], transfer[i, p]
            if shortcut == -2:
                continue
            if shortcut >= 0:
                pooled_score[p] += tr * gmass[2 * bins + shortcut, i]
                continue
            for k in range(offsets[p], offsets[p + 1]):
                s = source[k]
                tau = time[s, p] + delay[i, p]
                b = min(max(int((tau - lower) / width), 0), bins - 1)
                pool = labels[i, b]
                if pool >= 0:
                    output[s, p] += tr * gmass[2 * bins + pool, i]
                    continue
                x = tau - (lower + (b + 0.5) * width)
                output[s, p] += tr * (gradient[0, b] + x * (gradient[1, b] + x * (gradient[2, b] + x * gradient[3, b])))
                arrival[s,
                        p] += (tr * light[s, p] * (gradient[1, b] + x * (2 * gradient[2, b] + 3 * x * gradient[3, b])))
    for p in range(light.shape[1]):
        for k in range(offsets[p], offsets[p + 1]):
            output[source[k], p] += pooled_score[p]
    return output, arrival
