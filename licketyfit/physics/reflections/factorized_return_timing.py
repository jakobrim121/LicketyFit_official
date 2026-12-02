"""Transport angular components that share the same photon travel times.

Incoming-angle modes change escape weights. Their source positions and travel times are identical. Contract those
weights into outgoing-angle bins once, then select each receiver's bin during timing integration. The reverse map
restores sensitivities in the original incoming-mode coordinates.
"""

import numpy as np
from numba import njit
from .curved_reflection import gaussian_nodes
from ..secondary_electrons.electron_timing import constant_bins
from .selected_return_timing import receiver_rows
from ...detectors.transit_time import sigma_ns
from ...readout.atom_pullback import moment_scores

@njit(cache=True)
def histogram(light, time, transfer, delay, angle, lower, upper, bins, labels):
    channels, patches = transfer.shape
    total = light.sum(axis=1)
    earliest = np.full(total.shape, np.inf)
    latest = np.full(total.shape, -np.inf)
    for a in range(light.shape[0]):
        for s in range(light.shape[1]):
            for p in range(patches):
                if light[a, s, p] > 0:
                    earliest[a, p] = min(earliest[a, p], time[s, p])
                    latest[a, p] = max(latest[a, p], time[s, p])
    moments = np.zeros((4, bins, channels))
    pooled = np.zeros((2, channels))
    shortcuts = np.full((channels, patches), -2, np.int8)
    width = max(upper - lower, 1e-12) / bins
    inverse_width = 1.0 / width
    for i in range(channels):
        local = np.zeros((4, bins))
        for p in range(patches):
            a, tr = angle[i, p], transfer[i, p]
            if tr <= 0 or total[a, p] <= 0:
                continue
            first = min(max(int((earliest[a, p] + delay[i, p] - lower) * inverse_width), 0), bins - 1)
            last = min(max(int((latest[a, p] + delay[i, p] - lower) * inverse_width), 0), bins - 1)
            pool = labels[i, first]
            if pool >= 0 and labels[i, last] == pool:
                shortcuts[i, p] = pool
                pooled[pool, i] += tr * total[a, p]
                continue
            shortcuts[i, p] = -1
            for s in range(light.shape[1]):
                weight = light[a, s, p] * tr
                if weight <= 0:
                    continue
                tau = time[s, p] + delay[i, p]
                b = min(max(int((tau - lower) * inverse_width), 0), bins - 1)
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

def pack(plan, light, time, lower, upper, bins, event, active):
    old, patches, weights, transfer, delay, angle = plan
    sources, modes = len(light), len(weights)
    physical = np.r_[np.arange(old), old + np.arange(patches)]
    arrival = np.ascontiguousarray(time[:, physical])
    # Verify the shared-time identity rather than approximating different clocks.
    for mode in range(modes):
        if not np.array_equal(time[:, old + mode * patches:old + (mode + 1) * patches], arrival[:, old:]):
            raise ValueError("Angular return components have different source times")
    effective = np.zeros((weights.shape[1], sources, old + patches))
    effective[0, :, :old] = light[:, :old]
    incoming = light[:, old:].reshape(sources, modes, patches)
    effective[:, :, old:] = np.einsum("smp,mb->bsp", incoming, weights)
    transfer, delay, angle = (receiver_rows(a, active) for a in (transfer, delay, angle))
    q, observed = event.charge[active], event.times[active]
    sigma = sigma_ns(q, event.settings.digitizer_output_factor, event.settings.timing_model)
    labels, pool_time = constant_bins(
        q, observed, sigma, lower, upper, bins, event.prompt_lower, event.prompt_upper,
        getattr(event, "requires_all_source_channels", False)
    )
    mass, moment, moments, shortcuts = histogram(effective, arrival, transfer, delay, angle, lower, upper, bins, labels)
    times = np.divide(moment, mass, out=np.full_like(moment, np.inf), where=mass > 0)
    times[-2:] = pool_time
    cache = dict(
        effective=effective, arrival=arrival, transfer=transfer, delay=delay, angle=angle, moments=moments,
        shortcuts=shortcuts, labels=labels, lower=lower, upper=upper, bins=bins
    )
    return np.ascontiguousarray(mass), np.ascontiguousarray(times), cache

@njit(cache=True)
def reverse(light, time, transfer, delay, angle, lower, upper, bins, moments, labels, shortcuts, gmass, gtime):
    output, clock = np.zeros_like(light), np.zeros_like(light)
    width = max(upper - lower, 1e-12) / bins
    for i in range(transfer.shape[0]):
        gradient = moment_scores(moments[:, :, i], gmass[:, i], gtime[:, i], width)
        for p in range(transfer.shape[1]):
            shortcut, tr, a = shortcuts[i, p], transfer[i, p], angle[i, p]
            if shortcut == -2:
                continue
            for s in range(light.shape[1]):
                if light[a, s, p] <= 0:
                    continue
                if shortcut >= 0:
                    output[a, s, p] += tr * gmass[2 * bins + shortcut, i]
                    continue
                tau = time[s, p] + delay[i, p]
                b = min(max(int((tau - lower) / width), 0), bins - 1)
                pool = labels[i, b]
                if pool >= 0:
                    output[a, s, p] += tr * gmass[2 * bins + pool, i]
                    continue
                x = tau - (lower + (b + 0.5) * width)
                output[a, s,
                       p] += tr * (gradient[0, b] + x * (gradient[1, b] + x * (gradient[2, b] + x * gradient[3, b])))
                clock[
                    a, s,
                    p] += (tr * light[a, s, p] * (gradient[1, b] + x * (2 * gradient[2, b] + 3 * x * gradient[3, b])))
    return output, clock

def pullback(plan, original, cache, gmass, gtime):
    old, patches, weights = plan[:3]
    names = (
        "effective", "arrival", "transfer", "delay", "angle", "lower", "upper", "bins", "moments", "labels", "shortcuts"
    )
    mass, clock = reverse(*(cache[name] for name in names), gmass, gtime)
    effective = cache["effective"]
    # A shared clock's sensitivity is proportional to each incoming component's contribution. This recovers the original
    # per-component clock derivatives.
    clock_per_mass = np.divide(clock, effective, out=np.zeros_like(clock), where=effective > 0)
    output, arrival = np.zeros_like(original), np.zeros_like(original)
    output[:, :old], arrival[:, :old] = mass[0, :, :old], clock[0, :, :old]
    shape = (len(original), len(weights), patches)
    output[:, old:] = np.einsum("bsp,mb->smp", mass[:, :, old:], weights).reshape(len(original), -1)
    output[original <= 0] = 0  # Match the existing positive-source support.
    arrival[:,
            old:] = (original[:, old:].reshape(shape) *
                     np.einsum("bsp,mb->smp", clock_per_mass[:, :, old:], weights)).reshape(len(original), -1)
    return output, arrival
