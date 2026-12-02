"""Smooth positive grouping of electron-return photons.

The forward and reverse use the same time partition and positive Gaussian moment atoms. Source emission physics and
priors are supplied separately.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from numba import njit
from licketyfit.physics.reflections import factorized_return_timing as original
from licketyfit.physics.reflections.curved_reflection import gaussian_nodes
from licketyfit.readout.atom_pullback import moment_scores

@njit(cache=True)
def neighbours(tau, lower, width, bins):
    coordinate = (tau - lower) / width - 0.5
    left = min(max(int(np.floor(coordinate)), 0), bins - 2)
    fraction = min(max(coordinate - left, 0.0), 1.0)
    share = fraction * fraction * (3.0 - 2.0 * fraction)
    slope = 6.0 * fraction * (1.0 - fraction) / width
    return left, share, slope

@njit(cache=True)
def histogram(light, time, transfer, delay, angle, lower, upper, bins, labels):
    channels, patches = transfer.shape
    width = (upper - lower) / bins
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
    for i in range(channels):
        local = np.zeros((4, bins))
        for p in range(patches):
            a, tr = angle[i, p], transfer[i, p]
            if tr <= 0 or total[a, p] <= 0:
                continue
            first = neighbours(earliest[a, p] + delay[i, p], lower, width, bins)[0]
            last = neighbours(latest[a, p] + delay[i, p], lower, width, bins)[0] + 1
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
                left, share, _ = neighbours(tau, lower, width, bins)
                for b, fraction in ((left, 1.0 - share), (left + 1, share)):
                    mass = weight * fraction
                    pool = labels[i, b]
                    if pool >= 0:
                        pooled[pool, i] += mass
                    else:
                        x = tau - (lower + (b + 0.5) * width)
                        local[0, b] += mass
                        local[1, b] += mass * x
                        local[2, b] += mass * x * x
                        local[3, b] += mass * x * x * x
        moments[:, :, i] = local
    mass, moment = gaussian_nodes(moments, lower, upper)
    return (np.vstack((mass, pooled)), np.vstack((moment, np.zeros_like(pooled))), moments, shortcuts)

@njit(cache=True, inline="always")
def scores(gradient, labels, gmass, tau, lower, width, bins, channel, group):
    pool = labels[channel, group]
    if pool >= 0:
        return gmass[2 * bins + pool, channel], 0.0
    x = tau - (lower + (group + 0.5) * width)
    mass = gradient[0, group] + x * (gradient[1, group] + x * (gradient[2, group] + x * gradient[3, group]))
    clock = gradient[1, group] + x * (2 * gradient[2, group] + 3 * x * gradient[3, group])
    return mass, clock

def make_reverse(pooled=False):
    """Specialize the identical moment adjoint with optional constant-patch score reuse."""
    @njit(cache=True)
    def reverse(light, time, transfer, delay, angle, lower, upper, bins, moments, labels, shortcuts, gmass, gtime):
        output, clock = np.zeros_like(light), np.zeros_like(light)
        pooled_score = np.zeros((light.shape[0], light.shape[2]))
        width = (upper - lower) / bins
        for i in range(transfer.shape[0]):
            gradient = moment_scores(moments[:, :, i], gmass[:, i], gtime[:, i], width)
            for p in range(transfer.shape[1]):
                shortcut, tr, a = shortcuts[i, p], transfer[i, p], angle[i, p]
                if shortcut == -2:
                    continue
                if pooled and shortcut >= 0:
                    pooled_score[a, p] += tr * gmass[2 * bins + shortcut, i]
                    continue
                for s in range(light.shape[1]):
                    if light[a, s, p] <= 0:
                        continue
                    if shortcut >= 0:
                        output[a, s, p] += tr * gmass[2 * bins + shortcut, i]
                        continue
                    tau = time[s, p] + delay[i, p]
                    left, share, slope = neighbours(tau, lower, width, bins)
                    mass0, time0 = scores(gradient, labels, gmass, tau, lower, width, bins, i, left)
                    mass1, time1 = scores(gradient, labels, gmass, tau, lower, width, bins, i, left + 1)
                    output[a, s, p] += tr * ((1.0 - share) * mass0 + share * mass1)
                    clock[
                        a, s,
                        p] += (tr * light[a, s, p] * ((1.0 - share) * time0 + share * time1 + slope * (mass1 - mass0)))
        if pooled:
            for a in range(light.shape[0]):
                for s in range(light.shape[1]):
                    for p in range(light.shape[2]):
                        if light[a, s, p] > 0:
                            output[a, s, p] += pooled_score[a, p]
        return output, clock

    return reverse

reverse = make_reverse()

@contextmanager
def installed(fitter, width_ns):
    assert fitter.profile.name in ("WCTE", "IWCD") and width_ns > 0
    old_pack, old_pullback, old_labels = (original.pack, original.pullback, original.constant_bins)

    def expanded_labels(q, observed, sigma, lower, upper, bins, *args):
        # A group receives photons up to one grid spacing on either side of its centre. Pool it only if that entire
        # support has one readout law.
        width = (upper - lower) / bins
        labels, times = old_labels(q, observed, sigma, lower - 0.5 * width, upper + 0.5 * width, bins + 1, *args)
        same = labels[:, :-1] == labels[:, 1:]
        return np.where(same, labels[:, :-1], -1).astype(np.int8), times

    def pack(plan, light, time, lower, upper, bins, event, active):
        if bins != 16 or not np.any(light > 0):
            return old_pack(plan, light, time, lower, upper, bins, event, active)
        first = np.floor(lower / width_ns) * width_ns
        last = max(first + width_ns, np.ceil(upper / width_ns) * width_ns)
        count = int(round((last - first) / width_ns)) + 1
        assert 2 <= count <= 4096, "Unexpected return-light time extent"
        with patch.object(original, "histogram", histogram), patch.object(original, "constant_bins", expanded_labels):
            mass, times, cache = old_pack(
                plan, light, time, first - 0.5 * width_ns, last + 0.5 * width_ns, count, event, active
            )
        cache["continuous_grid_ns"] = width_ns
        return mass, times, cache

    def pullback(plan, light, cache, gmass, gtime):
        if "continuous_grid_ns" not in cache:
            return old_pullback(plan, light, cache, gmass, gtime)
        with patch.object(original, "reverse", reverse):
            return old_pullback(plan, light, cache, gmass, gtime)

    with patch.object(original, "pack", pack), patch.object(original, "pullback", pullback):
        yield
