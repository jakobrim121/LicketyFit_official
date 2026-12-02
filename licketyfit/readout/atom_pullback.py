"""Reverse photon-atom packing and reflected-time moment compression."""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from numba import njit
if not NATIVE_INITIALIZER:

    @njit(cache=True)
    def moment_scores(moments, gmu, gtime, width):
        """Reverse two-node Gauss quadrature at one receiver."""
        bins = moments.shape[1]
        gradient = np.zeros_like(moments)
        for b in range(bins):
            mass = moments[0, b]
            if mass <= 0:
                continue
            mean = moments[1, b] / mass
            second = moments[2, b] / mass
            variance = max(second - mean * mean, 0.0)
            if variance <= 1e-20 * max(1.0, width * width):
                gradient[0, b] = gmu[2 * b] - gtime[2 * b] * mean / mass
                gradient[1, b] = gtime[2 * b] / mass
                continue
            raw_third = moments[3, b] / mass
            third = raw_third - 3 * mean * second + 2 * mean * mean * mean
            skew = third / variance
            gap = np.sqrt(skew * skew + 4 * variance)
            upper = 0.5 * (skew + gap)
            dleft = gmu[2 * b] - gmu[2 * b + 1]
            dmass = gmu[2 * b + 1] + dleft * upper / gap
            dmean = gtime[2 * b] + gtime[2 * b + 1]
            dlower = gtime[2 * b]
            dupper = gtime[2 * b + 1] + dleft * mass / gap
            dgap = -dleft * mass * upper / (gap * gap) + 0.5 * (dupper - dlower)
            dskew = 0.5 * (dupper + dlower) + dgap * skew / gap
            dvariance = dgap * 2 / gap - dskew * third / (variance * variance)
            dthird = dskew / variance
            dmean += dthird * (-3 * second + 6 * mean * mean) - 2 * mean * dvariance
            dsecond = -3 * mean * dthird + dvariance
            gradient[0, b] = (dmass - (dthird * raw_third + dsecond * second + dmean * mean) / mass)
            gradient[1, b] = dmean / mass
            gradient[2, b] = dsecond / mass
            gradient[3, b] = dthird / mass
        return gradient

@njit(cache=True)
def histogram_pullback(
    light, incident, transfer, offset, tmin, tmax, bins, gmu, gtime, with_time=False, forward_moments=None
):
    """Reverse the unchanged electron-wall Gauss2 moment map."""
    ns, npatch = light.shape
    na = transfer.shape[0]
    width = max(tmax - tmin, 1e-12) / bins
    output = np.zeros_like(light)
    time_output = np.zeros_like(light)
    if not NATIVE_INITIALIZER:
        # Reuse this positive support in both passes, preserving addition order.
        source, patch = np.nonzero(light > 0)
    for i in range(na):
        if NATIVE_INITIALIZER:
            moments = np.zeros((4, bins))
            for s in range(ns):
                for p in range(npatch):
                    weight = light[s, p] * transfer[i, p]
                    if weight <= 0:
                        continue
                    tau = incident[s, p] + offset[i, p]
                    b = min(max(int((tau - tmin) / width), 0), bins - 1)
                    x = tau - (tmin + (b + 0.5) * width)
                    moments[0, b] += weight
                    moments[1, b] += weight * x
                    moments[2, b] += weight * x * x
                    moments[3, b] += weight * x * x * x
        else:
            if forward_moments is not None:
                moments = forward_moments[:, :, i]
            else:
                moments = np.zeros((4, bins))
                for k in range(len(source)):
                    s, p = source[k], patch[k]
                    weight = light[s, p] * transfer[i, p]
                    if weight <= 0:
                        continue
                    tau = incident[s, p] + offset[i, p]
                    b = min(max(int((tau - tmin) / width), 0), bins - 1)
                    x = tau - (tmin + (b + 0.5) * width)
                    moments[0, b] += weight
                    moments[1, b] += weight * x
                    moments[2, b] += weight * x * x
                    moments[3, b] += weight * x * x * x
        gradient = ((np.zeros_like(moments)) if NATIVE_INITIALIZER else
                    (moment_scores(moments, gmu[:, i], gtime[:, i], width)))
        if NATIVE_INITIALIZER:
            for b in range(bins):
                mass = moments[0, b]
                if mass <= 0:
                    continue
                mean = moments[1, b] / mass
                second = moments[2, b] / mass
                variance = max(second - mean * mean, 0.0)
                if variance <= 1e-20 * max(1.0, width * width):
                    gradient[0, b] = gmu[2 * b, i] - gtime[2 * b, i] * mean / mass
                    gradient[1, b] = gtime[2 * b, i] / mass
                    continue
                raw_third = moments[3, b] / mass
                third = raw_third - 3 * mean * second + 2 * mean * mean * mean
                skew = third / variance
                gap = np.sqrt(skew * skew + 4 * variance)
                upper = 0.5 * (skew + gap)
                dleft = gmu[2 * b, i] - gmu[2 * b + 1, i]
                dmass = gmu[2 * b + 1, i] + dleft * upper / gap
                dmean = gtime[2 * b, i] + gtime[2 * b + 1, i]
                dlower = gtime[2 * b, i]
                dupper = gtime[2 * b + 1, i] + dleft * mass / gap
                dgap = -dleft * mass * upper / (gap * gap) + 0.5 * (dupper - dlower)
                dskew = 0.5 * (dupper + dlower) + dgap * skew / gap
                dvariance = dgap * 2 / gap - dskew * third / (variance * variance)
                dthird = dskew / variance
                dmean += dthird * (-3 * second + 6 * mean * mean) - 2 * mean * dvariance
                dsecond = -3 * mean * dthird + dvariance
                gradient[0, b] = (dmass - (dthird * raw_third + dsecond * second + dmean * mean) / mass)
                gradient[1, b] = dmean / mass
                gradient[2, b] = dsecond / mass
                gradient[3, b] = dthird / mass
        else:
            for k in range(len(source)):
                s, p = source[k], patch[k]
                tr = transfer[i, p]
                if tr <= 0:
                    continue
                tau = incident[s, p] + offset[i, p]
                b = min(max(int((tau - tmin) / width), 0), bins - 1)
                x = tau - (tmin + (b + 0.5) * width)
                output[s, p] += tr * (gradient[0, b] + x * (gradient[1, b] + x * (gradient[2, b] + x * gradient[3, b])))
                if with_time:
                    time_output[
                        s,
                        p] += (tr * light[s, p] * (gradient[1, b] + x * (2 * gradient[2, b] + 3 * x * gradient[3, b])))
        if NATIVE_INITIALIZER:
            for s in range(ns):
                for p in range(npatch):
                    tr = transfer[i, p]
                    if tr <= 0 or light[s, p] <= 0:
                        continue
                    tau = incident[s, p] + offset[i, p]
                    b = min(max(int((tau - tmin) / width), 0), bins - 1)
                    x = tau - (tmin + (b + 0.5) * width)
                    output[
                        s,
                        p] += tr * (gradient[0, b] + x * (gradient[1, b] + x * (gradient[2, b] + x * gradient[3, b])))
                    if with_time:
                        time_output[s, p] += (
                            tr * light[s, p] * (gradient[1, b] + x * (2 * gradient[2, b] + 3 * x * gradient[3, b]))
                        )
    return output, time_output

@njit(cache=True)
def input_kernel(mu, times, offsets, labels, packed_gradient, time_gradient, observed, kind=1):
    gm = np.zeros_like(mu)
    gt = np.zeros_like(mu)
    for i in range(mu.shape[1]):
        present = np.zeros(mu.shape[0], np.bool_)
        gap = np.zeros(2)
        has_gap = np.zeros(2, np.bool_)
        prefix = 0.0
        for k in range(offsets[i], offsets[i + 1]):
            mass = packed_gradient[kind, k] + prefix
            prefix += packed_gradient[2 + kind, k]
            label = labels[k]
            if 0 <= label < mu.shape[0]:
                j = int(label)
                gm[j, i] = mass
                gt[j, i] = time_gradient[k]
                present[j] = True
            elif label == -1 or label == -2:
                slot = int(-1 - label)
                gap[slot] = mass
                has_gap[slot] = True
        for j in range(mu.shape[0]):
            if mu[j, i] <= 0 or not np.isfinite(times[j, i]) or present[j]:
                continue
            slot = 0 if times[j, i] < observed[i] else 1
            if not has_gap[slot]:
                raise ValueError("Unmatched live source atom")
            gm[j, i] = gap[slot]
    return gm, gt
