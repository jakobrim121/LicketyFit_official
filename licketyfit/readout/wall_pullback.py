"""Reverse positive wall-time bins, including their moving endpoints."""

from licketyfit import NATIVE_INITIALIZER

import math
from functools import lru_cache
import numpy as np
from numba import njit

@njit(cache=True)
def gauss_adjoint(m, mean, variance, third, gm0, gm1, gt0, gt1):
    """Adjoints of raw moments around a fixed origin, evaluated stably."""
    if variance <= 0.0:
        return np.array([gm0 - gt0 * mean / m, gt0 / m, 0.0, 0.0])
    skew = third / variance
    gap = np.sqrt(skew * skew + 4 * variance)
    upper = 0.5 * (skew + gap)
    difference = gm0 - gm1
    dm = gm1 + difference * upper / gap
    dmean = gt0 + gt1
    dlower = gt0
    dupper = gt1 + difference * m / gap
    dgap = -difference * m * upper / (gap * gap) + 0.5 * (dupper - dlower)
    dskew = 0.5 * (dupper + dlower) + dgap * skew / gap
    dv = dgap * 2 / gap - dskew * third / (variance * variance)
    dc = dskew / variance
    second = variance + mean * mean
    rawthird = third + 3 * mean * second - 2 * mean**3
    dmean += dc * (-3 * second + 6 * mean * mean) - 2 * mean * dv
    dsecond = dv - 3 * mean * dc
    return np.array([dm - (dc * rawthird + dsecond * second + dmean * mean) / m, dmean / m, dsecond / m, dc / m])

@njit(cache=True)
def lookup(label, t, labels, gm, gt, gap, gap_live, obs):
    for k in range(len(labels)):
        if labels[k] == label:
            return gm[k], gt[k]
    slot = 0 if t < obs else 1
    if not gap_live[slot]:
        raise ValueError("Primary wall atom lacks a packed identity or collapsed tail", label, t)
    return gap[slot], 0.0

@njit(cache=True)
def indexed_lookup(label, t, nb, regular_mass, regular_time, labels, gm, gt, gap, gap_live, obs):
    index = int(label - nb)
    if (0 <= index < len(regular_mass) and label == nb + index and not np.isnan(regular_mass[index])):
        return regular_mass[index], regular_time[index]
    return lookup(label, t, labels, gm, gt, gap, gap_live, obs)

@lru_cache(maxsize=8)
def make_wall_pullback(width_ns=0.0, reuse_forward=not NATIVE_INITIALIZER, indexed=False):
    """Specialize the shared reverse for one numerical time-grid policy.

    width_ns=0 selects adaptive source endpoints; a positive width selects an absolute grid. The qualified native core
    retains its accumulation order, while prepared forwards can reuse their exact bin moments. The policy is constant
    when Numba compiles the two functions.
    """
    # Indexed identities accelerate the regular fixed-grid atoms. Literal/gap atoms keep their original lookup.
    fixed_width = float(width_ns)

    @njit(cache=True)
    def receiver_vjp(mass, times, bins, nb, npoints, labels, gm, gt, obs, forward_bins=None):
        n = len(mass)
        regular_mass = np.full(2 * bins if indexed else 0, np.nan)
        regular_time = np.zeros(2 * bins if indexed else 0)
        if indexed:
            for k in range(len(labels)):
                index = int(labels[k] - nb)
                if (0 <= index < 2 * bins and labels[k] == nb + index and np.isnan(regular_mass[index])):
                    regular_mass[index], regular_time[index] = gm[k], gt[k]
        dm = np.zeros(n)
        dt = np.zeros(n)
        gap = np.zeros(2)
        gap_live = np.zeros(2, np.bool_)
        for k in range(len(labels)):
            if labels[k] == -1.0 or labels[k] == -2.0:
                slot = int(-1 - labels[k])
                gap[slot] = gm[k]
                gap_live[slot] = True
        lo = np.min(times)
        hi = np.max(times)
        if hi - lo < 1e-12:
            total = np.sum(mass)
            mean = np.sum(mass * times) / total
            a, b = (
                indexed_lookup(nb, mean, nb, regular_mass, regular_time, labels, gm, gt, gap, gap_live, obs)
                if indexed else lookup(nb, mean, labels, gm, gt, gap, gap_live, obs)
            )
            return a + b * (times - mean) / total, b * mass / total
        if fixed_width > 0.0:
            width = fixed_width
            lo = np.floor(lo / width) * width
        else:
            width = (hi - lo) / max(1, bins - 1)
        moments = np.zeros((4, bins))
        if not reuse_forward or forward_bins is None:
            for j in range(n):
                cell = max(0.0, min(float(bins - 1), (times[j] - lo) / width))
                left = min(bins - 2, int(cell)) if bins > 1 else 0
                f = cell - left if bins > 1 else 0.0
                for side in range(2 if bins > 1 else 1):
                    b = left + side
                    weight = mass[j] * (f if side else 1.0 - f)
                    if weight <= 0.0:
                        continue
                    x = times[j] - (lo + b * width)
                    old = moments[0, b]
                    total = old + weight
                    delta = x - moments[1, b]
                    r = weight / total
                    m2 = moments[2, b]
                    moments[3, b] += delta**3 * old * r * (1.0 - 2 * r) - 3 * delta * r * m2
                    moments[2, b] += delta * delta * old * r
                    moments[1, b] += delta * r
                    moments[0, b] = total
        gradients = np.zeros((4, bins))
        literal = np.zeros(bins, np.bool_)
        for b in range(bins):
            m = moments[0, b]
            if forward_bins is not None:
                m = forward_bins[0, b]
            if m <= 0.0:
                continue
            mean = moments[1, b]
            variance = max(moments[2, b] / m, 0.0)
            branch = 0
            if forward_bins is not None:
                mean = forward_bins[1, b]
                variance = forward_bins[2, b]
                branch = int(forward_bins[4, b])
            origin = lo + b * width
            if branch == 1 or (branch == 0 and variance < 1e-24 * width * width):
                a, t = (
                    indexed_lookup(
                        nb + 2 * b, origin + mean, nb, regular_mass, regular_time, labels, gm, gt, gap, gap_live, obs
                    ) if indexed else lookup(nb + 2 * b, origin + mean, labels, gm, gt, gap, gap_live, obs)
                )
                gradients[:, b] = gauss_adjoint(m, mean, 0.0, 0.0, a, 0.0, t, 0.0)
                continue
            if branch == 3:
                literal[b] = True
                continue
            third = moments[3, b] / m if forward_bins is None else forward_bins[3, b]
            skew = third / variance
            gap_width = math.sqrt(skew * skew + 4 * variance)
            lower = (-2 * variance / (skew + gap_width) if skew >= 0 else 0.5 * (skew - gap_width))
            upper = (2 * variance / (gap_width - skew) if skew <= 0 else 0.5 * (skew + gap_width))
            left_mass = m * upper / gap_width
            right_mass = m - left_mass
            lt = origin + mean + lower
            rt = origin + mean + upper
            if forward_bins is not None:
                left_mass = forward_bins[5, b]
                right_mass = forward_bins[6, b]
                lt = forward_bins[7, b]
                rt = forward_bins[8, b]
            lowbin = max(lo, lo + (b - 1) * width)
            highbin = min(hi, lo + (b + 1) * width)
            if (
                left_mass < 0.0 or right_mass < 0.0 or not np.isfinite(lt + rt) or lt < lowbin - 1e-8
                or rt > highbin + 1e-8
            ):
                literal[b] = True
                continue
            if lt < lowbin - 1e-12 or rt > highbin + 1e-12:
                raise ValueError("Clamped primary Gauss node requires a branch derivative")
            a0, t0 = (
                indexed_lookup(nb + 2 * b, lt, nb, regular_mass, regular_time, labels, gm, gt, gap, gap_live, obs)
                if indexed else lookup(nb + 2 * b, lt, labels, gm, gt, gap, gap_live, obs)
            )
            a1, t1 = (
                indexed_lookup(nb + 2 * b + 1, rt, nb, regular_mass, regular_time, labels, gm, gt, gap, gap_live, obs)
                if indexed else lookup(nb + 2 * b + 1, rt, labels, gm, gt, gap, gap_live, obs)
            )
            gradients[:, b] = gauss_adjoint(m, mean, variance, third, a0, a1, t0, t1)
        dlo = 0.0
        dhi = 0.0
        for j in range(n):
            cell = max(0.0, min(float(bins - 1), (times[j] - lo) / width))
            left = min(bins - 2, int(cell)) if bins > 1 else 0
            f = cell - left if bins > 1 else 0.0
            if indexed:
                value0, value1 = 0.0, 0.0
            else:
                values = np.zeros(2)
            for side in range(2 if bins > 1 else 1):
                b = left + side
                fraction = f if side else 1.0 - f
                if literal[b]:
                    if fraction <= 0.0:
                        continue
                    a, t = lookup(1.0e9 + b * npoints + j, times[j], labels, gm, gt, gap, gap_live, obs)
                    dt[j] += t
                else:
                    x = times[j] - (lo + b * width)
                    g = gradients[:, b]
                    a = g[0] + x * (g[1] + x * (g[2] + x * g[3]))
                    dt[j] += mass[j] * fraction * (g[1] + x * (2 * g[2] + 3 * x * g[3]))
                if indexed:
                    if side:
                        value1 = a
                    else:
                        value0 = a
                    dm[j] += fraction * a
                else:
                    values[side] = a
                    dm[j] += fraction * values[side]
            if bins > 1:
                dcell = mass[j] * ((value1 - value0) if indexed else (values[1] - values[0]))
                dt[j] += dcell / width
                dlo += dcell * (cell / (bins - 1) - 1.0) / width
                dhi -= dcell * cell / ((bins - 1) * width)
        if fixed_width <= 0.0:
            # Adaptive endpoints move with the first/last source. A fixed grid's origin is piecewise constant and has no
            # endpoint derivative.
            dt[np.argmin(times)] += dlo
            dt[np.argmax(times)] += dhi
        return dm, dt

    return receiver_vjp, make_wall_transport_pullback(receiver_vjp)

@lru_cache(maxsize=8)
def make_wall_transport_pullback(receiver_vjp, constant_groups=False):
    """Map a receiver-time reverse to illumination and incident wall times."""
    @njit(cache=True)
    def wall_vjp(
        illumination, incident, transfer, offset, active, keep, relocated, t0, bins, nb, offsets, labels,
        packed_gradient, time_gradient, obs, forward_bins=None
    ):
        dl = np.zeros_like(illumination)
        di = np.zeros_like(incident)
        tail_adjoint = np.zeros(len(active))
        for i in range(len(active)):
            start = offsets[i]
            stop = offsets[i + 1]
            if start == stop:
                continue
            receiver = active[i]
            own = np.empty(stop - start)
            prefix = 0.0
            for k in range(start, stop):
                own[k - start] = packed_gradient[0, k] + prefix
                prefix += packed_gradient[2, k]
            if constant_groups:
                constant = True
                for k in range(start, stop):
                    if own[k - start] != own[0] or time_gradient[k] != 0.0:
                        constant = False
                if constant:
                    # A constant atom score has no timing derivative. Sum its identical contribution once per patch.
                    for p in keep:
                        if illumination[p] * transfer[receiver, p] > 0.0:
                            dl[p] += own[0] * transfer[receiver, p]
                    if relocated[i] > 0.0:
                        tail_adjoint[i] = own[0]
                    continue
            points = np.empty(len(keep), np.int64)
            mass = np.empty(len(keep))
            times = np.empty(len(keep))
            count = 0
            for p in keep:
                value = illumination[p] * transfer[receiver, p]
                if value <= 0.0:
                    continue
                points[count] = p
                mass[count] = value
                times[count] = incident[p] + offset[receiver, p] + t0
                count += 1
            if count == 0:
                continue
            dmass, dtime = receiver_vjp(
                mass[:count], times[:count], bins, nb, len(illumination), labels[start:stop], own,
                time_gradient[start:stop], obs[i], None if forward_bins is None else forward_bins[:, i, :]
            )
            if relocated[i] > 0.0:
                total = np.sum(mass[:count])
                mean = np.sum(mass[:count] * times[:count]) / total
                gap = np.zeros(2)
                gap_live = np.zeros(2, np.bool_)
                for k in range(start, stop):
                    if labels[k] == -1.0 or labels[k] == -2.0:
                        slot = int(-1 - labels[k])
                        gap[slot] = own[k - start]
                        gap_live[slot] = True
                a, b = lookup(9.0e12, mean, labels[start:stop], own, time_gradient[start:stop], gap, gap_live, obs[i])
                tail_adjoint[i] = a
                dmass += b * (times[:count] - mean) / total
                dtime += b * mass[:count] / total
            for j in range(count):
                p = points[j]
                dl[p] += dmass[j] * transfer[receiver, p]
                di[p] += dtime[j]
        return dl, di, tail_adjoint

    return wall_vjp

receiver_vjp, wall_vjp = make_wall_pullback()
