"""Curved primary illumination and conservative wall-point culling.

The tree skips a patch group only when all its cone residuals exceed a bound
on the unrepresented scattering width. The reference uses 40 standard
 deviations; the search proposal uses 12. Surviving sources retain their order.
"""

from licketyfit import NATIVE_INITIALIZER

import math
from licketyfit.physics.reflections.wall_interval_geometry import wall_segment, wall_endpoint_support, wall_receiver_direction, wall_cone_width
import numpy as np
from numba import njit

LEAF_SIZE = 32
CACHE = {}

@njit(cache=True)
def interval_density(f0, f1, sigma):
    if abs(f1 - f0) < 1e-8 * sigma:
        z = 0.5 * (f0 + f1) / sigma
        return math.exp(-0.5 * z * z) / (math.sqrt(2 * math.pi) * sigma)
    a = min(f0, f1) / (math.sqrt(2) * sigma)
    b = max(f0, f1) / (math.sqrt(2) * sigma)
    probability = (
        0.5 * (math.erfc(a) - math.erfc(b)) if a >= 0 else
        (0.5 * (math.erfc(-b) - math.erfc(-a)) if b <= 0 else 0.5 * (math.erf(b) - math.erf(a)))
    )
    return max(probability, 0.0) / abs(f1 - f0)

def refine_path(path, cov, subdivisions):
    s = np.asarray(path["s"])
    ss = np.unique(np.r_[*[s[:-1] + np.diff(s) * j / subdivisions for j in range(subdivisions)], s[-1]])

    def interp(x):
        x = np.asarray(x)
        shape = x.shape[1:]
        a = x.reshape(len(x), -1)
        return np.stack([np.interp(ss, s, a[:, j]) for j in range(a.shape[1])], axis=1).reshape((len(ss), ) + shape)

    out = {k: interp(path[k]) for k in ["position", "tangent", "cos_cherenkov", "frank_tamm", "particle_time_ns"]}
    out["tangent"] /= np.linalg.norm(out["tangent"], axis=1)[:, None]
    out["s"] = ss
    return out, interp(cov)

@njit(cache=True)
def ball_dot_bounds(center, radius, source, tangent):
    dx = center[0] - source[0]
    dy = center[1] - source[1]
    dz = center[2] - source[2]
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    if r <= radius:
        return -1.0, 1.0, 0.0
    c = max(-1.0, min(1.0, (tangent[0] * dx + tangent[1] * dy + tangent[2] * dz) / r))
    sn = radius / r
    cs = math.sqrt(max(1.0 - sn * sn, 0.0))
    perp = math.sqrt(max(1.0 - c * c, 0.0))
    lo = -1.0 if c <= -cs else c * cs - perp * sn
    hi = 1.0 if c >= cs else c * cs + perp * sn
    return lo - 1e-12, hi + 1e-12, r - radius

@njit(cache=True)
def reject_ball(center, radius, p0, p1, t0, t1, c0, c1, xx, xt, tt, ds, cutoff):
    lo0, hi0, r0 = ball_dot_bounds(center, radius, p0, t0)
    lo1, hi1, r1 = ball_dot_bounds(center, radius, p1, t1)
    rmin = max(min(r0, r1) - ds, 1e-12)
    vmax = (max(tt, 0.0) + 2 * abs(xt) / rmin + max(xx, 0.0) / (rmin * rmin)) * 1.0000000001 + 1e-14
    cut = cutoff * math.sqrt(vmax)
    return min(lo0 - c0, lo1 - c1) > cut or max(hi0 - c0, hi1 - c1) < -cut

def geometry(x):
    key = (id(x), LEAF_SIZE)
    if key in CACHE and CACHE[key][0] is x:
        return CACHE[key][1]
    centres = []
    radii = []
    left = []
    right = []
    starts = []
    stops = []
    ordering = []

    def build(indices):
        points = x[indices]
        low = points.min(0)
        high = points.max(0)
        center = 0.5 * (low + high)
        slot = len(centres)
        centres.append(center)
        radii.append(float(np.max(np.linalg.norm(points - center, axis=1))) * (1 + 1e-14) + 1e-8)
        left.append(-1)
        right.append(-1)
        starts.append(len(ordering))
        stops.append(-1)
        if len(indices) <= LEAF_SIZE:
            ordering.extend(indices)
        else:
            axis = int(np.argmax(high - low))
            idx = indices[np.argsort(points[:, axis], kind="stable")]
            middle = len(idx) // 2
            left[slot] = build(idx[:middle])
            right[slot] = build(idx[middle:])
        stops[slot] = len(ordering)
        return slot

    build(np.arange(len(x), dtype=np.int64))
    arrays = (
        np.asarray(centres), np.asarray(radii),
        *[np.asarray(a, np.int64) for a in [left, right, starts, stops, ordering]]
    )
    CACHE[key] = (x, arrays)
    return arrays

if not NATIVE_INITIALIZER:

    @njit(cache=True)
    def albedo_value_slope(cosine, table, row=1):
        """Linear optical response and its local slope; no fitted scale."""
        if cosine <= table[0, 0]:
            return table[row, 0], 0.0
        if cosine >= table[0, -1]:
            return table[row, -1], 0.0
        j = np.searchsorted(table[0], cosine) - 1
        slope = (table[row, j + 1] - table[row, j]) / (table[0, j + 1] - table[0, j])
        return table[row, j] + (cosine - table[0, j]) * slope, slope

def make_wall_illumination(unique=False):
    """Specialize physical-ray integration for ordinary or repeated angular patches.

    Repeated patches share geometry and keep separate optical response weights and output entries. The policy is
    constant when Numba compiles this function; it adds no runtime source loop in the ordinary path.
    """
    @njit(cache=True)
    def illuminate_tree(
        x, n, area, s, pos, tan, cone, ft, tof, cov, e1, e2, norm, radius, absorption, ngc, aggregate, centres, radii,
        left, right, starts, stops, order, sigma_cut, albedo_start=-1, albedo_table=None, albedo_stride=0
    ):
        mass = np.zeros((3 if aggregate else len(s) - 1, len(x)))
        times = np.zeros((0, 0)) if aggregate else np.zeros_like(mass)
        stats = np.zeros(3, np.int64)
        for k in range(len(s) - 1):
            ds, px, py, pz, tx, ty, tz, xx, xt, tt, c0, t0 = wall_segment(k, s, pos, tan, ft, tof, cov, norm)
            stack = np.empty(128, np.int64)
            stack[0] = 0
            top = 1
            while top:
                top -= 1
                node = stack[top]
                stats[0] += 1
                if reject_ball(
                    centres[node], radii[node], pos[k], pos[k + 1], tan[k], tan[k + 1], cone[k], cone[k + 1], xx, xt,
                    tt, ds, sigma_cut
                ):
                    stats[1] += 1
                    continue
                if left[node] >= 0:
                    if top + 2 > len(stack):
                        raise ValueError("Source tree stack capacity exceeded")
                    stack[top] = right[node]
                    stack[top + 1] = left[node]
                    top += 2
                    continue
                for entry in range(starts[node], stops[node]):
                    j = order[entry]
                    stats[2] += 1
                    f0, f1, outside = wall_endpoint_support(j, k, x, pos, tan, cone, ds, xx, xt, tt, sigma_cut)
                    if outside:
                        continue
                    r, rx, ry, rz, inc = wall_receiver_direction(j, x, n, px, py, pz)
                    if inc <= 0:
                        continue
                    if not NATIVE_INITIALIZER and not unique:
                        factor = 1.0
                        if albedo_table is not None and j >= albedo_start:
                            row = 1 + ((j - albedo_start) // albedo_stride if albedo_stride else 0)
                            factor = albedo_value_slope(inc, albedo_table, row)[0]
                        if aggregate and factor <= 0.0:
                            continue  # This angular mode carries no light on this ray.
                    sigma = wall_cone_width(rx, ry, rz, tx, ty, tz, r, e1, e2, xx, xt, tt)
                    d = interval_density(f0, f1, sigma)
                    arrival = t0 + r * ngc
                    if (d > 0):
                        value = (c0 * area[j] * inc * math.exp(-r / absorption) / (r * r + radius * radius) * d)
                        if unique:
                            modes = albedo_table.shape[0] - 1 if j >= albedo_start else 1
                            for angular_mode in range(modes):
                                target = j + angular_mode * albedo_stride
                                factor = albedo_value_slope(inc, albedo_table, angular_mode +
                                                            1)[0] if j >= albedo_start else 1.0
                                if factor <= 0.0:
                                    continue
                                weighted = value * factor
                                mass[0, target] += weighted
                                mass[1, target] += weighted * arrival
                                mass[2, target] += weighted * arrival * arrival
                        else:
                            if not NATIVE_INITIALIZER and albedo_table is not None and j >= albedo_start:
                                value *= factor
                            if aggregate:
                                mass[0, j] += value
                                mass[1, j] += value * arrival
                                mass[2, j] += value * arrival * arrival
                            else:
                                mass[k, j] = value
                    if not aggregate:
                        times[k, j] = arrival
        return mass, times, stats

    return illuminate_tree

illuminate_tree = make_wall_illumination()
