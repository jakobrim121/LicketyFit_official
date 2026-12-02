"""Reverse the same curved-wall integral used by the light prediction.

Endpoint positions and tangents carry the coherent bending derivatives. The conditional residual-scattering covariance
stays fixed for these axes.
"""

from licketyfit import NATIVE_INITIALIZER

import math
from licketyfit.physics.reflections.wall_interval_geometry import wall_segment, wall_endpoint_support, wall_receiver_direction, wall_cone_width
import numpy as np
from numba import njit
if NATIVE_INITIALIZER:
    from .wall_illumination import interval_density, reject_ball
else:
    from .wall_illumination import interval_density, reject_ball, albedo_value_slope

@njit(cache=True)
def interval_partials(f0, f1, sigma, value):
    difference = f1 - f0
    if abs(difference) < 1e-8 * sigma:
        z = 0.5 * (f0 + f1) / sigma
        return (-0.5 * z * value / sigma, -0.5 * z * value / sigma, (z * z - 1) * value / sigma)
    if abs(difference) < 1e-3 * sigma:
        # Differentiate the Gaussian integral directly when subtracting two almost equal endpoint densities would lose
        # significant digits.
        d0 = 0.0
        d1 = 0.0
        ds = 0.0
        for a, w in ((0.1127016653792583, 5 / 18), (0.5, 4 / 9), (0.8872983346207417, 5 / 18)):
            z = (f0 + a * difference) / sigma
            density = math.exp(-0.5 * z * z) / (math.sqrt(2 * math.pi) * sigma)
            derivative = -z * density / sigma
            d0 += w * (1 - a) * derivative
            d1 += w * a * derivative
            ds += w * (z * z - 1) * density / sigma
        return d0, d1, ds
    p0 = math.exp(-0.5 * (f0 / sigma)**2) / (math.sqrt(2 * math.pi) * sigma)
    p1 = math.exp(-0.5 * (f1 / sigma)**2) / (math.sqrt(2 * math.pi) * sigma)
    return ((value - p0) / difference, (p1 - value) / difference, (f0 * p0 - f1 * p1) / (sigma * difference))

# Small tuples keep these three-component vectors in registers inside the compiled wall loop. Allocating NumPy arrays
# here costs time for every patch.
@njit(cache=True, inline="always")
def vec(a):
    return (a[0], a[1], a[2])

@njit(cache=True, inline="always")
def plus(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

@njit(cache=True, inline="always")
def minus(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

@njit(cache=True, inline="always")
def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)

@njit(cache=True, inline="always")
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

@njit(cache=True)
def mass_partials(
    x, normal, p0, p1, t0, t1, e1, e2, vxx, vxt, vtt, radius, absorption, f0, f1, sigma_density, value,
    incidence_log_slope=0.0
):
    p0, p1, t0, t1, e1, e2, x, normal = (vec(p0), vec(p1), vec(t0), vec(t1), vec(e1), vec(e2), vec(x), vec(normal))
    p = scale(plus(p0, p1), 0.5)
    raw = scale(plus(t0, t1), 0.5)
    tn = math.sqrt(dot(raw, raw))
    t = scale(raw, 1 / tn)
    ray = minus(x, p)
    r = math.sqrt(dot(ray, ray))
    v = scale(ray, 1 / r)
    inc = dot(v, normal)
    cv = dot(t, v)
    g = scale(minus(t, scale(v, cv)), 1 / r)
    a1 = -dot(g, e1)
    a2 = -dot(g, e2)
    b1 = dot(v, e1)
    b2 = dot(v, e2)
    variance = (vtt * (b1 * b1 + b2 * b2) + 2 * vxt * (a1 * b1 + a2 * b2) + vxx * (a1 * a1 + a2 * a2))
    sigma = math.sqrt(max(variance, 1e-14))
    d0, d1, ds = interval_partials(f0, f1, sigma, sigma_density)
    amplitude = value / sigma_density
    df0 = amplitude * d0
    df1 = amplitude * d1
    dv = amplitude * ds / (2 * sigma) if variance > 1e-14 else 0.0
    ga1 = 2 * dv * (vxx * a1 + vxt * b1)
    ga2 = 2 * dv * (vxx * a2 + vxt * b2)
    gb1 = 2 * dv * (vtt * b1 + vxt * a1)
    gb2 = 2 * dv * (vtt * b2 + vxt * a2)
    gg = minus(scale(e1, -ga1), scale(e2, ga2))
    gv = minus(plus(plus(scale(e1, gb1), scale(e2, gb2)), scale(normal, value / inc)), scale(gg, cv / r))
    if not NATIVE_INITIALIZER:
        if incidence_log_slope != 0.0:
            gv = plus(gv, scale(normal, value * incidence_log_slope))
    gr = value * (-1 / absorption - 2 * r / (r * r + radius * radius)) - dot(gg, g) / r
    gcv = -dot(gg, v) / r
    gt = plus(scale(gg, 1 / r), scale(v, gcv))
    gv = plus(gv, scale(t, gcv))
    gp = scale(plus(scale(minus(gv, scale(v, dot(v, gv))), 1 / r), scale(v, gr)), -1.0)
    gt = scale(minus(gt, scale(t, dot(t, gt))), 1 / tn)
    ray0 = minus(x, p0)
    r0 = math.sqrt(dot(ray0, ray0))
    v0 = scale(ray0, 1 / r0)
    cv0 = dot(t0, v0)
    ray1 = minus(x, p1)
    r1 = math.sqrt(dot(ray1, ray1))
    v1 = scale(ray1, 1 / r1)
    cv1 = dot(t1, v1)
    return (
        minus(scale(gp, 0.5), scale(minus(t0, scale(v0, cv0)), df0 / r0)),
        minus(scale(gp, 0.5), scale(minus(t1, scale(v1, cv1)), df1 / r1)), plus(scale(gt, 0.5), scale(v0, df0)),
        plus(scale(gt, 0.5), scale(v1, df1)), plus(scale(g, -ga1), scale(v, gb1)), plus(scale(g, -ga2), scale(v, gb2))
    )

def make_wall_illumination_reverse(unique=False):
    """Specialize physical-ray integration for ordinary or repeated angular patches.

    Repeated patches share geometry and keep separate optical response weights and output entries. The policy is
    constant when Numba compiles this function; it adds no runtime source loop in the ordinary path.
    """
    @njit(cache=True)
    def illuminate_tree_derivative(
        x, n, area, s, pos, tan, cone, ft, tof, cov, e1, e2, norm, radius, absorption, ngc, aggregate, centres, radii,
        left, right, starts, stops, order, sigma_cut, light_score, time_score, source_total, source_mean, dposition,
        dtangent, navigation, retain_timing, frame_derivative, albedo_start=-1, albedo_table=None, albedo_stride=0
    ):
        mass = np.zeros((3 if aggregate else len(s) - 1, len(x)))
        times = np.zeros((0, 0)) if aggregate else np.zeros_like(mass)
        stats = np.zeros(3, np.int64)
        position_adjoint = np.zeros_like(pos)
        tangent_adjoint = np.zeros_like(tan)
        frame_adjoint = np.zeros((2, 3))
        source_jacobian = np.zeros((len(x), dposition.shape[-1] if navigation else 0))
        source_time_jacobian = np.zeros((len(x), dposition.shape[-1] if retain_timing else 0))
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
                        factor, slope = 1.0, 0.0
                        if albedo_table is not None and j >= albedo_start:
                            row = 1 + ((j - albedo_start) // albedo_stride if albedo_stride else 0)
                            factor, slope = albedo_value_slope(inc, albedo_table, row)
                        if aggregate and factor <= 0.0:
                            continue  # Outside this nonnegative angular mode's support.
                    sigma = wall_cone_width(rx, ry, rz, tx, ty, tz, r, e1, e2, xx, xt, tt)
                    d = interval_density(f0, f1, sigma)
                    arrival = t0 + r * ngc
                    if (d > 0):
                        value = (c0 * area[j] * inc * math.exp(-r / absorption) / (r * r + radius * radius) * d)
                        if not NATIVE_INITIALIZER and not unique:
                            incidence_log_slope = 0.0
                            if albedo_table is not None and j >= albedo_start:
                                if factor <= 0.0:
                                    continue  # Outside this nonnegative angular mode's support.
                                value *= factor
                                incidence_log_slope = slope / factor
                        base_value = value
                        modes = (albedo_table.shape[0] - 1 if j >= albedo_start else 1) if unique else 1
                        for angular_mode in range(modes):
                            target = j + angular_mode * albedo_stride if unique else j
                            if unique:
                                factor, slope = albedo_value_slope(inc, albedo_table, angular_mode +
                                                                   1) if j >= albedo_start else (1.0, 0.0)
                                if factor <= 0.0:
                                    continue
                                value = base_value * factor
                                incidence_log_slope = slope / factor
                            gp0, gp1, gt0, gt1, ge1, ge2 = ((
                                mass_partials(
                                    x[j], n[j], pos[k], pos[k + 1], tan[k], tan[k + 1], e1, e2, xx, xt, tt, radius,
                                    absorption, f0, f1, d, value
                                )
                            ) if NATIVE_INITIALIZER else (
                                mass_partials(
                                    x[j], n[j], pos[k], pos[k + 1], tan[k], tan[k + 1], e1, e2, xx, xt, tt, radius,
                                    absorption, f0, f1, d, value, incidence_log_slope
                                )
                            ))
                            gv = light_score[target]
                            gc = 0.0
                            if source_total[target] > 0.0:
                                gv += (time_score[target] * (arrival - source_mean[target]) / source_total[target])
                                gc = time_score[target] * value / source_total[target]
                            for component in range(3):
                                position_adjoint[k, component] += gv * gp0[component]
                                position_adjoint[k + 1, component] += gv * gp1[component]
                                tangent_adjoint[k, component] += gv * gt0[component]
                                tangent_adjoint[k + 1, component] += gv * gt1[component]
                                frame_adjoint[0, component] += gv * ge1[component]
                                frame_adjoint[1, component] += gv * ge2[component]
                            position_adjoint[k, 0] -= 0.5 * gc * ngc * rx
                            position_adjoint[k + 1, 0] -= 0.5 * gc * ngc * rx
                            position_adjoint[k, 1] -= 0.5 * gc * ngc * ry
                            position_adjoint[k + 1, 1] -= 0.5 * gc * ngc * ry
                            position_adjoint[k, 2] -= 0.5 * gc * ngc * rz
                            position_adjoint[k + 1, 2] -= 0.5 * gc * ngc * rz
                            if navigation:
                                for mode in range(dposition.shape[-1]):
                                    directional_mass = 0.0
                                    for component in range(3):
                                        directional_mass += (
                                            gp0[component] * dposition[k, component, mode] +
                                            gp1[component] * dposition[k + 1, component, mode] +
                                            gt0[component] * dtangent[k, component, mode] +
                                            gt1[component] * dtangent[k + 1, component, mode]
                                        )
                                    if mode >= dposition.shape[-1] - 2:
                                        for component in range(3):
                                            directional_mass += (
                                                ge1[component] * frame_derivative[0, component, mode] +
                                                ge2[component] * frame_derivative[1, component, mode]
                                            )
                                    source_jacobian[target, mode] += directional_mass
                                    if retain_timing and source_total[target] > 0.0:
                                        directional_time = (
                                            -0.5 * ngc * (
                                                rx * (dposition[k, 0, mode] + dposition[k + 1, 0, mode]) + ry *
                                                (dposition[k, 1, mode] + dposition[k + 1, 1, mode]) + rz *
                                                (dposition[k, 2, mode] + dposition[k + 1, 2, mode])
                                            )
                                        )
                                        source_time_jacobian[target, mode] += (
                                            directional_mass *
                                            (arrival - source_mean[target]) + value * directional_time
                                        ) / source_total[target]
                            if aggregate:
                                mass[0, target] += value
                                mass[1, target] += value * arrival
                                mass[2, target] += value * arrival * arrival
                            else:
                                mass[k, target] = value
                    if not aggregate:
                        times[k, j] = arrival
        return (
            mass, times, stats, position_adjoint, tangent_adjoint, source_jacobian, source_time_jacobian, frame_adjoint
        )

    return illuminate_tree_derivative

illuminate_tree_derivative = make_wall_illumination_reverse()
