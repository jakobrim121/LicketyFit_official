"""Geometry shared by primary wall-light values and their reverses.

The three stages describe one emitting interval: midpoint path state, conservative ray support, and residual-scattering
width. They are inlined into each output pass; no tuple allocation or extra source loop is required. Distances are mm.
Cone residuals and their Gaussian width are dimensionless.
"""
import math
from numba import njit

@njit(cache=True, inline="always")
def wall_segment(k, s, pos, tan, ft, tof, cov, norm):
    """Midpoint position, normalized tangent, covariance, yield and clock."""
    ds = s[k + 1] - s[k]
    px = 0.5 * (pos[k, 0] + pos[k + 1, 0])
    py = 0.5 * (pos[k, 1] + pos[k + 1, 1])
    pz = 0.5 * (pos[k, 2] + pos[k + 1, 2])
    tx = 0.5 * (tan[k, 0] + tan[k + 1, 0])
    ty = 0.5 * (tan[k, 1] + tan[k + 1, 1])
    tz = 0.5 * (tan[k, 2] + tan[k + 1, 2])
    tn = math.sqrt(tx * tx + ty * ty + tz * tz)
    tx /= tn
    ty /= tn
    tz /= tn
    xx = 0.5 * (cov[k, 0, 0] + cov[k + 1, 0, 0])
    xt = 0.5 * (cov[k, 0, 1] + cov[k + 1, 0, 1])
    tt = 0.5 * (cov[k, 1, 1] + cov[k + 1, 1, 1])
    c0 = norm * 0.5 * (ft[k] + ft[k + 1]) * ds
    t0 = 0.5 * (tof[k] + tof[k + 1])
    return ds, px, py, pz, tx, ty, tz, xx, xt, tt, c0, t0

# Keep rejection branches in the caller: merging zero-filled return tuples
# prevents LLVM from optimizing this hot loop on Fir, despite equal values.
@njit(cache=True, inline="always")
def wall_endpoint_support(j, k, x, pos, tan, cone, ds, xx, xt, tt, sigma_cut):
    """Endpoint cone residuals and their conservative Gaussian-tail support."""
    dx1 = x[j, 0] - pos[k + 1, 0]
    dy1 = x[j, 1] - pos[k + 1, 1]
    dz1 = x[j, 2] - pos[k + 1, 2]
    r1 = math.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1)
    dx0 = x[j, 0] - pos[k, 0]
    dy0 = x[j, 1] - pos[k, 1]
    dz0 = x[j, 2] - pos[k, 2]
    r0 = math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0)
    f0 = (tan[k, 0] * dx0 + tan[k, 1] * dy0 + tan[k, 2] * dz0) / r0 - cone[k]
    f1 = (tan[k + 1, 0] * dx1 + tan[k + 1, 1] * dy1 + tan[k + 1, 2] * dz1) / r1 - cone[k + 1]
    # Same configurable Gaussian-tail enclosure as the literal point kernel; lower cutoffs omit bounded positive source
    # mass. core.source_mass_bound gives its conservative integral bound.
    rmin = max(min(r0, r1) - ds, 1e-12)
    vmax = (max(tt, 0.0) + 2 * abs(xt) / rmin + max(xx, 0.0) / (rmin * rmin)) * 1.0000000001 + 1e-14
    cut = sigma_cut * math.sqrt(vmax)
    return f0, f1, min(f0, f1) > cut or max(f0, f1) < -cut

@njit(cache=True, inline="always")
def wall_receiver_direction(j, x, n, px, py, pz):
    """Distance, unit ray and inward incidence at the interval midpoint."""
    dx = x[j, 0] - px
    dy = x[j, 1] - py
    dz = x[j, 2] - pz
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    rx = dx / r
    ry = dy / r
    rz = dz / r
    inc = rx * n[j, 0] + ry * n[j, 1] + rz * n[j, 2]
    return r, rx, ry, rz, inc

@njit(cache=True, inline="always")
def wall_cone_width(rx, ry, rz, tx, ty, tz, r, e1, e2, xx, xt, tt):
    """Project omitted-scattering covariance onto the cone residual."""
    cv = tx * rx + ty * ry + tz * rz
    gx = (tx - cv * rx) / r
    gy = (ty - cv * ry) / r
    gz = (tz - cv * rz) / r
    b1 = rx * e1[0] + ry * e1[1] + rz * e1[2]
    b2 = rx * e2[0] + ry * e2[1] + rz * e2[2]
    a1 = -(gx * e1[0] + gy * e1[1] + gz * e1[2])
    a2 = -(gx * e2[0] + gy * e2[1] + gz * e2[2])
    variance = (tt * (b1 * b1 + b2 * b2) + 2 * xt * (a1 * b1 + a2 * b2) + xx * (a1 * a1 + a2 * a2))
    return math.sqrt(max(variance, 1e-14))
