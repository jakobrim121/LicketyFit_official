"""Incidence geometry and derivatives for the IWCD photocathode maps."""

import numpy as np

def linear_slope(x, grid, values):
    j = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    return np.where((x > grid[0]) & (x < grid[-1]), (values[j + 1] - values[j]) / (grid[j + 1] - grid[j]), 0.0)

def cap_coefficients(cosine, negative):
    """Cap offsets and their cosine slopes, on each interpolation interval."""
    from ..photocathode import partial_cap_table

    axial, ratio = np.zeros_like(cosine), np.zeros_like(cosine)
    da, dr = np.zeros_like(cosine), np.zeros_like(cosine)
    full = cosine >= 0.8
    c = cosine[full]
    axial[full] = 245.0 / 6
    ratio[full] = 65 / (6 * c)
    dr[full] = -65 / (6 * c * c)
    partial = (cosine >= 0) & ~full
    c = cosine[partial]
    if np.any(partial):
        grid, table = partial_cap_table()
        axial[partial] = np.interp(c, grid, table[:, 0])
        da[partial] = linear_slope(c, grid, table[:, 0])
        radial = np.interp(c, grid, table[:, 1])
        slope = linear_slope(c, grid, table[:, 1])
        root = np.sqrt(1 - c * c)
        ratio[partial] = radial / root
        dr[partial] = slope / root + radial * c / root**3
    if negative is not None:
        interior = (cosine < 0) & (cosine > -0.8)
        c = cosine[interior]
        if np.any(interior):
            j = np.minimum(((c + 0.8) * 1280).astype(np.int64), 1023)
            dx = (c - negative.grid[j])[:, None]
            v = negative.coefficients
            value = ((v[0, j] * dx + v[1, j]) * dx + v[2, j]) * dx + v[3, j]
            slope = (3 * v[0, j] * dx + 2 * v[1, j]) * dx + v[2, j]
            root = np.sqrt(1 - c * c)
            axial[interior] = value[:, 0]
            da[interior] = slope[:, 0]
            ratio[interior] = value[:, 1] / root
            dr[interior] = slope[:, 1] / root + value[:, 1] * c / root**3
        outer = cosine <= -0.8
        axial[outer] = 30.0
        ratio[outer] = 40 / 0.6
    return axial, ratio, da, dr

def incidence_geometry(optics, fixed, direction_derivative):
    """Compute the incident ray, cosine and five pose derivatives for every PMT."""
    C = optics.layout.position_mm
    normal = optics.layout.inward_normal
    u = fixed["direction"]
    s = fixed["s"]
    beta = fixed["beta"]
    n = len(C)
    du = np.zeros((3, 5))
    du[:, 3:] = direction_derivative
    ds = np.zeros((3, 5))
    ds[:, :3] = np.eye(3)
    # Resolve each receiver into distances parallel/perpendicular to the track.
    delta = C - fixed["start"]
    ddelta = -np.broadcast_to(ds, (n, 3, 5))
    par = delta @ u
    dp = np.einsum("nik,i->nk", ddelta, u) + delta @ du
    perp = delta - par[:, None] * u
    dperp = ddelta - dp[:, None, :] * u[None, :, None] - par[:, None, None] * du[None]
    radius = np.linalg.norm(perp, axis=1)
    dr = np.divide(
        np.einsum("ni,nik->nk", perp, dperp), radius[:, None], out=np.zeros((n, 5)), where=radius[:, None] > 0
    )
    first = np.sqrt(max(beta[0]**2 * 1.344**2 - 1, 1e-12))
    raw = par - radius / first
    c = np.clip(raw, 0, s[-1])
    dc = (dp - dr / first) * ((raw > 0) & (raw < s[-1]))[:, None]
    # Differentiate the same four emission-point updates as the forward model.
    for _ in range(4):
        b = np.interp(c, s, beta)
        db = linear_slope(c, s, beta)[:, None] * dc
        rad = b * b * 1.344**2 - 1
        den = np.sqrt(np.maximum(rad, 1e-12))
        dd = b[:, None] * 1.344**2 / den[:, None] * db * (rad > 1e-12)[:, None]
        raw = par - radius / den
        derivative = dp - dr / den[:, None] + radius[:, None] * dd / den[:, None]**2
        c = np.clip(raw, 0, s[-1])
        dc = derivative * ((raw > 0) & (raw < s[-1]))[:, None]
    # Convert the emission point to a unit incidence direction at each PMT.
    source = fixed["start"] + c[:, None] * u
    dsource = ds[None] + dc[:, None, :] * u[None, :, None] + c[:, None, None] * du[None]
    toward = source - C
    length = np.linalg.norm(toward, axis=1)
    v = toward / np.maximum(length, 1e-12)[:, None]
    dv = (dsource - v[:, :, None] * np.einsum("ni,nik->nk", v, dsource)[:, None, :]) / np.maximum(length,
                                                                                                  1e-12)[:, None, None]
    raw_cos = np.sum(v * normal, axis=1)
    cos = np.clip(raw_cos, -1, 1)
    dcos = (np.einsum("ni,nik->nk", normal, dv) * ((raw_cos > -1) & (raw_cos < 1))[:, None])
    return C, normal, v, dv, cos, dcos

def receiver_jacobian(optics, fixed, direction_derivative):
    """Differentiate the original cap map on its current interpolation intervals."""
    C, normal, v, dv, cos, dcos = incidence_geometry(optics, fixed, direction_derivative)
    transverse = v - cos[:, None] * normal
    dt = dv - dcos[:, None, :] * normal[:, :, None]
    # Apply the cap's axial/transverse offsets and the ordinary chain rule.
    axial, ratio, da, dr = cap_coefficients(cos, optics.negative_cap)
    value = C + axial[:, None] * normal + ratio[:, None] * transverse
    assert np.max(abs(value - optics.primary(fixed).position)) < 1e-9
    jac = (
        da[:, None, None] * dcos[:, None, :] * normal[:, :, None] +
        dr[:, None, None] * dcos[:, None, :] * transverse[:, :, None] + ratio[:, None, None] * dt
    )
    assert np.isfinite(jac).all()
    return jac
