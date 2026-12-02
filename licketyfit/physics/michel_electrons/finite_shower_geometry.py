"""Finite-distance correction to the delayed electron's receiving geometry."""

from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from .measurement import M_E, SLOWNESS as SLOWNESS

@lru_cache(maxsize=192)
def shower_positions(energy):
    """Positive two-point rule for the projected light-emission distance."""
    k = np.linspace(float(energy), .27, 96)
    momentum = np.sqrt(k * (k + 2. * M_E))
    beta = momentum / (k + M_E)
    arc = cumulative_trapezoid(1. / (.204 + k / 360.8), -k, initial=0.)
    depth = cumulative_trapezoid((13.6 / (momentum * beta))**2 / 360.8, arc, initial=0.)
    projected = cumulative_trapezoid(np.exp(-depth), arc, initial=0.)
    rate = np.maximum(1. - 1. / (1.344 * beta)**2, 0.)
    norm = trapezoid(rate, arc)
    center = trapezoid(projected * rate, arc) / norm
    residual = projected - center
    scale = np.sqrt(trapezoid(residual**2 * rate, arc) / norm)
    skew = trapezoid((residual / scale)**3 * rate, arc) / norm
    root = .5 * (skew + np.copysign(np.hypot(skew, 2.), skew))
    lo, hi = sorted((root, -1. / root))
    return ((center + scale * lo, hi / (hi - lo)), (center + scale * hi, -lo / (hi - lo)))

def receiving(model, x, u, du, energy, lobe, rows, far_distance, far_ray, far_mu, far_d_mu):
    """Integrate the spectral receiving field at displaced shower positions.

    The transported energy-and-angle lobe is shared by the two positions.
    The added delay uses only curvature beyond the existing far-field wave.
    """
    normals = model.late.normal
    size = len(far_distance)
    direct, derivative = np.zeros(size), np.zeros((size, 6))
    optical_moment, optical_derivative = np.zeros(len(rows)), np.zeros((len(rows), 6))
    far_dr = np.column_stack((-far_ray[rows], np.zeros((len(rows), 3))))
    for displacement, fraction in shower_positions(float(energy)):
        shifted = model.late.position - x[:3] - displacement * u
        distance = np.maximum(np.linalg.norm(shifted, axis=1), 1.e-8)
        ray = shifted / distance[:, None]
        facing = -np.einsum('ij,ij->i', ray, normals)
        mu = ray @ u
        d_facing_pos = (normals + facing[:, None] * ray) / distance[:, None]
        d_mu_pos = (mu[:, None] * ray - u) / distance[:, None]
        dr = np.column_stack((-ray, np.zeros(size), -displacement * (ray @ du)))
        facing_derivative = np.column_stack((d_facing_pos, np.zeros(size), displacement * (d_facing_pos @ du)))
        mu_derivative = np.column_stack((d_mu_pos, np.zeros(size), ray @ du + displacement * (d_mu_pos @ du)))

        area, d_area = model.linear(facing, model.late.pupil_cos, model.late.area)
        area, d_area = (np.where(facing > 0., field, 0.) for field in (area, d_area))
        transmission, d_transmission = model.linear(distance, model.r, model.survival)
        aperture = 1. / (distance**2 + 50.**2)
        geometric = aperture * transmission
        geometric_derivative = aperture * d_transmission - 2. * distance * aperture**2 * transmission
        angular, angular_slope = model.linear(mu, model.wavefront.native_angle, lobe)
        rate = (fraction * area * geometric) * angular
        rate_derivative = fraction * ((angular * geometric * d_area)[:, None] * facing_derivative +
                                      (angular * area * geometric_derivative)[:, None] * dr +
                                      (area * geometric * angular_slope)[:, None] * mu_derivative)
        direct += rate
        derivative += rate_derivative

        # Rationalize |r-s*u|-(r-s*mu) for distant receivers.
        rr = far_distance[rows]
        longitudinal = rr - displacement * far_mu[rows]
        curve = distance[rows] - longitudinal
        forward = longitudinal > 0.
        curve[forward] = displacement**2 * (1. - far_mu[rows][forward]**
                                            2) / (distance[rows][forward] + longitudinal[forward])
        d_curve = dr[rows] - far_dr + displacement * far_d_mu[rows]
        pupil, d_pupil = model.linear(facing[rows], model.late.pupil_cos, model.late.pupil_shift)
        delay = model.late.slowness * curve + pupil
        delay_derivative = model.late.slowness * d_curve + d_pupil[:, None] * facing_derivative[rows]
        optical_moment += rate[rows] * delay
        optical_derivative += rate[rows, None] * delay_derivative + rate_derivative[rows] * delay[:, None]

    q = direct[rows]
    active = q > 0.
    optical = np.divide(optical_moment, q, out=np.zeros_like(q), where=active)
    d_optical = np.divide(
        optical_derivative - optical[:, None] * derivative[rows], q[:, None], out=np.zeros_like(optical_derivative),
        where=active[:, None]
    )
    if not active.all():
        rays = far_ray[rows][~active]
        normals = normals[rows][~active]
        facing = -np.einsum('ij,ij->i', rays, normals)
        optical[~active], slope = model.linear(facing, model.late.pupil_cos, model.late.pupil_shift)
        d_optical[~active, :3] = slope[:, None] * (normals + facing[:, None] * rays) / far_distance[rows][~active, None]
    return direct, derivative, optical, d_optical
