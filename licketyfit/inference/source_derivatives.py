"""Analytic derivatives of the six fitted electron-source shape coordinates."""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from scipy.special import i0e, i1e
from ..numerics.bessel import ratio as bessel_ratio
from .optical_adjoint import direct_rows, feature_jacobian, contract

def factors(light, distance, cosine, x, y):
    range_mm = light.model.track.energy_range_mm
    coefficients = light.fields.statistics.azimuth_coefficients(range_mm, light.loss)
    polynomial = np.polynomial.legendre.legval(cosine, np.polynomial.legendre.legder(np.r_[0.0, coefficients]))
    radius = np.linalg.norm(light.azimuth)
    angular = np.sqrt(np.maximum(1.0 - cosine * cosine, 0.0)) * polynomial
    argument = radius * angular
    correction = np.zeros_like(cosine)
    if radius:
        ratio = (bessel_ratio(argument) if light.fields.statistics.fast_iwcd else i1e(argument) / i0e(argument))
        correction = ratio * angular / radius
    first = x * polynomial - light.azimuth[0] * correction
    second = y * polynomial - light.azimuth[1] * correction
    parameters = light.fields.statistics.parameters(range_mm, light.loss)
    fields = np.asarray(parameters["field_coefficients"])
    tail = parameters["tail_field_values"]
    values = []
    for k in range(4):
        value = (np.polynomial.legendre.legval(cosine, fields[k, 0]) + distance[:, None] / range_mm * fields[k, 1, 0])
        values.append(np.where(distance[:, None] <= range_mm, value, tail[k]))
    # Fit order is azimuth x/y, polar angle, birth position, spread, tail. The moment closure stores birth position,
    # spread, polar angle, tail.
    return np.stack((first, second, values[2], values[0], values[1], values[3]), axis=-1)

def derivatives(basis, gradient, optical, amplitude=None):
    light = basis.light
    active = basis.model.active
    direct_factors = factors(light, light.cells.centre_mm, *light.direct_geometry)
    direct = light.direct_light[:, :, None] * direct_factors
    frozen = not NATIVE_INITIALIZER and getattr(light, "frozen_background", False)
    if frozen:
        wall_charge = np.zeros((len(light.raw_charge), 6))
    else:
        grouped = getattr(light.wall, "electron_grouped", light.wall.grouped)
        cosine, x, y, _, _ = light.fields.ray_coordinates(
            light.sources.position, light.sources.tangent, grouped.position_mm, light.anchor
        )
        wall_factors = factors(light, light.cells.centre_mm, cosine, x, y)
        wall_light = light.electron_wall_illumination[:, :, None] * wall_factors
        wall_charge = grouped.transfer.T @ wall_light.sum(0)
    electron = direct.sum(0) + wall_charge
    source_rows = None
    if light.fields.statistics.fast_iwcd:
        source_rows = np.arange(light.start, light.direct_stop)
        mass = direct[:, active]
    else:
        rows = direct_rows(light)
        mass = np.zeros((*light.mu[rows].shape, 6))
        mass[light.start:light.direct_stop] = direct[:, active]
    tangents = dict(
        mu=mass, times=np.zeros_like(mass), raw_charge=electron, delta=electron,
        reflected=np.stack((np.zeros_like(wall_charge[active]), wall_charge[active])),
        totals=np.stack((np.zeros_like(wall_charge[active]), direct[:, active].sum(0)))
    )
    if not frozen:
        tangents.update(electron_light=wall_light, electron_time=np.zeros_like(wall_light))
    value = contract(tangents, gradient, optical, source_rows=source_rows)
    jacobian = (
        feature_jacobian(basis, amplitude, tangents, source_rows=source_rows) if amplitude is not None else None
    )
    return value, jacobian
