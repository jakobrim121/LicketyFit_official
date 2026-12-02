"""Locate the prompt light from directional information within IWCD PMT modules."""

import numpy as np
from scipy.optimize import minimize

from licketyfit.detectors.transit_time import sigma_ns
from licketyfit.physics.energy_loss.material import LIGHT_SPEED_MM_PER_NS
from licketyfit.seeding.projection import project_ml_vertex

def module_charge(positions, normals, module, charge, acceptance):
    """Profile out the independent light intensity incident on each module."""
    count = np.bincount(module, weights=charge)
    exponent, half = acceptance.exponent, acceptance.half_power
    amplitude = acceptance.high - acceptance.low

    def evaluate(point):
        displacement = point - positions
        distance = np.maximum(np.linalg.norm(displacement, axis=1), 1.e-6)
        ray = displacement / distance[:, None]
        cosine = np.einsum('ij,ij->i', normals, ray)
        bounded = np.clip(cosine, 0., 1.)
        power = bounded**exponent
        area = acceptance.low + amplitude * power / (power + half)
        slope = amplitude * exponent * half * bounded**(exponent - 1.) / (power + half)**2
        slope[(cosine <= 0.) | (cosine > 1.)] = 0.
        rate = area / distance**2
        total = np.bincount(module, weights=rate)
        probability = rate / total[module]
        gradient = ((slope / area)[:, None] * (normals - cosine[:, None] * ray) - 2. * ray) / distance[:, None]
        return float(-charge @ np.log(probability)), (count[module] * probability - charge) @ gradient

    return evaluate

def local_timing(positions, module, times, sigma, slowness):
    """Profile an independent, unknown emission time for each module."""
    weight = 1. / sigma**2
    total = np.bincount(module, weights=weight)

    def center(values):
        mean = np.bincount(module, weights=weight * values, minlength=len(total))
        return values - mean[module] / total[module]

    observed = center(times)

    def evaluate(point):
        displacement = point - positions
        distance = np.maximum(np.linalg.norm(displacement, axis=1), 1.e-6)
        residual = (center(slowness * distance) - observed) / sigma
        # A delayed photon can be an outlier even when it enters the prompt gate.
        magnitude = np.hypot(1., residual)
        influence = center(residual * sigma / magnitude) * weight
        gradient = (influence / distance) @ displacement * slowness
        return float(np.sum(residual**2 / (magnitude + 1.))), gradient

    return evaluate

def ring_axis(position, weight, source, direction):
    rays = position - source
    rays /= np.maximum(np.linalg.norm(rays, axis=1), 1.e-6)[:, None]
    mean = weight @ rays / weight.sum()
    centered = rays - mean
    _, basis = np.linalg.eigh((centered.T * weight) @ centered)
    axis = basis[:, 0]
    return axis if axis @ direction >= 0. else -axis

def module_reference(search, approximate):
    """Return a point and two directions for finite-wavefront navigation."""
    layout = search.layout
    response = search.profile.response
    _, index = np.unique(layout.module_slot, return_inverse=True)
    count = np.bincount(index, weights=search.charge)
    accepted = count[index] >= 4.
    in_time = accepted & (search.charge > 0.) & np.isfinite(search.times)
    if np.count_nonzero(count >= 4.) < 4 or np.count_nonzero(in_time) < 12:
        return None
    sigma = sigma_ns(search.charge[in_time], response.digitizer_output_factor, response.timing_model)
    positions = layout.position_mm
    slowness = search.profile.reflection_optics.group_index / LIGHT_SPEED_MM_PER_NS
    charge_score = module_charge(
        positions[accepted], layout.inward_normal[accepted], index[accepted], search.charge[accepted],
        search.profile.acceptance
    )
    timing_score = local_timing(positions[in_time], index[in_time], search.times[in_time], sigma, slowness)

    def objective(position_m):
        point = 1000. * position_m
        charge, charge_gradient = charge_score(point)
        timing, timing_gradient = timing_score(point)
        return charge + timing, 1000. * (charge_gradient + timing_gradient)

    bounds = np.column_stack((search.detector.axis_lo, search.detector.axis_hi)) / 1000.
    fit = minimize(objective, approximate / 1000., jac=True, method='L-BFGS-B', bounds=bounds, options={'maxiter': 27})
    if not np.all(np.isfinite(fit.x)):
        return None
    source, _ = project_ml_vertex(1000. * fit.x, search.detector)
    rays = positions[in_time] - source
    rays /= np.maximum(np.linalg.norm(rays, axis=1), 1.e-6)[:, None]
    weight = np.sqrt(search.charge[in_time])
    mean = weight @ rays
    if np.linalg.norm(mean) <= 1.e-6:
        return None
    mean /= np.linalg.norm(mean)
    return source, mean, ring_axis(positions[in_time], weight, source, mean)
