"""An analytic IWCD seed from the finite Cherenkov wavefront and charge."""

import numpy as np
from scipy.optimize import least_squares

from licketyfit.detectors.transit_time import sigma_ns
from licketyfit.physics.energy_loss.material import LIGHT_SPEED_MM_PER_NS
from licketyfit.seeding.analytic import estimate_energy
from licketyfit.seeding.causal_time import weighted_median
from licketyfit.seeding.physical_refinement import refine_charge_seed
from licketyfit.seeding.point_source import fit_point_multilateration
from licketyfit.seeding.projection import project_ml_vertex
from licketyfit.trajectory.direction import TangentDirectionChart

def closest_emission(position, start, direction, length, slope):
    ray = position - start
    along = ray @ direction
    radial = np.linalg.norm(ray - along[:, None] * direction, axis=1)
    raw = along - radial / slope
    coordinate = np.clip(raw, 0., length)
    ray -= coordinate[:, None] * direction
    distance = np.linalg.norm(ray, axis=1)
    return raw, coordinate, distance, ray / np.maximum(distance[:, None], 1.e-15)

def wavefront_support(
    position, times, timing_weight, angular_weight, pivot, chart, beta, phase, group, length, centroid, translation,
    stop
):
    speed = LIGHT_SPEED_MM_PER_NS
    group_slowness = group / speed
    previous, result = None, None

    def evaluate(state):
        nonlocal previous, result
        if previous is not None and np.array_equal(state, previous):
            return result
        direction = chart.direction(*state[3:5])
        jacobian = chart.direction_jacobian(*state[3:5])
        start = pivot + translation * state[:3] - centroid * direction

        # Group velocity controls first arrival. Phase velocity controls the Cherenkov opening.
        timing_slope = np.sqrt((group * beta)**2 - 1.)
        _, emit, distance, ray = closest_emission(position, start, direction, length, timing_slope)
        timing = emit / (beta * speed) + group_slowness * distance + state[5] - times
        dtime = np.column_stack((
            -group_slowness * translation * ray, -group_slowness * (emit - centroid)[:, None] * (ray @ jacobian),
            np.ones(len(times))
        ))
        phase_slope = np.sqrt((phase * beta)**2 - 1.)
        raw, emit, distance, ray = closest_emission(position, start, direction, length, phase_slope)
        outside = (raw < 0.) | (raw > length)
        cosine = 1. / (phase * beta)
        angle = ray @ direction
        normal = (direction - angle[:, None] * ray) / np.maximum(distance[:, None], 1.e-15)
        dangle = np.column_stack(
            (-translation * normal, (ray - (emit - centroid)[:, None] * normal) @ jacobian, np.zeros(len(times)))
        )
        dangle[~outside] = 0.
        residual = np.r_[timing_weight * timing, angular_weight * np.where(outside, angle - cosine, 0.)]
        gradient = np.row_stack((timing_weight[:, None] * dtime, angular_weight[:, None] * dangle))
        vertex, inverse_root, tail = stop
        displacement = length + tail - centroid
        endpoint = start + (length + tail) * direction
        derivative = np.column_stack((translation * np.eye(3), displacement * jacobian, np.zeros(3)))
        residual = np.r_[residual, inverse_root @ (endpoint - vertex)]
        gradient = np.row_stack((gradient, inverse_root @ derivative))
        previous, result = state.copy(), (residual, gradient)
        return result

    return evaluate

def light_centroid(material, length, phase):
    point = np.linspace(0., length, 65)
    kinetic = material.range_mm_to_energy(length - point)
    beta2 = 1. - (material.mass_mev / (material.mass_mev + kinetic))**2
    light = np.maximum(0., 1. - 1. / (phase**2 * beta2))
    light[[0, -1]] *= .5
    return float(point @ light / max(float(light.sum()), 1.e-20))

def proposals(search, stop):
    """Propose straight prompt tracks at a small set of seed ranges."""
    from .module_wavefront_seed import module_reference

    q, times = search.charge, search.times
    layout, material = search.layout, search.material
    phase = float(material.metadata['phase_index'])
    group = search.profile.reflection_optics.group_index
    point = fit_point_multilateration(search.detector, layout.position_mm, q, times, group_refractive_index=group)
    module_pose = module_reference(search, point.safe_reference_mm)
    if module_pose is None:
        return []
    reference, mean, axis = module_pose
    live = (q > 0.) & np.isfinite(times)
    if np.count_nonzero(live) < 8:
        return []
    receivers, time, charge = layout.position_mm[live], times[live], q[live]
    response = search.profile.response
    sigma = sigma_ns(charge, response.digitizer_output_factor, response.timing_model)
    weight = np.sqrt(np.clip(charge, .25, 4.))
    # A very bright module should not dominate the wavefront's spatial information.
    _, slot = np.unique(layout.module_slot[live], return_inverse=True)
    total = np.bincount(slot, weights=charge)
    reliable = total[total >= 4.]
    if len(reliable):
        typical = np.median(reliable)
        weight *= np.sqrt(typical / np.maximum(typical, total[slot]))
    energy = estimate_energy(search, q, times, mean)
    initial_range = material.energy_to_range_mm(energy)
    bounds = search.range_limits()
    warm = mean
    weak = axis * (1. if axis @ warm >= 0. else -1.)
    starts = [(warm, 1.), (weak, 1.), (warm, .75), (warm, 1.25), (-weak, 1.)]
    vertex, covariance, tail = stop
    chord = vertex - reference
    if np.linalg.norm(chord) > np.sqrt(np.trace(covariance)):
        starts.append((chord / np.linalg.norm(chord), 1.))
    scale = 6. * search.profile.aperture_mm
    mcs = search.profile.processes.mcs
    candidates = []
    for direction, stretch in starts:
        length = float(np.clip(initial_range * stretch, *bounds))
        center = light_centroid(material, length, phase)
        kinetic = material.range_mm_to_energy(length - center)
        p = np.sqrt(kinetic * (kinetic + 2. * material.mass_mev))
        beta = p / (kinetic + material.mass_mev)
        if min(phase, group) * beta <= 1.:
            continue
        diagram = TangentDirectionChart.from_direction(direction)
        pivot = vertex - (length + tail - center) * direction
        lateral = min(13.6 / (p * beta), 1.) * length * np.sqrt(length / (3. * 360.8)) if mcs else 0.
        navigation_covariance = covariance + lateral**2 * (np.eye(3) - np.outer(direction, direction))
        start, _ = project_ml_vertex(pivot - center * direction, search.detector)
        pivot = start + center * direction
        _, emit, flight, _ = closest_emission(receivers, start, direction, length, np.sqrt((group * beta)**2 - 1.))
        clock = weighted_median(time - (emit / beta + group * flight) / LIGHT_SPEED_MM_PER_NS, weight / sigma)
        initial = np.r_[np.zeros(5), np.clip(clock, *search.time_limits)]
        scattering = 13.6 / (p * beta) * np.sqrt(min(length, 360.8) / (2. * 360.8)) if mcs else 0.
        angular_sigma = np.hypot(scattering, search.profile.aperture_mm / np.maximum(flight, 1.))
        inverse_root = np.linalg.solve(np.linalg.cholesky(navigation_covariance), np.eye(3))
        limits = (np.r_[[-2.] * 3, [-.7] * 2, search.time_limits[0]], np.r_[[2.] * 3, [.7] * 2, search.time_limits[1]])
        timed = wavefront_support(
            receivers, time, weight / sigma, weight / np.maximum(angular_sigma, .005), pivot, diagram, beta, phase,
            group, length, center, scale, (vertex, inverse_root, tail)
        )
        result = least_squares(
            lambda z: timed(z)[0], initial, jac=lambda z: timed(z)[1], loss='soft_l1', bounds=limits, max_nfev=20
        )
        d = diagram.direction(*result.x[3:5])
        best, _ = project_ml_vertex(pivot + scale * result.x[:3] - center * d, search.detector)
        direction_chart = TangentDirectionChart.from_direction(d)
        values = dict(
            zip(('x0', 'y0', 'z0'), map(float, best), strict=True), dir_u=0., dir_v=0., length=length,
            t0=float(result.x[5])
        )
        exact = float(search.objective(direction_chart, charge_only=False)(values))
        stop_residual = inverse_root @ (best + (length + tail) * d - vertex)
        exact += .5 * (stop_residual @ stop_residual)
        if np.isfinite(exact) and exact < 1.e29:
            candidates.append((exact, values, direction_chart))
    return candidates

def refine_state(search, candidate):
    score, values, chart = candidate
    _, chosen = refine_charge_seed(search, search.charge, search.times, values, chart, sweeps=3, freeze_molecular=True)
    if not np.isfinite(chosen.fval) or chosen.fval > score:
        return candidate
    values, chart = chosen.reanchored()
    return chosen.fval, values, chart
