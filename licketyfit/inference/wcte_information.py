"""Local light-response information for the configurable WCTE likelihood."""

import numpy as np

from ..detectors.transit_time import sigma_ns
from ..readout.compound_charge_information import charge_information
from ..trajectory.curved_path import PhysicalDomainError
from .finite_difference import feasible_difference
from .posterior import parameter_scales
from .search_metric import source_mean_time
from .uncertainty import Information, estimate

def report(evaluator, state, estimates, axes, size, likelihood, center, predict):
    """Approximate the covariance at the accepted fit, honoring likelihood switches."""
    return estimate(
        state, estimates, evaluator.chart, evaluator.optics.material,
        lambda: information(evaluator, state, axes, size, likelihood, center, predict),
        method="local_light_response_information", evaluation="accepted_wcte_fit", mean_loss=True
    )

def information(evaluator, state, axes, size, likelihood, center, predict, *, numerical_bends=False):
    event = evaluator.event
    use_charge = likelihood != "timing_only"
    use_timing = likelihood != "charge_only"
    scales = parameter_scales(len(state) - size, size)
    model = None if numerical_bends else evaluator.model(state[:7], endpoint_mm=state[7] if size == 8 else None)
    active = center.arrivals.active if numerical_bends else model.active
    timed = np.isfinite(event.times[active]) & (event.charge[active] > 0.)
    timed &= center.arrivals.base_mass.sum(axis=0) > 0.
    charge_count = len(center.expected_pe) if use_charge else 0

    def features(optical, clock):
        parts = []
        if use_charge:
            parts.append(optical.expected_pe)
        if use_timing:
            arrivals = optical.arrivals
            parts.append(source_mean_time(arrivals.base_mass, arrivals.base_time)[timed] + clock)
        return np.concatenate(parts)

    means = features(center, state[6])
    jacobian = np.zeros((len(means), len(axes)))
    precision = np.zeros(len(means))
    if use_charge:
        precision[:charge_count] = charge_information(center.expected_pe, event.settings)
        if not numerical_bends:
            _, bend_charge, _ = model.charge_response_for_native_fisher(state[size:], t0=state[6])
    if use_timing:
        arrivals = center.arrivals
        finite = np.isfinite(arrivals.base_time[:, timed])
        mass = np.where(finite, arrivals.base_mass[:, timed], 0.)
        mean_time = means[charge_count:] - state[6]
        differences = np.where(finite, arrivals.base_time[:, timed] - mean_time, 0.)
        source_variance = (mass * differences**2).sum(axis=0) / mass.sum(axis=0)
        tts = sigma_ns(event.charge[active[timed]], event.settings.digitizer_output_factor, event.settings.timing_model)
        precision[charge_count:] = 1. / (tts**2 + source_variance)
        if not numerical_bends:
            bend_time = model.timing_mean(state[size:])[timed]

    for column, axis in enumerate(axes):
        if axis == 6:
            jacobian[charge_count:, column] = 1.
            continue
        step = .002 * scales[axis]
        if axis < size or numerical_bends:

            def probe(delta):
                trial = state.copy()
                trial[axis] += delta
                try:
                    optical = predict(trial)
                    return None if optical is None else features(optical, trial[6])
                except (PhysicalDomainError, ValueError, FloatingPointError, RuntimeError):
                    return None

            jacobian[:, column] = feasible_difference(probe, means, step)[0]
            continue
        if use_charge:
            jacobian[:charge_count, column] = bend_charge[:, axis - size]
        if use_timing:

            def probe_bend(delta):
                bends = state[size:].copy()
                bends[axis - size] += delta
                try:
                    return model.timing_mean(bends)[timed]
                except (PhysicalDomainError, ValueError, FloatingPointError):
                    return None

            jacobian[charge_count:, column] = feasible_difference(probe_bend, bend_time, step)[0]

    jacobian *= scales[axes]
    matrix = jacobian.T @ (precision[:, None] * jacobian)
    if use_charge and evaluator.optics.profile.charge_normalization == "event_mean":
        # Marginalize a common brightness using the same charge weights.
        brightness = center.expected_pe
        weighted = precision[:charge_count] * brightness
        norm = brightness @ weighted
        if norm > 0.:
            cross = jacobian[:charge_count].T @ weighted
            matrix -= np.outer(cross, cross) / norm
    matrix[np.diag_indices_from(matrix)] += axes >= size
    return Information(matrix, state, axes, scales)
