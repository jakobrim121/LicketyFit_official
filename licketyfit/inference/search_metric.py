"""Observed-light Fisher metric used to scale the optimizer's search steps.

This matrix is a preconditioner, not a measured covariance or a certified Hessian. Its charge term uses a Poisson weight
floor of 0.015 PE; its timing term uses 1.5 ns. Acceptance always uses the complete charge/time posterior. The physical
state is [x, y, z, direction1, direction2, range, t0, bends...].
"""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from .finite_difference import feasible_difference
from .posterior import PhysicalPosterior

def source_mean_time(mass, arrival_time):
    """PE-weighted time over finite direct/source arrivals (not reflections)."""
    valid = np.isfinite(arrival_time)
    weight = np.where(valid, mass, 0)
    total = weight.sum(axis=0)
    return np.sum(weight * np.where(valid, arrival_time, 0), axis=0) / np.maximum(total, 1e-20)

def fisher_matrix(mean_charge, charge_jacobian, timing_jacobian, steps, charge_mode, global_size=7):
    """Scale derivatives into optimizer coordinates and add the bend prior."""
    charge_jacobian *= steps
    timing_jacobian *= steps
    metric = charge_jacobian.T @ (charge_jacobian / np.maximum(mean_charge[:, None], 0.015))
    metric += timing_jacobian.T @ timing_jacobian / (1.5**2)
    metric[global_size:, global_size:] += np.diag(steps[global_size:]**2)
    if charge_mode == "shape":
        # Profiling the common light normalization removes its rate information.
        rate = charge_jacobian.sum(axis=0)
        metric -= np.outer(rate, rate) / max(mean_charge.sum(), 1e-20)
    return metric

def initial_metric(
    model_at, scalar, state, steps, current, *, timing_mean, prediction_mean, domain_error, charge_mode, diagnostics,
    full_gradient=False, iteration=0, global_size=7, global_coordinates=None
):
    """Build the first metric with feasible derivatives in physical coordinates.

    The initial seven-coordinate stencil also evaluates the scalar posterior. Keeping that call order preserves the
    supplied fitter's cache behavior. Failed physical neighbours use the bounded one-sided/halved stencil.
    """
    model = model_at(state[:global_size])
    if model is None:
        raise ValueError("Invalid metric center; retain the incumbent fit")
    evaluator = getattr(model_at, "__self__", None)
    if (
        NATIVE_INITIALIZER and full_gradient and evaluator is not None
        and getattr(evaluator.optics, "interior_metric_rayleigh", False)
    ):
        track = model.track
        water = evaluator.optics.layout.water
        clearance = 2. * evaluator.paths.radiation_length
        endpoint = track.start_mm + track.visible_length_mm * track.direction
        if (
            water.contains(track.start_mm, extra_margin_mm=clearance)
            and water.contains(endpoint, extra_margin_mm=clearance)
        ):
            # Tiny probes vary the direct and wall terms. The smooth Rayleigh
            # field is anchored only for the infinitesimal pose metric.
            exact_at, exact_scalar = model_at, scalar
            probe = evaluator.probe(model.molecular)
            probe_scalar = PhysicalPosterior(probe.model, global_size)

            def pose_probe(parameters):
                return parameters[5] == state[5] and not np.array_equal(parameters[:5], state[:5])

            def model_at(parameters):
                return probe.model(parameters) if pose_probe(parameters) else exact_at(parameters)

            def scalar(parameters):
                return probe_scalar(parameters) if pose_probe(parameters) else exact_scalar(parameters)

            diagnostics["local_rayleigh_metric_probes"] = diagnostics.get("local_rayleigh_metric_probes", 0) + 1
    response_function = (
        model.charge_time_response_and_gradient if full_gradient else model.charge_response_for_native_fisher
    )
    response = response_function(state[global_size:], t0=state[6], evaluate_centre_nll=False)
    mean_charge = response[0]
    charge_jacobian = np.zeros((len(mean_charge), len(state)))
    charge_jacobian[:, global_size:] = response[1]
    gradient = np.zeros(len(state))
    if full_gradient:
        gradient[global_size:] = response[3] + state[global_size:]
    mean_time = prediction_mean(response[4 if full_gradient else 2], model.active)
    timing_jacobian = np.zeros((len(model.active), len(state)))

    def prediction(proposal):
        candidate = model_at(proposal[:global_size])
        return ((candidate, candidate.prediction(proposal[global_size:])) if candidate is not None else (None, None))

    for coordinate in ((range(global_size)) if NATIVE_INITIALIZER else
                       (range(global_size) if global_coordinates is None else global_coordinates)):
        step = steps[coordinate] * 0.002
        if full_gradient and coordinate < 6:
            step *= 0.002
        plus, minus = state.copy(), state.copy()
        plus[coordinate] += step
        minus[coordinate] -= step
        plus_value = scalar(plus)
        if (full_gradient and coordinate < 6 and np.isfinite(plus_value) and plus_value < 1e29):
            gradient[coordinate] = (plus_value - current) / step
            plus_model, plus_prediction = prediction(plus)
            charge_jacobian[:, coordinate] = (plus_prediction[0] - mean_charge) / step
            timing_jacobian[:, coordinate] = (
                prediction_mean(plus_prediction, plus_model.active) + plus[6] - mean_time - state[6]
            ) / step
            continue
        minus_value = scalar(minus)
        if (np.isfinite(plus_value) and plus_value < 1e29 and np.isfinite(minus_value) and minus_value < 1e29):
            gradient[coordinate] = (plus_value - minus_value) / (2 * step)
            plus_model, plus_prediction = prediction(plus)
            minus_model, minus_prediction = prediction(minus)
            charge_jacobian[:, coordinate] = (plus_prediction[0] - minus_prediction[0]) / (2 * step)
            timing_jacobian[:, coordinate] = (
                prediction_mean(plus_prediction, plus_model.active) + plus[6] -
                prediction_mean(minus_prediction, minus_model.active) - minus[6]
            ) / (2 * step)
        else:
            centre = np.r_[current, mean_charge, mean_time + state[6]]
            known_values = {step: plus_value, -step: minus_value}

            def evaluate(delta):
                proposal = state.copy()
                proposal[coordinate] += delta
                value = (known_values[delta] if delta in known_values else scalar(proposal))
                if not np.isfinite(value) or value >= 1e29:
                    return None
                candidate, predicted = prediction(proposal)
                if predicted is None:
                    return None
                return np.r_[value, predicted[0], prediction_mean(predicted, candidate.active) + proposal[6]]

            derivative, stencil = feasible_difference(evaluate, centre, step)
            gradient[coordinate] = derivative[0]
            charge_jacobian[:, coordinate] = derivative[1:1 + len(mean_charge)]
            timing_jacobian[:, coordinate] = derivative[1 + len(mean_charge):]
            diagnostics["global_stencils"].append(dict(iteration=iteration, parameter=coordinate, **stencil))

    for mode in range(len(state) - global_size):
        step = 0.002

        def evaluate_timing(delta):
            bends = state[global_size:].copy()
            bends[mode] += delta
            try:
                return timing_mean(model, bends)
            except domain_error:
                return None

        # This update order is retained deliberately: subtracting 2h from the
        # +h point need not round identically to subtracting h from the centre.
        bends = state[global_size:].copy()
        bends[mode] += step
        try:
            plus = timing_mean(model, bends)
        except domain_error:
            plus = None
        bends[mode] -= 2 * step
        try:
            minus = timing_mean(model, bends)
        except domain_error:
            minus = None
        timing_jacobian[:, global_size + mode], stencil = feasible_difference(
            evaluate_timing, mean_time, step, plus=plus, minus=minus, initial_evaluated=True
        )
        if stencil["stencil"] != "central" or stencil["halvings"]:
            diagnostics["latent_timing_stencils"].append(dict(iteration=iteration, mode=mode, **stencil))
    gradient *= steps
    metric = fisher_matrix(mean_charge, charge_jacobian, timing_jacobian, steps, charge_mode, global_size)
    return (metric, gradient) if full_gradient else metric

def refresh_metric(model_at, scalar, state, steps, current, *, timing_mean, prediction_mean, domain_error, charge_mode):
    """Spend exactly twelve scalar trials refreshing the six pose/range axes.

    A one-sided derivative is sufficient for this search metric. If neither neighbour is physical on an axis, retain the
    previous metric. The trials remain eligible for acceptance through their full posterior values.
    """
    model = model_at(state[:7])
    assert model is not None
    response = model.charge_response_for_native_fisher(state[7:], t0=state[6], evaluate_centre_nll=False)
    mean_charge = response[0]
    charge_jacobian = np.zeros((len(mean_charge), len(state)))
    charge_jacobian[:, 7:] = response[1]
    mean_time = prediction_mean(response[2], model.active)
    timing_jacobian = np.zeros((len(mean_time), len(state)))
    timing_jacobian[:, 6] = 1.0
    trials, stencils, failed = [], [], []
    for coordinate in range(6):
        step, fields = 0.002 * steps[coordinate], []
        for sign in (1, -1):
            proposal = state.copy()
            proposal[coordinate] += sign * step
            value = float(scalar(proposal))
            trials.append(dict(state=proposal, nll=value))
            if np.isfinite(value) and value < 1e29:
                candidate = model_at(proposal[:7])
                predicted = candidate.prediction(proposal[7:])
                assert np.array_equal(candidate.active, model.active)
                fields.append(np.r_[predicted[0], prediction_mean(predicted, candidate.active)])
            else:
                fields.append(None)
        centre = np.r_[mean_charge, mean_time]
        if fields[0] is not None and fields[1] is not None:
            derivative, kind = (fields[0] - fields[1]) / (2 * step), "central"
        elif fields[0] is not None:
            derivative, kind = (fields[0] - centre) / step, "one_sided_forward_metric_only"
        elif fields[1] is not None:
            derivative, kind = (centre - fields[1]) / step, "one_sided_backward_metric_only"
        else:
            failed.append(coordinate)
            stencils.append(dict(axis=coordinate, stencil="no_valid_neighbour"))
            continue
        charge_jacobian[:, coordinate] = derivative[:len(mean_charge)]
        timing_jacobian[:, coordinate] = derivative[len(mean_charge):]
        stencils.append(dict(axis=coordinate, stencil=kind))
    assert len(trials) == 12
    if failed:
        return (
            None, trials,
            dict(
                status="retain_previous_metric_invalid_axes", axes=failed, global_stencils=stencils,
                global_scalar_calls=12
            )
        )
    latent_stencils = []
    for mode in range(len(state) - 7):

        def evaluate(delta):
            bends = state[7:].copy()
            bends[mode] += delta
            try:
                return timing_mean(model, bends)
            except domain_error:
                return None

        timing_jacobian[:, 7 + mode], stencil = feasible_difference(evaluate, mean_time, 0.002)
        latent_stencils.append(stencil)
    metric = fisher_matrix(mean_charge, charge_jacobian, timing_jacobian, steps, charge_mode)
    assert np.all(np.isfinite(metric))
    assert np.max(abs(metric - metric.T)) <= 64 * np.finfo(float).eps * max(np.max(abs(metric)), 1.0)
    return (
        metric, trials,
        dict(
            status="refreshed_positive_search_metric", global_stencils=stencils, latent_timing_stencils=latent_stencils,
            global_scalar_calls=12, geometry_gradient_used=False
        )
    )
