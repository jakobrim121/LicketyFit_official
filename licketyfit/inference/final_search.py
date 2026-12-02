"""Four bounded posterior updates with a refreshed navigation metric.

BFGS learns local curvature from accepted steps. The metric is refreshed before update three, then rebuilt with the two
most recent measured secants. This is a fixed computation budget, not a convergence certificate.
"""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from .final_objective import SCALES
from .schur_search import inverse_root

def bfgs(inverse, step, change, *, reset=True):
    curvature = float(step @ change)
    if curvature <= 1e-8 * max(float(np.linalg.norm(step) * np.linalg.norm(change)), 1.0):
        return np.eye(len(inverse)) if reset else inverse
    update = np.eye(len(inverse)) - np.outer(step, change) / curvature
    inverse = update @ inverse @ update.T + np.outer(step, step) / curvature
    return 0.5 * (inverse + inverse.T)

def metric(objective, state, jacobian, center, timing_precision):
    _, basis, amplitude, _ = objective.calculate(state)
    count = len(basis.raw_charge)
    weight = np.r_[1 / np.maximum(center[:count], 0.015), timing_precision]
    hessian = jacobian.T @ (weight[:, None] * jacobian)
    _, (shape, scale, atom), _ = objective.amplitude_prior(state)
    mean = (1 - atom) * shape * scale
    variance = (1 - atom) * shape * (shape + 1) * scale**2 - mean**2
    step = min(0.001 * max(amplitude, 0.1), 0.25 * amplitude)
    plus, _ = objective.features(basis, amplitude + step)
    minus, _ = objective.features(basis, amplitude - step)
    amplitude_response = (plus - minus) * np.sqrt(max(variance, 0.0)) / (2 * step)
    cross = jacobian.T @ (weight * amplitude_response)
    information = 1.0 + float(amplitude_response @ (weight * amplitude_response))
    # Schur complement: marginalizing amplitude removes its explainable information from the navigation matrix, while
    # preserving positivity.
    hessian -= np.outer(cross, cross) / information
    hessian[7:, 7:] += np.eye(31)
    root, _ = inverse_root(hessian)
    return SCALES[:, None] * root

def search(objective, initial, *, updates=4, final_order=128):
    """Take at most four accepted-budget updates of a 38-coordinate state.

    The navigation metric sets useful coordinate scales, BFGS estimates curvature, and backtracking accepts only a lower
    full posterior score. Every trial rebuilds the scored physics; derivative shortcuts do not replace trial scores. The
    returned trace explains each stopping decision.
    """
    state = np.asarray(initial, dtype=float).copy()
    initial_value = current = objective.scalar(state)
    if current >= 1e29:
        raise ValueError("No finite initial full-physics hypothesis")
    origin, coordinates = state.copy(), np.zeros(38)
    inverse, previous_coordinates, previous_gradient = np.eye(38), None, None
    radius, history, trace = 16.0, [], []
    for iteration in range(4 if NATIVE_INITIALIZER else updates):
        if iteration == 3 and trace[-1].get("improvement", 0.0) <= 1.0:
            break
        before = current
        refresh = iteration in (0, 2)
        try:
            physical, jacobian, center, precision, derivative = objective.gradient(state, iteration, navigation=refresh)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            trace.append(dict(iteration=iteration, accepted=False, derivative_failure=str(error)))
            break
        if (refresh):
            transform = metric(objective, state, jacobian, center, precision)
            inverse, previous_coordinates, previous_gradient = np.eye(38), None, None
            origin, coordinates = state.copy(), np.zeros(38)
            if iteration:
                records = history + [(state.copy(), physical.copy())]
                for (old_state, old_gradient), (new_state, new_gradient) in zip(records[:-1], records[1:]):
                    inverse = bfgs(
                        inverse, np.linalg.solve(transform, new_state - old_state),
                        transform.T @ (new_gradient - old_gradient), reset=False
                    )
        gradient = transform.T @ physical
        if previous_coordinates is not None:
            inverse = bfgs(inverse, coordinates - previous_coordinates, gradient - previous_gradient)
        history = (history + [(state.copy(), physical.copy())])[-2:]
        direction = -inverse @ gradient
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm == 0.0:
            break
        if norm > radius:
            direction *= radius / norm
        if gradient @ direction >= 0.0:
            direction = -gradient / max(float(np.linalg.norm(gradient)) / radius, 1.0)
        slope = float(gradient @ direction)
        fraction, accepted, trials = 1.0, False, []
        for _ in range(6):
            trial_coordinates = coordinates + fraction * direction
            trial = origin + transform @ trial_coordinates
            value = objective.scalar(trial)
            trials.append([float(fraction), float(value)])
            if before - value > max(1e-7, -1e-4 * fraction * slope):
                denominator = 2 * (value - before - fraction * slope)
                polish_fraction = (-slope * fraction**2 / denominator if denominator > 0.0 else None)
                if (polish_fraction is not None and 0.1 * fraction < polish_fraction < 0.9 * fraction):
                    polished_coordinates = coordinates + polish_fraction * direction
                    polished = origin + transform @ polished_coordinates
                    polished_value = objective.scalar(polished)
                    trials.append([float(polish_fraction), float(polished_value)])
                    if polished_value < value:
                        fraction, trial_coordinates, trial, value = (
                            polish_fraction, polished_coordinates, polished, polished_value
                        )
                predicted = -fraction * slope - 0.5 * fraction**2 * float(
                    direction @ np.linalg.solve(inverse, direction)
                )
                ratio = (before - value) / predicted if predicted > 0.0 else None
                if (
                    fraction == 1.0 and ratio is not None and ratio > 0.75 and np.linalg.norm(direction) > 0.8 * radius
                ):
                    radius = min(16.0, 2 * radius)
                elif fraction < 0.5:
                    radius = max(0.25, 0.5 * radius)
                previous_coordinates, previous_gradient = (coordinates.copy(), gradient.copy())
                current, state, coordinates, accepted = (value, trial, trial_coordinates, True)
                break
            denominator = 2 * (value - before - fraction * slope)
            next_fraction = 0.5 * fraction
            if (np.isfinite(value) and value < 1e29 and slope < 0.0 and denominator > 0.0):
                next_fraction = float(np.clip(-slope * fraction**2 / denominator, 0.1 * fraction, 0.5 * fraction))
            next_fraction = max(next_fraction, 1 / 32)
            if next_fraction >= fraction:
                break
            fraction = next_fraction
        trace.append(
            dict(
                iteration=iteration, accepted=accepted, improvement=before - current,
                gradient_norm=float(np.linalg.norm(gradient)), metric_refreshed=refresh, trust_radius=radius,
                line_trials=trials, derivative=derivative, state=state.tolist()
            )
        )
        if not accepted:
            break
    final, _, _, amplitude = objective.calculate(state, order=(128 if NATIVE_INITIALIZER else final_order))
    return dict(
        state=state.tolist(), posterior_nll=final, initial_nll=initial_value, trace=trace, amplitude=amplitude,
        scalar_calls=objective.calls, invalid_trials=objective.invalid, score_scope="compressed_proposal"
    )
