"""Bounded complete-score updates in an explicit subset of track coordinates.

The detector pipeline selects active coordinates: all 38 for IWCD, or WCTE's physical coordinates plus optional free
brightness. A metric transform is built once; accepted steps must lower the complete correlated score. A bounded update
count does not certify stationarity.
"""

import time
import numpy as np
from scipy.linalg import null_space
from licketyfit.correlated.operators.correlated_navigation import navigation
from licketyfit.inference.final_search import bfgs

def search(
    objective, initial, checkpoint, updates=3, axes=None, *, metric_listener=None, fixed_rows=(), uncertainties=False
):
    tick = time.process_time()
    state = np.asarray(initial).copy()
    initial_value = value = objective.scalar(state)
    if value >= 1e29:
        raise ValueError("Invalid observed-native starting fit")
    axes = np.arange(len(state)) if axes is None else np.asarray(axes)
    origin = state.copy()
    coordinates = np.zeros(len(axes))
    inverse = np.eye(len(axes))
    previous = None
    trace = []
    information = analog = None
    for iteration in range(updates):
        g, j, c, p, metadata = objective.gradient(state, iteration, navigation=iteration == 0)
        if iteration == 0:
            transform = navigation(objective, state, axes, j, c, p, return_information=uncertainties)
            if uncertainties:
                transform, information = transform
            if metric_listener is not None:
                update_metric = navigation(
                    objective, state, axes, j, c, p, analog_charge=True, return_information=uncertainties
                )
                if uncertainties:
                    update_metric, analog = update_metric
                metric_listener(update_metric)
            if fixed_rows:
                transform = transform @ null_space(transform[np.asarray(fixed_rows, dtype=int)])
                coordinates = np.zeros(transform.shape[1])
                inverse = np.eye(transform.shape[1])
        gradient = transform.T @ g
        if previous is not None:
            inverse = bfgs(inverse, coordinates - previous[0], gradient - previous[1])
        direction = -inverse @ gradient
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm):
            raise ValueError("Nonfinite search direction")
        direction *= min(1.0, 4.0 / max(norm, 1e-30))
        if gradient @ direction >= 0:
            direction = -gradient / max(np.linalg.norm(gradient) / 4.0, 1.0)
        before = value
        slope = float(gradient @ direction)
        accepted = False
        trials = []
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            trial_coordinates = coordinates + fraction * direction
            trial = origin + transform @ trial_coordinates
            score = objective.scalar(trial)
            trials.append([fraction, float(score)])
            if before - score > max(1e-7, -1e-4 * fraction * slope):
                previous = coordinates.copy(), gradient.copy()
                coordinates, state, value = trial_coordinates, trial, float(score)
                accepted = True
                break
        trace.append(
            dict(
                iteration=iteration, accepted=accepted, nll=value, improvement=before - value,
                metric_gradient_at_start=float(abs(gradient).max()), line_trials=trials
            )
        )
        checkpoint(
            iteration + 1,
            dict(
                state=state.copy(), nll=value, initial_nll=initial_value, trace=trace.copy(), stationarity_claim=False,
                increment_cpu_s=time.process_time() - tick
            )
        )
        if not accepted:
            for remaining in range(iteration + 2, updates + 1):
                checkpoint(
                    remaining,
                    dict(
                        state=state.copy(), nll=value, initial_nll=initial_value, trace=trace.copy(),
                        stationarity_claim=False, increment_cpu_s=time.process_time() - tick
                    )
                )
            break
    if uncertainties and information is not None:
        from licketyfit.inference.uncertainty import correlated_information

        # Search-only freezes do not fix the underlying physical fit parameters.
        return correlated_information(information, origin, axes, analog)
