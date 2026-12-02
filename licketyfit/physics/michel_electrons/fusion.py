"""Condition the prompt-fit state on the independently timed stopping signal."""

from dataclasses import replace

import numpy as np
from scipy.special import log_ndtr, logsumexp

from licketyfit.correlated.operators.correlated_navigation import navigation
from licketyfit.inference.final_fit import estimates

STOP_COVARIANCE_KEYS = {
    "point": "covariance",
    "corrected": "corrected_covariance",
    "wave_point": "wave_covariance",
    "joint_point": "joint_covariance",
    "containment": None
}

def path_at(evaluator, state, *, derivatives=False, include_track=False):
    resolved = evaluator.resolve(state[:7])
    if resolved is None:
        return (None, None, None) if include_track else (None, None)
    track = replace(evaluator.optics.track(resolved, refined=True), loss_coordinate=float(state[31]))
    fixed = evaluator.paths.fixed_state(track)
    path = evaluator.paths.path(fixed, state[7:31], evaluator.optics.boundary, derivatives=derivatives)
    return (path, fixed, track) if include_track else (path, fixed)

def endpoint_differential(evaluator, state, tail):
    path, fixed = path_at(evaluator, state, derivatives=True)
    if path is None or path['clipped']:
        return None
    mean, noise = tail.mean_and_noise(path, fixed['residual_covariance'][-1])
    J = np.zeros((3, len(state)))
    J[:, :3] = np.eye(3)
    J[:, 7:31] = path['position_derivative'][-1] + tail.tail_length * path['tangent_derivative_coeff'][-1]
    for axis, step in ((3, 1.e-5), (4, 1.e-5), (5, .01), (31, 1.e-4)):
        values = []
        for delta in (-step, step):
            shifted = state.copy()
            shifted[axis] += delta
            path, _ = path_at(evaluator, shifted)
            if path is None or path['clipped']:
                return None
            values.append(path['position'][-1] + tail.tail_length * path['tangent'][-1])
        J[:, axis] = (values[1] - values[0]) / (2. * step)
    return mean, noise, J

def stop_nll(tail, observed, mean, noise, *, clearance_limit=150.):
    """Stopping likelihood with a narrow signal and a displaced-light component."""
    def contained(point, covariance):
        distances = tail.constraints(point)
        face = np.argmin(distances)
        if distances[face] > clearance_limit:
            return 0.
        normal = np.array([(tail.constraints(point + step)[face] - tail.constraints(point - step)[face]) / .06
                           for step in .03 * np.eye(3)])
        if np.linalg.norm(normal) < .5:
            return 0.
        sigma = np.sqrt(max(normal @ covariance @ normal, 1.))
        return float(log_ndtr(distances[face] / sigma))

    if observed is None:
        return -contained(mean, noise)
    residual = observed["point"] - mean
    receive = noise + observed["covariance"]
    parts = []
    for width, probability in ((0., .82), (250., .18)):
        total = receive + np.eye(3) * width**2
        q = np.linalg.solve(total, residual)
        posterior = noise - noise @ np.linalg.solve(total, noise)
        parts.append(
            np.log(probability) - .5 * (np.linalg.slogdet(total)[1] + residual @ q) +
            contained(mean + noise @ q, posterior)
        )
    return -float(logsumexp(parts))

def stop_information(evaluator, state, tail, observed, *, clearance_limit=150.):
    """Pull the local stop-likelihood curvature back through the track endpoint."""
    endpoint = endpoint_differential(evaluator, state, tail)
    if endpoint is None:
        raise ValueError("No contained endpoint for the uncertainty model")
    mean, noise, response = endpoint

    def score(delta):
        return stop_nll(tail, observed, mean + delta, noise, clearance_limit=clearance_limit)

    # The covariance of the short unobserved track tail is held at the fitted path.
    # Only the three endpoint coordinates are probed. No photon transport is needed.
    step = .1
    axes = step * np.eye(3)
    center = score(np.zeros(3))
    hessian = np.diag([(score(axis) - 2. * center + score(-axis)) / step**2 for axis in axes])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = axes[i], axes[j]
        hessian[i, j] = hessian[j, i] = (score(a + b) - score(a - b) - score(-a + b) + score(-a - b)) / (4. * step**2)
    return response.T @ hessian @ response

def posterior_root(objective, state):
    _, response, center, precision, _ = objective.gradient(state, 0, navigation=True)
    return navigation(objective, state, np.arange(len(state)), response, center, precision, shared_covariance=True)

def truncate(mean, covariance, cross, tail):
    constraints = tail.constraints(mean)
    face = int(np.argmin(constraints))
    clearance = float(constraints[face])
    if clearance > 160.:
        return np.zeros(len(cross)), 0.
    perturbation = .005 * np.eye(3)
    normal = np.array([(tail.constraints(mean + d)[face] - tail.constraints(mean - d)[face]) / .01
                       for d in perturbation])
    projected = float(normal @ covariance @ normal)
    if projected <= 1.e-10 or np.linalg.norm(normal) < .5:
        return np.zeros(len(cross)), 0.
    width = np.sqrt(projected)
    standardized = clearance / width
    log_probability = float(log_ndtr(standardized))
    inverse_mills = np.exp(-.5 * standardized**2 - .5 * np.log(2. * np.pi) - log_probability)
    return (inverse_mills / width) * (cross @ normal), log_probability

def update_endpoint(
    objective, state, saved, tail, measurement, root=None, *, report=None, variants=None, contained=False
):
    evaluator = objective.evaluator
    differential = endpoint_differential(evaluator, state, tail)
    if differential is None:
        return dict(status='crossing', fits={})
    if root is None:
        root = posterior_root(objective, state)
    mean, noise, J = differential
    detector_root = J @ root
    covariance = detector_root @ detector_root.T
    cross = root @ detector_root.T
    prediction = noise + covariance
    fits = {}
    if variants is None:
        variants = ('point', 'corrected')
    for label in variants:
        cov_key = STOP_COVARIANCE_KEYS[label]
        if cov_key is None:
            change, _ = truncate(mean, prediction, cross, tail)
            if not np.any(change):
                continue
            weight = None
        else:
            if label not in measurement:
                continue
            residual = np.asarray(measurement[label]) - mean
            narrow = prediction + measurement[cov_key]
            broad = narrow + np.eye(3) * 250.**2
            precision = [np.linalg.solve(c, residual) for c in (narrow, broad)]
            logs, changes = [], []
            # Allow a displaced gamma cascade or unrelated delayed burst.
            for conditional, delta, prior in zip((narrow, broad), precision, (.82, .18), strict=True):
                log_likelihood = np.log(prior) - .5 * (np.linalg.slogdet(conditional)[1] + residual @ delta)
                change = cross @ delta
                if contained:
                    remainder = np.eye(3) - np.linalg.solve(conditional, prediction)
                    posterior = prediction @ remainder
                    correction, evidence = truncate(mean + prediction @ delta, posterior, cross @ remainder, tail)
                    change += correction
                    log_likelihood += evidence
                logs.append(log_likelihood)
                changes.append(change)
            probability = np.exp(logs - logsumexp(logs))
            weight = float(probability[0])
            change = probability @ np.asarray(changes)
        for fraction in (1., .5, .25):
            updated = state + fraction * change
            path, _, track = path_at(evaluator, updated, include_track=True)
            if path is None or path['clipped']:
                continue
            fit = estimates(objective, updated) if report is None else report(objective, updated, track, path)
            fits[label] = dict(estimates=fit, fraction=fraction, association=weight, state=updated.tolist())
            break
    return dict(
        status='adjusted' if fits else 'infeasible', fits=fits, prompt_stop=mean.tolist(),
        prompt_stop_covariance=prediction.tolist(), parameter_stop_cross=cross[:7].tolist(),
        range_loss_cross=cross[31].tolist()
    )
