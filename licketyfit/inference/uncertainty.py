"""Local covariance for the seven reported track parameters."""

from dataclasses import dataclass
import time

import numpy as np
from scipy.linalg import solve_triangular

PARAMETERS = ("x0", "y0", "z0", "direction_u", "direction_v", "initial_momentum_mev_c", "t0")
UNITS = ("mm", "mm", "mm", "dimensionless", "dimensionless", "MeV/c", "ns")

@dataclass(frozen=True)
class Information:
    """Precision in scaled coordinates and the physical point where it was built."""

    matrix: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    scales: np.ndarray
    analog: np.ndarray | None = None

def correlated_information(matrix, origin, axes, analog):
    from .final_objective import SCALES

    scales = np.r_[SCALES, 1.0] if len(origin) == 39 else SCALES
    return Information(matrix, origin, axes, scales, analog)

def unavailable(reason, *, method=None, evaluation=None):
    """Record why an accepted fit has no usable covariance."""
    return dict(
        status="unavailable", method=method, parameters=list(PARAMETERS), units=dict(zip(PARAMETERS, UNITS)),
        values=None, standard_errors=None, covariance=None, reason=reason, coverage_calibrated=False,
        stationarity_certified=False, information_evaluation=evaluation
    )

def covariance(information, response):
    """Invert the unfloored precision while retaining all active nuisance coordinates."""
    matrix = 0.5 * (information + information.T)
    if not np.isfinite(matrix).all() or not np.isfinite(response).all():
        raise ValueError("Nonfinite information or parameter response")
    if not len(matrix):
        return np.zeros((len(response), len(response))), 1.0
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues[0] <= 0.0 or eigenvalues[-1] > 1e12 * eigenvalues[0]:
        raise ValueError("Information is not positive definite or is ill conditioned")
    root = np.linalg.cholesky(matrix)
    whitened = solve_triangular(root, response.T, lower=True, check_finite=False)
    return whitened.T @ whitened, float(eigenvalues[-1] / eigenvalues[0])

def parameter_response(state, material, range_step, *, mean_loss=False):
    """Differentiate the energy law used by the accepted fit to report momentum."""
    radius = state[5]
    response = np.eye(7, len(state))
    if mean_loss:
        energy = material.range_mm_to_energy
        kinetic = float(energy(radius))
        high, low = energy(radius + range_step), energy(radius - range_step)
    else:
        from ..physics.energy_loss.energy_fluctuations import law

        def energy(radius):
            # ParticleTrack indexes the fluctuation law with the inverse-table round trip.
            mean_range = material.energy_to_range_mm(material.range_mm_to_energy(float(radius)))
            distribution = law(float(mean_range))
            return float(distribution["k"][0]), float(distribution["phi"][0])

        mean, spread = energy(radius)
        loss = state[31]
        kinetic = mean + spread * loss
        high_mean, high_spread = energy(radius + range_step)
        low_mean, low_spread = energy(radius - range_step)
        high, low = high_mean + high_spread * loss, low_mean + low_spread * loss
    if kinetic <= 0.0:
        raise ValueError("Nonpositive initial kinetic energy")
    mass = float(material.mass_mev)
    momentum = np.sqrt(kinetic * (kinetic + 2.0 * mass))
    dp_denergy = (kinetic + mass) / momentum
    response[5, 5] = dp_denergy * (high - low) / (2.0 * range_step)
    if not mean_loss:
        response[5, 31] = dp_denergy * spread
    return np.r_[state[:5], momentum, state[6]], response

def estimate(state, estimates, chart, material, information, *, method, evaluation, mean_loss=False):
    """Report the covariance around the fitted parameters without changing the fit."""
    tick = time.process_time()
    result = unavailable(None, method=method, evaluation=evaluation)
    try:
        info = information()
        state = np.asarray(state, dtype=float)
        values, response = parameter_response(state, material, info.scales[5] * 1e-5, mean_loss=mean_loss)
        values[5] = estimates["initial_momentum_mev_c"]
        axes = info.axes
        projected, condition = covariance(info.matrix, response[:, axes] * info.scales[axes])
        errors = np.sqrt(np.diag(projected))
        fixed = ~np.isin(np.arange(7), axes)
        if not mean_loss and 31 in axes:
            fixed[5] = False
        if not np.isfinite(projected).all() or np.any(errors[~fixed] <= 0.0):
            raise ValueError("Invalid projected covariance")
        shift = (state - info.origin)[axes] / info.scales[axes]
        result.update(
            status="approximate_uncalibrated", values=dict(zip(PARAMETERS, values.tolist())),
            standard_errors=dict(zip(PARAMETERS, errors.tolist())), covariance=projected.tolist(),
            fixed_parameters=[name for name, is_fixed in zip(PARAMETERS, fixed)
                              if is_fixed], direction_chart=chart.as_metadata(), information_condition_number=condition,
            information_matches_estimate=bool(np.array_equal(state, info.origin)),
            information_displacement=float(np.sqrt(max(0.0, shift @ info.matrix @ shift)))
        )
        result.pop("reason")
    except Exception as error:
        # A numerical or domain failure in optional reporting leaves the accepted fit intact.
        result["reason"] = f"{type(error).__name__}: {error}"
    result["cpu_s"] = time.process_time() - tick
    return result

def from_correlated(objective, state, estimates, info, *, stop_information=None, analog=False):
    """Reuse the prompt curvature and optionally add the local stop-measurement term."""
    def information():
        matrix = info.analog if analog else info.matrix
        if stop_information is not None:
            scaled = info.scales[info.axes]
            stop = stop_information(np.asarray(state, dtype=float))[np.ix_(info.axes, info.axes)]
            matrix = matrix + stop * np.outer(scaled, scaled)
        return Information(matrix, info.origin, info.axes, info.scales)

    method = "reused_correlated_information" if stop_information is None else "correlated_information_with_stop"
    evaluation = "correlated_start" if stop_information is None else "prompt_at_correlated_start_and_stop_at_estimate"
    return estimate(
        state, estimates, objective.chart, objective.fitter.optics.material, information, method=method,
        evaluation=evaluation
    )
