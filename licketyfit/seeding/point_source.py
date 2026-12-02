"""Robust point-source multilateration for analytic track initialization.

A finite muon track is not a point source. This fit supplies navigation information only: a position, a mean photon
direction and a weak spatial axis. It is never reported as the final track fit or as its uncertainty.
"""

from dataclasses import asdict, dataclass
import math
import time

import numpy as np
from scipy.optimize import least_squares

from ..trajectory.direction import normalize_direction
from .projection import project_point_to_active_water

@dataclass(frozen=True)
class PointMultilaterationResult:
    point_mm: np.ndarray
    emission_time_ns: float
    weak_axis: np.ndarray
    mean_direction: np.ndarray
    safe_reference_mm: np.ndarray
    spatial_information_eigenvalues: np.ndarray
    spatial_information_condition: float
    photon_resultant_length: float
    chi2: float
    n_dof: int
    n_hits: int
    nfev: int
    wall_s: float
    point_inside_active_water: bool

    def metadata(self):
        record = {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in asdict(self).items()
        }
        record["chi2_per_dof"] = (float(self.chi2 / self.n_dof) if self.n_dof > 0 else None)
        return record

def select_hits(positions, charge, times, timing_sigma_ns, minimum_hits, maximum_hits):
    """Keep one timestamp per valid PMT, optionally limiting navigation work."""
    positions = np.asarray(positions, dtype=np.float64)
    charge = np.asarray(charge, dtype=np.float64).reshape(-1)
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("PMT positions must have shape (N,3)")
    if positions.shape[0] != charge.size or times.size != charge.size:
        raise ValueError("PMT positions, charge and times must be aligned")
    raw_sigma = np.asarray(timing_sigma_ns, dtype=np.float64)
    sigma = (np.full(charge.size, float(raw_sigma), dtype=np.float64) if raw_sigma.ndim == 0 else raw_sigma.reshape(-1))
    if sigma.size != charge.size:
        raise ValueError("Timing uncertainties must be event-aligned")
    valid = (
        np.isfinite(charge)
        & (charge > 0)
        & np.isfinite(times)
        & np.isfinite(sigma)
        & (sigma > 0)
        & np.all(np.isfinite(positions), axis=1)
    )
    indices = np.flatnonzero(valid)
    if indices.size < max(4, int(minimum_hits)):
        raise ValueError("Too few finite timed PMTs for multilateration")
    if maximum_hits is not None and int(maximum_hits) > 0:
        limit = max(int(minimum_hits), int(maximum_hits))
        if indices.size > limit:
            # Mix early and bright channels; do not count a bright PMT as several independent timestamps. Fill overlap
            # from detector order.
            early_count = max(1, limit // 2)
            early = indices[np.argsort(times[indices], kind="mergesort")[:early_count]]
            bright = indices[np.argsort(-charge[indices], kind="mergesort")[:limit - early_count]]
            selected, seen = [], set()
            for raw_index in np.concatenate((early, bright, indices)):
                index = int(raw_index)
                if index not in seen:
                    seen.add(index)
                    selected.append(index)
                if len(selected) >= limit:
                    break
            indices = np.asarray(selected, dtype=np.int64)
    return tuple(np.ascontiguousarray(array[indices], dtype=np.float64) for array in (positions, charge, times, sigma))

def fit_point_multilateration(
    detector, positions, charge, times, *, timing_sigma_ns=1.0, group_refractive_index=1.373, minimum_hits=8,
    maximum_hits=None, huber_scale_sigma=1.0, maximum_nfev=64, maximum_information_condition=1e6
):
    """Fit point position and emission time with a robust timing residual.

    The broad detector-scaled box bounds the numerical solve. Afterwards, exact water geometry determines whether the
    point needs projection. Profiling emission time out of the information matrix identifies the weakest spatial axis;
    photon directions resolve its sign ambiguity.
    """
    positions, charge, times, sigma = select_hits(
        positions, charge, times, timing_sigma_ns, int(minimum_hits), maximum_hits
    )
    refractive_index = float(group_refractive_index)
    if not math.isfinite(refractive_index) or refractive_index <= 1:
        raise ValueError("Group refractive index must be finite and greater than one")
    velocity = 299.792458 / refractive_index
    centre = np.asarray(detector.reference_center, dtype=np.float64)
    if centre.shape != (3, ) or not np.all(np.isfinite(centre)):
        raise ValueError("Detector reference centre is unavailable")
    axis_lower = np.asarray(detector.axis_lo, dtype=np.float64)
    axis_upper = np.asarray(detector.axis_hi, dtype=np.float64)
    diagonal = float(np.linalg.norm(axis_upper - axis_lower))
    if not math.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Detector bounds are invalid")
    distance0 = np.linalg.norm(positions - centre[None, :], axis=1)
    emission0 = float(np.median(times - distance0 / velocity))
    time_padding = max(100.0, 2.0 * diagonal / velocity)
    lower = np.concatenate((axis_lower - diagonal, [emission0 - time_padding]))
    upper = np.concatenate((axis_upper + diagonal, [emission0 + time_padding]))
    initial = np.concatenate((centre, [emission0]))

    def residual(parameters):
        distance = np.linalg.norm(positions - parameters[:3][None, :], axis=1)
        return (times - float(parameters[3]) - distance / velocity) / sigma

    def jacobian(parameters):
        displacement = positions - parameters[:3][None, :]
        distance = np.linalg.norm(displacement, axis=1)
        if np.any(distance <= 1e-9):
            distance = np.maximum(distance, 1e-9)
        spatial = displacement / distance[:, None] / velocity / sigma[:, None]
        return np.ascontiguousarray(np.column_stack((spatial, -1.0 / sigma)), dtype=np.float64)

    start_time = time.perf_counter()
    fit = least_squares(
        residual, initial, jac=jacobian, bounds=(lower, upper), method="trf", loss="huber",
        f_scale=max(float(huber_scale_sigma), 1e-6), max_nfev=max(8, int(maximum_nfev))
    )
    wall_s = float(time.perf_counter() - start_time)
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise RuntimeError("Point multilateration did not converge: " + str(fit.message))
    robust_jacobian = np.asarray(fit.jac, dtype=np.float64)
    if robust_jacobian.shape != (positions.shape[0], 4):
        raise RuntimeError("Point multilateration returned an invalid Jacobian")
    information = robust_jacobian.T @ robust_jacobian
    time_information = float(information[3, 3])
    if not math.isfinite(time_information) or time_information <= 0:
        raise RuntimeError("Emission-time information is singular")
    spatial_information = (information[:3, :3] - np.outer(information[:3, 3], information[3, :3]) / time_information)
    eigenvalues, eigenvectors = np.linalg.eigh(spatial_information)
    if not np.all(np.isfinite(eigenvalues)) or float(eigenvalues[0]) <= 0:
        raise RuntimeError("Profiled spatial information is not positive definite")
    condition = float(eigenvalues[-1] / eigenvalues[0])
    if not math.isfinite(condition) or condition > float(maximum_information_condition):
        raise RuntimeError("Profiled spatial information is ill-conditioned")

    point = np.asarray(fit.x[:3], dtype=np.float64)
    photon_vectors = positions - point[None, :]
    photon_distance = np.linalg.norm(photon_vectors, axis=1)
    if np.any(photon_distance <= 1e-9):
        raise RuntimeError("Multilateration point coincides with a PMT")
    mean_photon_direction = np.mean(photon_vectors / photon_distance[:, None], axis=0)
    resultant = float(np.linalg.norm(mean_photon_direction))
    if not math.isfinite(resultant) or resultant <= 1e-8:
        raise RuntimeError("Mean photon direction is undefined")
    mean_direction = normalize_direction(mean_photon_direction)
    weak_axis = normalize_direction(eigenvectors[:, 0])
    if float(np.dot(weak_axis, mean_direction)) < 0:
        weak_axis = -weak_axis
    safe_reference = project_point_to_active_water(detector, point)
    if safe_reference is None:
        raise RuntimeError("Multilateration point cannot be projected into active water")
    pulls = residual(fit.x)
    return PointMultilaterationResult(
        np.ascontiguousarray(point, dtype=np.float64),
        float(fit.x[3]), np.ascontiguousarray(weak_axis, dtype=np.float64),
        np.ascontiguousarray(mean_direction, dtype=np.float64), np.ascontiguousarray(safe_reference, dtype=np.float64),
        np.ascontiguousarray(eigenvalues, dtype=np.float64), condition, resultant, float(np.dot(pulls, pulls)),
        int(positions.shape[0] - 4), int(positions.shape[0]), int(fit.nfev), wall_s, bool(detector.contains(point))
    )
