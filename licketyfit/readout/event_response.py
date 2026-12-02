"""Observed-event response, independent of track and detector geometry.

Read this module after ``charge_mixture`` and ``count_timing``. It binds the observations and detector response once,
then exposes charge, timing and time scan evaluations to the optimizer. Truth never enters these objects.
"""

from dataclasses import dataclass
import numpy as np

from ..detectors.transit_time import TransitTimeCalibration, prepare_observations
from . import gaussian_charge, wcsim_charge
from .charge_backend import ChargeWorkspace
from .reflection_arrivals import reflected_arrivals
from .timing_backend import TimingBackend

@dataclass(frozen=True)
class ResponseSettings:
    charge_model: str
    timing_model: str | TransitTimeCalibration
    gain_pe: float = 1.0
    spe_width_pe: float = 0.3
    threshold_pe: float = 0.2
    digitizer_output_factor: float = 0.985
    count_cap: int = 256
    exact_count_max: int = 24
    charge_subbins: int = 16
    reflection_occupancy_mixture: bool = True
    direct_support_pe: float = 1e-4

    def __post_init__(self):
        if self.charge_model not in {"gaussian_censored", "wcsim_r14374_ski", "wcsim_r12199_ski"}:
            raise ValueError(f"Unsupported charge response: {self.charge_model!r}")
        if not isinstance(self.timing_model, TransitTimeCalibration) and self.timing_model not in {
            "wcte_r14374", "iwcd_r12199"
        }:
            raise ValueError(f"Unsupported timing response: {self.timing_model!r}")
        for value in (self.gain_pe, self.spe_width_pe, self.digitizer_output_factor, self.direct_support_pe):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Response scales must be finite and positive")
        if not np.isfinite(self.threshold_pe) or self.threshold_pe < 0:
            raise ValueError("Charge threshold must be finite and nonnegative")
        if self.count_cap < 1 or self.exact_count_max < 1 or self.charge_subbins < 1:
            raise ValueError("Response table sizes must be positive")

    def charge_response(self, observed_charge):
        if self.charge_model == "gaussian_censored":
            return gaussian_charge.compound_response(
                observed_charge, self.gain_pe, self.spe_width_pe, self.threshold_pe, self.count_cap
            )
        return wcsim_charge.compound_response(
            observed_charge, response_model=self.charge_model, n_cap=self.count_cap, exact_n_max=self.exact_count_max,
            subbins=self.charge_subbins
        )

@dataclass(frozen=True)
class ReflectionWorkspace:
    active: np.ndarray
    source_arrays: tuple
    charge: np.ndarray
    times: np.ndarray
    inverse_sigma: np.ndarray
    mass: np.ndarray
    time_moment: np.ndarray
    total: np.ndarray

class ObservedResponse:
    """Shared observed digits, prompt bounds, and compound-charge likelihood."""
    def __init__(self, charge, times, prompt_bounds, settings, compiler=None, *, charge_workspace=None):
        self.charge = np.array(charge, dtype=np.float64, copy=True)
        self.times = np.array(times, dtype=np.float64, copy=True)
        if (
            self.charge.ndim != 1 or self.times.shape != self.charge.shape or np.any(~np.isfinite(self.charge))
            or np.any(self.charge < 0) or np.any(np.isinf(self.times))
        ):
            raise ValueError("Invalid observed charge or time arrays")
        self.prompt_lower, self.prompt_upper = map(float, prompt_bounds)
        if (
            not np.isfinite(self.prompt_lower) or not np.isfinite(self.prompt_upper)
            or self.prompt_upper <= self.prompt_lower
        ):
            raise ValueError("Prompt bounds must define a finite positive window")
        self.settings = settings
        if charge_workspace is None:
            response, charge_bounds = settings.charge_response(self.charge)
            charge_workspace = ChargeWorkspace(response, charge_bounds, compiler)
        self.charge_workspace = charge_workspace

    def charge_nll_with_score(self, expected_pe):
        expected = np.asarray(expected_pe, dtype=np.float64)
        if (expected.shape != self.charge.shape or np.any(~np.isfinite(expected)) or np.any(expected < 0)):
            return 1e30, np.zeros_like(expected, dtype=np.float64)
        return self.charge_workspace.evaluate(expected)

    def charge_nll(self, expected_pe):
        return float(self.charge_nll_with_score(expected_pe)[0])

class EventResponse(ObservedResponse):
    """Likelihood terms for one selected prompt event.

    Separate instances own the seed and final-fit timing laws. This class is the final integer-count model; the frozen
    seed approximation is elsewhere. Keep one instance throughout an event so its response and reflection workspaces are
    reused by nearby optimization trials.
    """
    def __init__(
        self, charge, times, prompt_bounds, settings, compiler=None, *, charge_workspace=None, timing_backend=None
    ):
        super().__init__(charge, times, prompt_bounds, settings, compiler, charge_workspace=charge_workspace)
        self.timing_backend = (TimingBackend(compiler) if timing_backend is None else timing_backend)
        self.reflection_cache = {}
        self.active_response_cache = {}
        self.source_mean_errors = []

    def prepare_reflections(self, prediction):
        """Resolve the fixed surface field into a sorted measure per PMT.

        Cached workspaces retain the source arrays, so object IDs cannot be recycled while a cache entry exists. Source
        arrays are immutable by contract; a changed optical field must use new arrays.
        """
        active = np.asarray(prediction.active, dtype=np.int32)
        shared = prediction.reflection_arrays
        key = tuple(id(array) for array in shared) + (active.tobytes(), )
        if key in self.reflection_cache:
            return self.reflection_cache[key]
        if active.ndim != 1 or np.any(active < 0) or np.any(active >= len(self.charge)):
            raise ValueError("Invalid active-PMT indices in optical prediction")
        charge, times, inverse_sigma = prepare_observations(
            self.charge, self.times, active, self.settings.digitizer_output_factor, self.settings.timing_model
        )
        if all(array is None for array in shared):
            mass = np.zeros((len(active), 0))
            moment, total = np.zeros_like(mass), np.zeros(len(active))
        else:
            if any(array is None for array in shared):
                raise ValueError("A reflected field requires all four source/transfer arrays")
            incident = np.ascontiguousarray(shared[0], dtype=np.float64)
            incident_times = np.ascontiguousarray(shared[1], dtype=np.float64)
            transfer = np.ascontiguousarray(shared[2], dtype=np.float32)
            flight_time = np.ascontiguousarray(shared[3], dtype=np.float32)
            if (
                incident.ndim != 1 or incident_times.shape != incident.shape
                or transfer.shape != (len(active), len(incident)) or flight_time.shape != transfer.shape
            ):
                raise ValueError("Reflected source and receiver dimensions disagree")
            sorting_observations = (charge, times, inverse_sigma)
            if getattr(self, "requires_all_source_channels", False):
                # An absent selected digit still needs its out-of-window optical probability; do not discard this
                # channel's sources.
                sorting_observations = (np.ones_like(charge), np.zeros_like(times), np.ones_like(inverse_sigma))
            mass, moment, total = reflected_arrivals(
                incident, incident_times, transfer, flight_time, *sorting_observations
            )
        workspace = ReflectionWorkspace(active, shared, charge, times, inverse_sigma, mass, moment, total)
        if len(self.reflection_cache) >= 64:
            self.reflection_cache.pop(next(iter(self.reflection_cache)))
        self.reflection_cache[key] = workspace
        return workspace

    def _active_response(self, active):
        key = active.tobytes()
        if key not in self.active_response_cache:
            self.active_response_cache[key] = (
                np.ascontiguousarray(self.charge_workspace.response[active]),
                np.ascontiguousarray(self.charge_workspace.charge_bounds[active])
            )
        return self.active_response_cache[key]

    def timing_responses(
        self, prediction, *, base_mass=None, base_time=None, pe_scales=None, time_shifts=0.0, workspace=None,
        expected_pe=None
    ):
        """Evaluate a batch of local source changes with one reflected field."""
        workspace = (self.prepare_reflections(prediction) if workspace is None else workspace)
        if base_mass is None:
            base_mass = np.asarray(prediction.base_mass, dtype=float)[None, :, :]
        if base_time is None:
            base_time = np.asarray(prediction.base_time, dtype=float)[None, :, :]
        if pe_scales is None:
            pe_scales = np.array([prediction.pe_scale])
        scales = np.asarray(pe_scales, dtype=float).reshape(-1)
        if scales.size == 0:
            return np.empty(0, dtype=float)
        shifts = np.broadcast_to(np.asarray(time_shifts, dtype=float), scales.shape).copy()
        if (np.any(~np.isfinite(scales)) or np.any(scales < 0) or np.any(~np.isfinite(shifts))):
            return np.full(scales.size, 1e30)
        response, bounds = self._active_response(workspace.active)
        if expected_pe is not None and len(self.source_mean_errors) < 100:
            raw = np.sum(np.where(np.isfinite(base_time[0]), np.maximum(base_mass[0], 0.0), 0.0), axis=0)
            raw += np.sum(workspace.mass, axis=1)
            expected = np.asarray(expected_pe)[workspace.active]
            relevant = ((expected > 1e-4 + 1e-12) & np.isfinite(workspace.times) & (workspace.charge > 0))
            error = (float(np.max(np.abs(raw[relevant] * scales[0] - expected[relevant]))) if np.any(relevant) else 0.0)
            self.source_mean_errors.append(error)
            if error > 1e-7 * max(1.0, float(np.max(expected))):
                raise ValueError(f"Timing sources disagree with the charge mean: {error}")
        return self.timing_backend.evaluate(
            np.ascontiguousarray(base_mass), np.ascontiguousarray(base_time), workspace.mass, workspace.time_moment,
            workspace.total, workspace.charge, workspace.times, workspace.inverse_sigma, scales, shifts,
            self.prompt_lower, self.prompt_upper, self.settings.reflection_occupancy_mixture,
            self.settings.direct_support_pe, response, bounds
        )

    def timing_nll(self, prediction, *, time_shift=0.0, expected_pe=None):
        return float(self.timing_responses(prediction, time_shifts=time_shift, expected_pe=expected_pe)[0])

    def joint_nll(self, expected_pe, prediction, *, time_shift=0.0):
        return self.charge_nll(expected_pe
                               ) + self.timing_nll(prediction, time_shift=time_shift, expected_pe=expected_pe)

    def time_scan(self, prediction, time_shifts, *, expected_pe=None):
        shifts = np.asarray(time_shifts, dtype=float).reshape(-1)
        mass = np.broadcast_to(prediction.base_mass, (len(shifts), ) + prediction.base_mass.shape)
        times = np.broadcast_to(prediction.base_time, mass.shape)
        return self.timing_responses(
            prediction, base_mass=mass, base_time=times, pe_scales=np.full(len(shifts), prediction.pe_scale),
            time_shifts=shifts, expected_pe=expected_pe
        )
