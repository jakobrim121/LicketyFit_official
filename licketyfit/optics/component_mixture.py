"""Assemble the accepted primary, electron and indirect-light approximations.

The baseline indirect field is rebuilt when global track parameters change. Within a bend search, reflected and
molecular-scattered light stay fixed. Primary light is replaced by its curved, wavelength-resolved field. Electron light
uses the supplied difference-matching prescription described below. These are properties of the retained model, not
claims of exact transport.
"""

from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from ..readout.arrival_prediction import ArrivalPrediction
from ..physics.cherenkov.primary_spectrum import primary_timing_sources
from ..physics.cherenkov.source_normalization import normalize_sources

@dataclass(frozen=True)
class ReferenceLight:
    """Full straight-track reference, before detector light-yield calibration."""

    charge: np.ndarray
    timing_charge: np.ndarray
    primary_charge: np.ndarray
    electron_charge: np.ndarray
    arrivals: ArrivalPrediction
    reflection_charge: np.ndarray | None = None

@dataclass(frozen=True)
class ZeroBendLight:
    """Reference values used to match the curved and straight approximations.

    In the accepted absolute-primary model, ``primary_charge`` is the same reference primary field used by
    ``ReferenceLight``. The subtraction/addition order is retained for exact numerical compatibility with the supplied
    fit. Electron values come from a distinct zero-bend curved calculation.
    """

    primary_charge: np.ndarray
    electron_charge: np.ndarray
    electron_source_charge: np.ndarray
    electron_source_time: np.ndarray

@dataclass(frozen=True)
class MolecularReference:
    """Straight primary support and the independently scattered field."""

    primary_charge: np.ndarray
    active: np.ndarray
    scattered: object

class OpticalPrediction(NamedTuple):
    expected_pe: np.ndarray
    timing_pe: np.ndarray
    arrivals: ArrivalPrediction
    path: dict
    primary_charge: np.ndarray
    pe_scale: float

def match_electron_sources(base_charge, base_time, zero_charge, zero_time, current_charge, current_time, target_charge):
    """Transfer changes from the curved electron model onto the reference.

    Longitudinal source cells are fixed labels. Their candidate charge is base + current - zero-bend. After clamping
    negative cells, normalize each PMT column to the same aggregate used for charge. If every candidate cell vanishes
    despite a positive aggregate, use current support, then base support. This resolves a decomposition degeneracy
    without changing charge.
    """
    current_charge = np.asarray(current_charge, dtype=np.float64)
    current_time = np.asarray(current_time, dtype=np.float64)
    if (current_charge.shape != base_charge.shape or current_time.shape != base_charge.shape):
        raise ValueError("Electron source arrays have inconsistent shapes")
    candidate = base_charge + current_charge - zero_charge
    positive = np.maximum(candidate, 0.0)
    target_positive = np.maximum(target_charge, 0.0)
    missing = (target_positive > 1e-12) & (np.sum(positive, axis=0) <= 0.0)
    current_fallback = np.zeros(target_charge.shape, dtype=bool)
    base_fallback = np.zeros(target_charge.shape, dtype=bool)
    if np.any(missing):
        current_rows = np.maximum(current_charge, 0.0)
        current_fallback = missing & (np.sum(current_rows, axis=0) > 0.0)
        candidate[:, current_fallback] = current_rows[:, current_fallback]
        remaining = missing & ~current_fallback
        if np.any(remaining):
            base_rows = np.maximum(base_charge, 0.0)
            base_fallback = remaining & (np.sum(base_rows, axis=0) > 0.0)
            candidate[:, base_fallback] = base_rows[:, base_fallback]
    charge = normalize_sources(candidate, target_charge)

    # Transport the shift of a source's mean time, preserving its identity. Newly illuminated cells use their current
    # time directly. The support recovery above must also select the corresponding set of source times.
    times = np.array(base_time, copy=True)
    both = ((zero_charge > 0.0) & (current_charge > 0.0) & np.isfinite(zero_time) & np.isfinite(current_time))
    times[both] = base_time[both] + (current_time[both] - zero_time[both])
    new_only = (zero_charge <= 0.0) & (current_charge > 0.0) & np.isfinite(current_time)
    times[new_only] = current_time[new_only]
    if np.any(current_fallback):
        times[:, current_fallback] = current_time[:, current_fallback]
    if np.any(base_fallback):
        times[:, base_fallback] = base_time[:, base_fallback]
    times[charge <= 0.0] = np.inf
    return np.ascontiguousarray(charge), np.ascontiguousarray(times)

def combine_light(
    reference, zero, primary_charge, primary_time, path, *, electron_charge, electron_source_charge,
    electron_source_time, scale, charge_floor_pe, primary_receiver_indices, spectral_sources=None, event_total_pe=None
):
    """Form the all-PMT charge and source-resolved first-arrival prediction.

    Direct primary and electron fields already contain their own survival. Applying the straight primary's attenuation
    to this correction again would count removal twice. Reflections and molecular sources remain the shared reference
    arrays, preserving exact timing-workspace reuse.
    """
    primary_charge = np.asarray(primary_charge, dtype=np.float64)
    primary_time = np.asarray(primary_time, dtype=np.float64)
    electron_charge = np.asarray(electron_charge, dtype=np.float64)
    primary_change = primary_charge - zero.primary_charge
    electron_change = electron_charge - zero.electron_charge
    corrected_primary = np.maximum(reference.primary_charge + primary_change, 0.0)
    raw_charge = np.maximum(reference.charge + primary_change + electron_change, 0.0)
    raw_timing = np.maximum(reference.timing_charge + primary_change + electron_change, 0.0)
    if event_total_pe is not None:
        total = float(np.sum(raw_charge))
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("Positive observed charge has zero raw optical prediction")
        scale = float(event_total_pe) / total
    expected_pe = np.maximum(raw_charge * scale, charge_floor_pe)
    timing_pe = raw_timing * scale

    base = reference.arrivals
    active = np.asarray(base.active, dtype=np.int32)
    primary_active = corrected_primary[active]
    primary_times = np.array(primary_time[active], copy=True)
    primary_times[primary_active <= 0.0] = np.inf
    source_charge = np.array(base.base_mass, dtype=np.float64, copy=True)
    source_times = np.array(base.base_time, dtype=np.float64, copy=True)
    source_charge[0], source_times[0] = primary_active, primary_times
    if electron_source_charge is not None:
        stop = 1 + len(zero.electron_source_charge)
        target = (reference.electron_charge[active] + electron_charge[active] - zero.electron_charge[active])
        charge, times = match_electron_sources(
            base.base_mass[1:stop], base.base_time[1:stop], zero.electron_source_charge, zero.electron_source_time,
            electron_source_charge, electron_source_time, target
        )
        source_charge[1:stop], source_times[1:stop] = charge, times
    if spectral_sources is not None:
        charge, times = primary_timing_sources(
            np.asarray(spectral_sources["mu"]), np.asarray(spectral_sources["time_ns"]), primary_receiver_indices,
            active, len(primary_charge), source_charge[0]
        )
        source_charge = np.r_[charge, source_charge[1:]]
        source_times = np.r_[times, source_times[1:]]
    arrivals = ArrivalPrediction(
        active, np.ascontiguousarray(source_charge), np.ascontiguousarray(source_times), float(scale),
        *base.reflection_arrays
    )
    return OpticalPrediction(expected_pe, timing_pe, arrivals, path, corrected_primary, scale)
