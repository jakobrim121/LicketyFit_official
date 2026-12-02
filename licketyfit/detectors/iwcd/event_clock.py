"""Use the observed IWCD pulse to choose a time origin for each fit."""

import numpy as np

from ...io.hits import DigitizedHits

def relative_ns(times, origin):
    """Use fixed femtosecond precision after subtracting the acquisition offset."""
    # A change of timestamp origin can perturb binary subtraction by fractions
    # of a femtosecond. The PMT response is resolved on nanosecond scales.
    return np.round(np.asarray(times, dtype=float) - origin, 6)

def first_coincidence(times, channels, width, minimum, before):
    end = np.searchsorted(times, times[:before] + width, side="left")
    for first in np.flatnonzero(end - np.arange(before) >= minimum):
        active = np.unique(channels[first:end[first]])
        if len(active) >= minimum and len(np.unique(active // 100)) >= 3:
            return int(first)
    return None

def pulse_anchor(times, channels, crossing):
    """Time the first coherent pulse across distinct PMTs and modules."""
    order = np.argsort(times, kind="stable")
    ordered = times[order]
    if len(ordered) == 0:
        raise ValueError("No mapped positive-charge digit is available to time the event")
    relative = relative_ns(ordered, ordered[0])
    channels = channels[order]
    crossing += 5.
    narrow = first_coincidence(relative, channels, 12., 8, len(relative))
    # An isolated, more dispersed flash can still precede a much brighter
    # pulse. Require more PMTs for the longer coincidence interval.
    prior = len(relative) if narrow is None else np.searchsorted(relative, relative[narrow] - crossing, side="left")
    broad = first_coincidence(relative, channels, crossing, 12, prior)
    first = broad if broad is not None else narrow
    if first is None:
        first, last = 0, len(relative)
    else:
        last = np.searchsorted(relative, relative[first] + crossing, side="right")
    core = relative[first:last]
    end = np.searchsorted(core, core + 8., side="left")
    peak = int(np.argmax(end - np.arange(len(core))))
    return float(ordered[first + peak + (end[peak] - peak) // 2])

def raw_frame(mapping, hits, diagonal, bounds):
    valid = np.isfinite(hits.time_ns) & np.isfinite(hits.charge_pe) & (hits.charge_pe > 0.)
    indices = np.flatnonzero(valid)
    mapped = np.fromiter((mapping.raw_to_channel.get(int(hits.pmt_id[i]) + mapping.id_offset, -1) for i in indices),
                         dtype=np.int64, count=len(indices))
    live = mapped >= 0
    times = hits.time_ns[indices[live]]
    channels = np.asarray(mapping.active_geometry_ids)[mapped[live]]
    crossing = diagonal * 1.40 / 299.792458
    if bounds is not None:
        lower, upper = map(float, bounds)
        if not np.isfinite([lower, upper]).all() or upper <= lower:
            raise ValueError("Prompt selection requires finite ordered bounds")
        gate = (relative_ns(times, lower) > 0.) & (relative_ns(times, upper) < 0.)
        origin = pulse_anchor(times[gate], channels[gate], crossing)
        local_bounds = tuple(relative_ns((lower, upper), origin))
    else:
        origin = pulse_anchor(times, channels, crossing)
        local_bounds = (-crossing - 5., crossing + 5.)
    shifted = DigitizedHits(hits.pmt_id, hits.charge_pe, relative_ns(hits.time_ns, origin))
    charge, timing = mapping.combine(shifted, prompt_min_ns=local_bounds[0], prompt_max_ns=local_bounds[1])
    if not np.any(charge > 0.):
        raise ValueError("No mapped charge survives the prompt selection")
    return (charge, timing, local_bounds), origin

def mapped_frame(charge, timing, bounds, diagonal, geometry_ids):
    charge, timing = np.asarray(charge), np.asarray(timing)
    lower, upper = map(float, bounds)
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError("Prompt selection requires finite ordered bounds")
    live = np.isfinite(timing) & (charge > 0.)
    origin = pulse_anchor(timing[live], np.asarray(geometry_ids)[live], diagonal * 1.40 / 299.792458)
    return (charge, relative_ns(timing, origin), tuple(relative_ns((lower, upper), origin))), origin

def state_in_frame(fit, origin):
    state = np.array(fit["state"], dtype=float, copy=True)
    stored = fit.get("event_clock")
    if stored is not None and state[6] == stored["reference_ns"] + stored["fitted_time_relative_ns"]:
        state[6] = stored["fitted_time_relative_ns"] + (stored["reference_ns"] - origin)
    else:
        state[6] -= origin
    return state

_TIMES = frozenset((
    "t0", "fitted_clock_ns", "causal_t0_ns", "delayed_clock_ns", "wave_t_ns", "joint_t_ns", "time_reference_ns",
    "incumbent_t0_ns", "emission_time_ns"
))
_INTERVALS = frozenset(("prompt_bounds_ns", "time_limits_ns"))

def _publish_fields(result, origin, seen):
    """Report track and measured-time diagnostics in the caller's coordinates."""
    if isinstance(result, dict):
        if id(result) in seen:
            return
        seen.add(id(result))
        for field, value in result.items():
            if field == "uncertainty":
                # The fitted time is absolute in output; its error is a width.
                _publish_fields(value.get("values"), origin, seen)
            elif field in _TIMES and value is not None:
                result[field] = float(value + origin)
            elif field in _INTERVALS:
                result[field] = [float(x + origin) for x in value]
            elif field == "state" and isinstance(value, (list, np.ndarray)) and len(value) >= 7:
                state = value.copy()
                state[6] = float(state[6] + origin)
                result[field] = state
            elif field == "sampled_points" and isinstance(value, (list, tuple)):
                result[field] = tuple((float(clock + origin), score) for clock, score in value)
            else:
                _publish_fields(value, origin, seen)
    elif isinstance(result, (list, tuple)):
        for item in result:
            if isinstance(item, dict):
                _publish_fields(item, origin, seen)

def publish_clock(result, origin):
    clock = float(result["state"][6])
    _publish_fields(result, origin, set())
    result["event_clock"] = dict(
        reference_ns=origin, fitted_time_relative_ns=clock, reference="observed IWCD prompt light"
    )
    return result
