"""Map likelihood derivatives back to physical photon intensities and times."""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from ..readout.atom_pullback import input_kernel, histogram_pullback
from ..readout.wall_pullback import wall_vjp
from ..readout.arrival_moments import mean_derivative
from ..physics.reflections.curved_reflection import returned_time_bounds

def direct_rows(light):
    return np.r_[np.arange(light.direct_stop), np.arange(light.stop, len(light.mu))]

def adjoint(basis, gradient, time_gradient):
    """Undo atom sorting and time compression to recover physical sensitivities.

    An adjoint is the derivative of the scalar NLL with respect to an input. Reverse the direct, primary-wall, and
    electron-wall assembly separately. Returned arrays multiply physical mass/time derivatives by the chain rule.
    """
    if not NATIVE_INITIALIZER:
        if "_iwcd_physical_adjoint" in gradient:
            return gradient["_iwcd_physical_adjoint"]
    light, model = basis.light, basis.model
    active = model.active
    observed = basis.event.times[active]
    arguments = (light.mu, light.times, basis.offsets, basis.packed[8], gradient["packed"], time_gradient, observed)
    fixed_mass, fixed_time = input_kernel(*arguments, 0)
    electron_mass, electron_time = input_kernel(*arguments, 1)
    rows = direct_rows(light)
    mass, time = fixed_mass[rows].copy(), fixed_time[rows].copy()
    mass[light.start:light.direct_stop] = electron_mass[light.start:light.direct_stop]
    time[light.start:light.direct_stop] = electron_time[light.start:light.direct_stop]
    if not NATIVE_INITIALIZER:
        if getattr(light, "frozen_background", False):
            return dict(mu=mass, times=time)
    _, total, incident, keep, omitted, static = light.primary_wall
    primary_mass, primary_time, tail = wall_vjp(
        total, incident, static["transfer"], static["delay"], active.astype(np.int64),
        np.flatnonzero(keep).astype(np.int64), basis.relocation[0], light.t0, light.primary_timing_bins, len(light.mu),
        basis.offsets, basis.packed[8], gradient["packed"], time_gradient, observed, basis.primary_bins
    )
    if np.any(tail):
        score = np.zeros(len(light.raw_charge))
        score[active] = tail
        extra = static["transfer"].T @ score
        extra[keep] = 0.0
        primary_mass += extra
    grouped = getattr(light.wall, "electron_grouped", light.wall.grouped)
    illumination = light.electron_wall_illumination
    arrival = light.electron_wall_incident + light.t0
    lower, upper = returned_time_bounds(illumination, arrival, grouped)
    gmass = np.ascontiguousarray(electron_mass[light.direct_stop:light.stop])
    gtime = np.ascontiguousarray(electron_time[light.direct_stop:light.stop])
    if not NATIVE_INITIALIZER:
        from ..physics.reflections.selected_return_timing import receiver_rows

    transfer = ((np.ascontiguousarray(grouped.receiver_transfer[active])) if NATIVE_INITIALIZER else
                (receiver_rows(grouped.receiver_transfer, active)))
    if not NATIVE_INITIALIZER:
        receiver_delay = receiver_rows(grouped.receiver_delay_ns, active)
    if ((light.electron_timing_bins) if NATIVE_INITIALIZER else (isinstance(light.electron_wall_moments, dict))):
        if not NATIVE_INITIALIZER:
            from ..physics.reflections.factorized_return_timing import pullback as factorized_pullback

        electron_light, electron_arrival = ((
            histogram_pullback(
                illumination, arrival, transfer, np.ascontiguousarray(grouped.receiver_delay_ns[active]), lower, upper,
                light.electron_timing_bins, gmass, gtime, True
            )
        ) if NATIVE_INITIALIZER else (
            factorized_pullback(light.wall.return_timing_plan, illumination, light.electron_wall_moments, gmass, gtime)
        ))
    else:
        if NATIVE_INITIALIZER:
            shape = (*illumination.shape, len(active))
            electron_light = np.einsum("spi,ip->sp", gmass.reshape(shape), transfer)
            electron_arrival = gtime.reshape(shape).sum(2)
        else:
            if isinstance(light.electron_wall_moments, tuple):
                from ..physics.secondary_electrons.electron_timing import pullback as pooled_pullback

                electron_light, electron_arrival = pooled_pullback(
                    illumination, arrival, transfer, receiver_delay, lower, upper, light.electron_timing_bins, gmass,
                    gtime, light.electron_wall_moments
                )
            elif light.electron_timing_bins:
                electron_light, electron_arrival = histogram_pullback(
                    illumination, arrival, transfer, receiver_delay, lower, upper, light.electron_timing_bins, gmass,
                    gtime, True, light.electron_wall_moments
                )
            else:
                shape = (*illumination.shape, len(active))
                electron_light = np.einsum("spi,ip->sp", gmass.reshape(shape), transfer)
                electron_arrival = gtime.reshape(shape).sum(2)
    return dict(
        mu=mass, times=time, primary_light=primary_mass, primary_time=primary_time, electron_light=electron_light,
        electron_time=electron_arrival
    )

def time_difference(old, new, old_mass, new_mass):
    if old.shape != new.shape:
        raise ValueError("Physical source layout changed")
    shared = (old_mass > 0.0) & (new_mass > 0.0) & np.isfinite(old) & np.isfinite(new)
    missing = ((old_mass > 0.0) | (new_mass > 0.0)) & ~shared
    if np.sum(old_mass[missing]) + np.sum(new_mass[missing]) > 1e-9 * max(1.0, old_mass.sum()):
        raise ValueError("Physical source support changed")
    out = np.zeros_like(old)
    out[shared] = new[shared] - old[shared]
    return out

def optical_difference(center, trial):
    """Difference of uncompressed light fields for a small global step."""
    old, new = center.light, trial.light
    rows, new_rows = direct_rows(old), direct_rows(new)
    old_mu, new_mu = old.mu[rows], new.mu[new_rows]
    fields = dict(
        mu=new_mu - old_mu, times=time_difference(old.times[rows], new.times[new_rows], old_mu, new_mu),
        raw_charge=new.raw_charge - old.raw_charge, delta=new.delta - old.delta,
        reflected=trial.reflected - center.reflected, totals=trial.totals[2:4] - center.totals[2:4]
    )
    if not NATIVE_INITIALIZER:
        if getattr(old, "frozen_background", False):
            return fields
    fields["primary_light"] = new.primary_wall[1] - old.primary_wall[1]
    fields["primary_time"] = time_difference(
        old.primary_wall[2], new.primary_wall[2], old.primary_wall[1], new.primary_wall[1]
    )
    fields["electron_light"] = (new.electron_wall_illumination - old.electron_wall_illumination)
    fields["electron_time"] = time_difference(
        old.electron_wall_incident, new.electron_wall_incident, old.electron_wall_illumination,
        new.electron_wall_illumination
    )
    return fields

def contract(tangents, gradient, optical, *, source_rows=None):
    columns = tangents["mu"].shape[-1]
    result = np.zeros(columns)
    for name, value in tangents.items():
        score = (gradient[name] if name in ("raw_charge", "delta", "reflected", "totals") else optical[name])
        if source_rows is not None and name in ("mu", "times"):
            score = score[source_rows]
        result += np.einsum("ij,i->j", value.reshape(-1, columns), score.ravel())
    return result

def feature_jacobian(basis, amplitude, tangents, *, source_rows=None):
    light = basis.light
    charge = basis.norm * (tangents["raw_charge"] + (amplitude - 1.0) * tangents["delta"])
    charge[basis.norm * (light.raw_charge + (amplitude - 1.0) * light.delta) <= basis.model.charge_floor] = 0.0
    mass = tangents["mu"].copy()
    if source_rows is None:
        mass[light.start:light.direct_stop] *= amplitude
    else:
        electron = (source_rows >= light.start) & (source_rows < light.direct_stop)
        mass[electron] *= amplitude
    total = tangents["totals"] + tangents["reflected"]
    timing = mean_derivative(
        basis, amplitude, mass, tangents["times"], total[0] + amplitude * total[1], source_rows=source_rows
    )
    if NATIVE_INITIALIZER:
        return np.vstack((charge, timing))
    else:
        jacobian = np.vstack((charge, timing))
        if (getattr(basis.event, "consistent_navigation", False) and basis.model.event_total_pe is not None):
            # Navigation rescales the entire field by observed PE / raw PE. Its analytic columns must include that same
            # scale derivative.
            cached = getattr(basis, "_normalization_feature", None)
            if cached is None or cached[0] != amplitude:
                from ..readout.arrival_moments import inputs

                mass, times, total = inputs(basis, amplitude)[:3]
                clock = mean_derivative(basis, amplitude, mass[..., None], np.zeros((*mass.shape, 1)),
                                        total[:, None])[:, 0]
                value = light.charge_mean(amplitude).copy()
                value[value <= basis.model.charge_floor] = 0.0
                cached = (amplitude, np.r_[value, clock])
                basis._normalization_feature = cached
            log_scale = -tangents["raw_charge"].sum(0) / light.raw_charge.sum()
            jacobian += cached[1][:, None] * log_scale[None, :]
        return jacobian
