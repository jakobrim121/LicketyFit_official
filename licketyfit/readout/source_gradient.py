"""Compose optical source Jacobians with charge and first-arrival derivatives.

This is the active fast nuisance-gradient route. The optical model supplies the centre prediction and two linearized
field variants per bend. Smooth PMTs use an analytic timing-operator derivative. Ambiguous PMTs reuse those same
variants in the literal likelihood, without new optical transport.

Detector-likelihood gradient from a batch of local optical variations.
"""

from licketyfit import NATIVE_INITIALIZER

import numpy as np

def field_gradient(event, expected_pe, charge_jacobian, variants, time_shift, *, field_step=1e-5, centre=None):
    """Differentiate timing literally; differentiate charge analytically.

    This route is used by the full physical polishing step. The faster source-operator derivative in ``source_gradient``
    serves the main search. Keeping the two routes explicit preserves the supplied optimizer.
    """
    modes = charge_jacobian.shape[1]
    if len(variants) != 2 * modes:
        raise ValueError("Each bend needs positive and negative field variants")
    if centre is not None and hasattr(event, "source_gradient"):
        return event.source_gradient(centre, variants, time_shift, field_step=field_step)
    _, score = event.charge_nll_with_score(expected_pe)
    timing_values = event.timing_responses(
        variants[0], base_mass=np.stack([p.base_mass for p in variants]),
        base_time=np.stack([p.base_time for p in variants]), pe_scales=np.array([p.pe_scale for p in variants]),
        time_shifts=time_shift
    )
    gradient = np.empty(modes, dtype=np.float64)
    # A separate dot product per mode preserves the established sum order.
    for mode in range(modes):
        gradient[mode] = (timing_values[2 * mode] - timing_values[2 * mode + 1]) / (2.0 * field_step)
        gradient[mode] += float(charge_jacobian[:, mode] @ score)
    return gradient

def source_nll_gradient(
    event, expected_pe, charge_jacobian, centre, variants, time_shift, backend, *, field_step=1e-5, allow_scale=False
):
    """Return the data-NLL gradient and an audit of per-PMT fallback choices.

    ``variants`` is [plus0, minus0, plus1, minus1, ...]. Their reflection arrays and PE scale must be identical to the
    centre's: only source fields vary. Gaussian bend priors and the fitted event-clock derivative are added by the
    optimizer outside this detector-response calculation.
    """
    modes = charge_jacobian.shape[1]
    if len(variants) != 2 * modes:
        raise ValueError("Each bend needs a positive and negative optical variant")
    workspace = event.prepare_reflections(centre)
    response, bounds = event._active_response(workspace.active)
    mass = np.ascontiguousarray(centre.base_mass, dtype=float)
    times = np.ascontiguousarray(centre.base_time, dtype=float)
    mass_derivative = np.empty((*mass.shape, modes))
    time_derivative, unsupported_time = np.zeros_like(mass_derivative), np.zeros(mass.shape[1], dtype=bool)
    for mode in range(modes):
        plus, minus = variants[2 * mode:2 * mode + 2]
        for prediction in (plus, minus):
            if ((
                float(prediction.pe_scale) != float(centre.pe_scale)
                or not all(a is b for a, b in zip(prediction.reflection_arrays, centre.reflection_arrays))
            ) if NATIVE_INITIALIZER else
                ((not allow_scale and float(prediction.pe_scale) != float(centre.pe_scale))
                 or not all(a is b for a, b in zip(prediction.reflection_arrays, centre.reflection_arrays)))):
                raise ValueError("A nuisance variant changed the fixed reflection field or PE scale")
        plus_mass, minus_mass = np.asarray(plus.base_mass), np.asarray(minus.base_mass)
        plus_time, minus_time = np.asarray(plus.base_time), np.asarray(minus.base_time)
        mass_derivative[:, :, mode] = (plus_mass - minus_mass) / (2 * field_step)
        valid = (np.isfinite(times) & np.isfinite(plus_time) & np.isfinite(minus_time) & (mass > 0))
        time_derivative[:, :, mode][valid] = (plus_time[valid] - minus_time[valid]) / (2 * field_step)
        unsupported_time |= np.any((mass > 0) & ~valid, axis=0)
    settings = event.settings
    terms, derivatives, flags = backend.evaluate(
        mass, times, np.ascontiguousarray(mass_derivative),
        np.ascontiguousarray(time_derivative), workspace.mass, workspace.time_moment, workspace.total, workspace.charge,
        np.ascontiguousarray(workspace.times), workspace.inverse_sigma, event.prompt_lower, event.prompt_upper,
        float(centre.pe_scale), settings.reflection_occupancy_mixture, settings.direct_support_pe, response, bounds,
        float(time_shift), field_step
    )
    reference_value = event.timing_nll(centre, time_shift=time_shift, expected_pe=expected_pe)
    centre_error = float(terms.sum() - reference_value)
    if abs(centre_error) > 2e-8:
        raise ValueError(f"Timing derivative and scalar likelihood disagree: {centre_error}")
    fallback = (flags > 1) | unsupported_time
    if np.any(fallback):
        # Preserve one independent likelihood sum per flagged PMT. Combining columns before differencing would change
        # cancellation and rounding.
        chosen = np.flatnonzero(fallback)
        variant_mass = np.stack([prediction.base_mass[:, chosen] for prediction in variants])
        variant_time = np.stack([prediction.base_time[:, chosen] for prediction in variants])
        scales = np.array([prediction.pe_scale for prediction in variants])
        shifts = np.full(len(variants), time_shift)
        for selected_index, channel in enumerate(chosen):
            selected = np.array([selected_index])
            values = event.timing_backend.evaluate(
                np.ascontiguousarray(variant_mass[:, :, selected]), np.ascontiguousarray(variant_time[:, :, selected]),
                workspace.mass[channel:channel + 1], workspace.time_moment[channel:channel + 1],
                workspace.total[channel:channel + 1], workspace.charge[channel:channel + 1],
                workspace.times[channel:channel + 1], workspace.inverse_sigma[channel:channel + 1], scales, shifts,
                event.prompt_lower, event.prompt_upper, settings.reflection_occupancy_mixture,
                settings.direct_support_pe, response[channel:channel + 1], bounds[channel:channel + 1]
            )
            derivatives[channel] = (values[::2] - values[1::2]) / (2 * field_step)
    if not NATIVE_INITIALIZER:
        normalization_gradient = None
        if allow_scale and np.any(~fallback):
            # The source kernel differentiated fixed-scale light above. Add the normalization derivative only on its
            # analytic columns; literal fallback columns already used each variant's full normalization.
            chosen = np.flatnonzero(~fallback)
            scale = float(centre.pe_scale)
            step = 1e-5 * max(scale, 1e-8)
            values = event.timing_backend.evaluate(
                np.ascontiguousarray(np.broadcast_to(mass[:, chosen], (2, len(mass), len(chosen)))),
                np.ascontiguousarray(np.broadcast_to(times[:, chosen], (2, len(times), len(chosen)))),
                workspace.mass[chosen], workspace.time_moment[chosen], workspace.total[chosen],
                workspace.charge[chosen], workspace.times[chosen], workspace.inverse_sigma[chosen],
                np.array([scale + step, scale - step]), np.full(2, time_shift), event.prompt_lower, event.prompt_upper,
                settings.reflection_occupancy_mixture, settings.direct_support_pe, response[chosen], bounds[chosen]
            )
            scale_score = float((values[0] - values[1]) / (2 * step))
            scale_jacobian = np.array([(variants[2 * i].pe_scale - variants[2 * i + 1].pe_scale) / (2 * field_step)
                                       for i in range(modes)])
            normalization_gradient = scale_score * scale_jacobian
    _, charge_score = event.charge_nll_with_score(np.maximum(np.asarray(expected_pe, dtype=np.float64), 1e-300))
    gradient = charge_jacobian.T @ np.asarray(charge_score) + derivatives.sum(axis=0)
    if ((not np.all(np.isfinite(gradient))) if NATIVE_INITIALIZER else (normalization_gradient is not None)):
        if NATIVE_INITIALIZER:
            raise ValueError("Nonfinite source likelihood gradient")
        else:
            gradient += normalization_gradient
    if not NATIVE_INITIALIZER:
        if not np.all(np.isfinite(gradient)):
            raise ValueError("Nonfinite source likelihood gradient")
    detail = dict(
        status="analytic_integer_count_timing_operator_with_literal_source_jacobians", source_field_step=field_step,
        timing_centre_nll_error=centre_error, receiver_columns=len(flags), analytic_columns=int((flags == 1).sum()),
        masked_columns=int((flags == 0).sum()), fallback_columns=int(fallback.sum()),
        fallback_flag_histogram={str(k): int(np.sum(flags == k))
                                 for k in np.unique(flags)}, unsupported_time_columns=int(unsupported_time.sum()),
        geometry_gradient_used=False
    )
    return gradient, detail
