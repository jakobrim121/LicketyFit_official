"""Native evaluation of the existing fixed-scale selected-digit likelihood.

Positive channels use one charge-weighted generating polynomial. Empty channels retain the count-dependent timestamp
selection. Physical tables, count cutoffs, time gates, and amplitude integration are unchanged.
"""

import ctypes
import numpy as np
from ..physics.secondary_electrons.electron_backend import pointer

def kernel(compiler):
    integer, address, real = ctypes.c_int, ctypes.c_void_p, ctypes.c_double
    function = compiler.function(
        "selected_fixed.cpp",
        [integer] * 3 + [ctypes.c_int64] * 2 + [address] * 13 + [real] * 5 + [integer] * 2 + [address] * 6,
        symbol="lf_selected_fixed"
    )
    function.positive_polynomial = compiler.function(
        "selected_fixed.cpp", [integer] * 3 + [address] * 9 + [real] * 4 + [integer] + [address] * 2,
        symbol="lf_selected_positive_polynomial"
    )
    return function

def evaluate(basis, amplitudes, probability=None):
    if not hasattr(basis.event, "fixed_light_scale"):
        raise ValueError("Native selected readout requires fixed light scale")
    if not isinstance(basis.gate_cache, tuple):
        from .selected_window_cache import prepare_fixed_windows, source_span

        basis.gate_cache = prepare_fixed_windows(
            basis.offsets, basis.packed, basis.event.charge, basis.event.times,
            basis.relocation[1] * np.sqrt(2 * np.pi), basis.event.prompt_lower, basis.event.prompt_upper,
            basis.tables[0], basis.tables[3]
        )
        bound = source_span(basis.offsets, basis.packed)
        basis.selected_span_bound = (bound if bound <= basis.event.digitizer_integration_window_ns + 1e-5 else -1.0)
    a = np.ascontiguousarray(amplitudes, dtype=float)
    post = (None if probability is None else np.ascontiguousarray(probability, dtype=float))
    gradient = (
        None if post is None else dict(
            packed=np.zeros((6, basis.packed.shape[1])), totals=np.zeros((2, basis.na)), reflected=np.zeros_like(
                basis.reflected
            ), raw_charge=np.zeros_like(basis.raw_charge), delta=np.zeros_like(basis.delta)
        )
    )
    times = None if post is None else np.zeros(basis.packed.shape[1])
    out, span = np.empty(len(a)), np.zeros(1)
    settings, event = basis.event.settings, basis.event
    arrays = (
        basis.offsets, basis.packed, basis.response, basis.charge_bounds, event.charge, basis.reflected, basis.totals,
        *basis.gate_cache, np.ascontiguousarray(basis.tables[0][:, -1])
    )

    def literal(values, weights, selection):
        result = np.empty(len(values))
        outputs = ((None, None, None, None) if gradient is None else
                   tuple(pointer(v) for v in (gradient["packed"], times, gradient["totals"], gradient["reflected"])))
        status = event.fixed_selected_kernel(
            len(values), basis.na, basis.response.shape[1] - 1, basis.packed.shape[1], basis.gate_cache[0].shape[1],
            pointer(values), None if weights is None else pointer(weights), *map(pointer, arrays), basis.norm,
            event.prompt_lower, event.prompt_upper - event.prompt_lower, settings.direct_support_pe,
            basis.selected_span_bound, int(settings.reflection_occupancy_mixture), selection, pointer(result), *outputs,
            pointer(span)
        )
        if status:
            raise ValueError(f"Native selected readout failed: {status}")
        return result

    polynomial = post is None and len(a) > 1 and hasattr(basis, "kernels")
    if polynomial:
        if not basis.polynomial_ready:
            original = basis.totals
            basis.totals = original.copy()
            basis.totals[4] = event.charge > 0
            try:
                basis.prepare_polynomial()
            finally:
                basis.totals = original
        flags = np.zeros(len(a), np.int64)
        inputs = (
            a, event.charge, basis.full_degree, basis.electron_degree, basis.charge_coefficients,
            basis.time_coefficients, basis.maximum_density, basis.totals, basis.reflected
        )
        # The native entry has nine input arrays, followed by four real scales.
        status = event.fixed_selected_kernel.positive_polynomial(
            len(a), basis.na, basis.degree, *map(pointer, inputs), basis.norm, event.prompt_upper - event.prompt_lower,
            settings.direct_support_pe, basis.maximum_polynomial_amplitude, int(settings.reflection_occupancy_mixture),
            pointer(out), pointer(flags)
        )
        if status:
            raise ValueError(f"Selected polynomial failed: {status}")
        if np.any(flags):
            # Recompute all positive columns for flagged amplitudes using the same literal law, rather than relaxing a
            # density error bound.
            out[flags != 0] = literal(np.ascontiguousarray(a[flags != 0]), None, 2)
        out += literal(a, None, 1)
    else:
        out = literal(a, post, 0)
        status = 0
    if status or not np.isfinite(out).all():
        raise ValueError(f"Native selected readout failed: {status}")
    if post is not None and not all(np.isfinite(g).all() for g in (*gradient.values(), times)):
        raise ValueError("Nonfinite native selected derivative")
    if span[0] > event.digitizer_integration_window_ns + 1e-5:
        event.selection_checks["invalid_source_span"] += 1
        raise ValueError(f"Optical source span {span[0]} ns exceeds the digit integration group")
    event.selection_checks["evaluations"] += len(a)
    event.selection_checks["maximum_valid_source_span_ns"] = max(
        event.selection_checks["maximum_valid_source_span_ns"], float(span[0])
    )
    return out if post is None else (gradient, times, out)
