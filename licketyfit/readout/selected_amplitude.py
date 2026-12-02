"""WCTE's selected digit likelihood with fixed or event-mean light normalization.

For a latent photon count n, a source with mass m and later mass r is first with probability ((r+m)/M)**n - (r/M)**n,
where M is total photon mass. An observed digit contributes its joint charge/time density. An empty channel also permits
a positive digit outside the timestamp window. All sources must fit inside one charge integration group; the event
supplies its allowed span with a 40 ns fallback. The bundled WCTE profile supplies 144 ns.

With event-mean normalization, s solves E[selected charge] = observed selected
charge. Its reverse pass uses dL/dz = partial_z L - (L_s/Q_s) partial_z Q.
With a fixed light scale, s is constant and that normalization term is zero.
"""

from licketyfit import NATIVE_INITIALIZER

import math
import numpy as np
from numba import njit
from .amplitude import AmplitudeLikelihood
from .selected_tables import cached_charge_window_tables
from .selected_counts import (
    density_derivative as density_derivative,
    high_window as high_window,
    make_count_kernels,
    window as window,
)

count_moments, reverse = make_count_kernels()

@njit(cache=True)
def mean_selected(scale, totals, limits, moments):
    value, slope = 0.0, 0.0
    for c in range(len(totals)):
        mu = scale * totals[c]
        p = math.exp(-mu)
        for n in range(1, limits[c] + 1):
            p *= mu / n
            term = p * moments[1, c, n]
            value += term
            slope += term * (n / scale - totals[c])
    return value, slope

@njit(cache=True)
def poisson_upper_tail(mu, limit):
    """Positive upper-tail recurrence for the existing finite count cutoff."""
    if mu <= 0.0:
        return 0.0
    if mu > limit + 16.0 * math.sqrt(mu + 1.0) + 40.0:
        return 1.0
    term = math.exp(-mu + limit * math.log(mu) - math.lgamma(limit + 1.0))
    result = 0.0
    stop = int(max(mu, limit) + 16.0 * math.sqrt(mu + 1.0) + 100.0)
    for n in range(limit + 1, stop + 1):
        term *= mu / n
        result += term
        if n > mu and term <= max(result * 1e-16, 1e-320):
            break
    return min(result, 1.0)

@njit(cache=True)
def conditional(
    scale, amplitude, totals, limits, moments, observed, response, direct, reflected, width, support, occupancy
):
    """Return NLL, its scale derivative, and local coefficients for reverse."""
    value, slope = 0.0, 0.0
    coefficients = np.zeros((4, len(totals)))
    gate_gradient = np.zeros((2, len(totals)))
    for c in range(len(totals)):
        mu = scale * totals[c]
        p = math.exp(-mu)
        sums, derivatives = np.zeros(3), np.zeros(3)
        for n in range(1, limits[c] + 1):
            p *= mu / n
            # Selection probability, charge-weighted gate, and joint density. A tuple avoids allocating a new NumPy
            # array for every count.
            terms = ((
                np.array([moments[0, c, n], response[c, n] * moments[2, c, n], response[c, n] * moments[3, c, n]])
            ) if NATIVE_INITIALIZER else
                     ((moments[0, c, n], response[c, n] * moments[2, c, n], response[c, n] * moments[3, c, n])))
            if NATIVE_INITIALIZER:
                sums += p * terms
                derivatives += p * (n / scale - totals[c]) * terms
            else:
                for k in range(3):
                    sums[k] += p * terms[k]
                    derivatives[k] += p * (n / scale - totals[c]) * terms[k]
        if observed[c] <= 0:
            # P(empty) = P(N=0) + P(N>cutoff) + sum_n P(n) P(not selected|n).
            # All terms are nonnegative; the original 1-P(selected) loses
            # every significant bit when the empty probability is tiny.
            probability = math.exp(-mu) + poisson_upper_tail(mu, limits[c])
            poisson = math.exp(-mu)
            for n in range(1, limits[c] + 1):
                poisson *= mu / n
                probability += poisson * moments[4, c, n]
            probability = max(probability, 1e-300)
            value -= math.log(probability)
            slope += derivatives[0] / probability
            coefficients[0, c] = 1.0 / probability
        else:
            base = direct[0, c] + amplitude * direct[1, c]
            wall = reflected[0, c] + amplitude * reflected[1, c]
            complement = (support / (scale * base + support) * math.exp(-scale * wall) if occupancy else 0.0)
            trust = 1.0 - complement
            probability = max(trust * sums[2] + complement * sums[1] / width, 1e-300)
            value -= math.log(probability)
            coefficients[2, c] = -complement / (width * probability)
            coefficients[3, c] = -trust / probability
            dtrust = -(sums[2] - sums[1] / width) / probability
            gate_gradient[0, c] = dtrust * complement / (scale * base + support)
            gate_gradient[1, c] = dtrust * complement
            slope += (coefficients[2, c] * derivatives[1] + coefficients[3, c] * derivatives[2])
            slope += gate_gradient[0, c] * base + gate_gradient[1, c] * wall
    return value, slope, coefficients, gate_gradient

class SelectedLikelihood:
    """Common selected-digit score, normalization, and reverse derivatives."""
    def initialize_selected(self):
        self.tables = cached_charge_window_tables(self.event.settings)
        self.norm = float(
            getattr(self.event, "fixed_light_scale",
                    self.event.charge.sum() / max(self.raw_charge.sum(), 1e-30))
        )
        self.selected_cache = {}
        if not NATIVE_INITIALIZER:
            self.native_cache = {}
        self.gate_cache = None
        self.uncached_amplitude_calls = 0

    def prepare_window_cache(self):
        from .selected_window_cache import (prepare_windows, count_moments_cached, reverse_cached)

        self.cached_count_moments = count_moments_cached
        self.cached_reverse = reverse_cached
        self.gate_cache = ((
            prepare_windows(
                self.offsets, self.packed, self.event.charge, self.event.times, self.relocation[1] *
                np.sqrt(2 * np.pi), self.event.prompt_lower, self.event.prompt_upper, *self.tables
            )
        ) if NATIVE_INITIALIZER else (
            prepare_windows(
                self.offsets, self.packed, self.event.charge, self.event.times, self.relocation[1] *
                np.sqrt(2 * np.pi), self.event.prompt_lower, self.event.prompt_upper, *self.tables,
                fixed_scale=hasattr(self.event, "fixed_selected_kernel")
            )
        ))

    if not NATIVE_INITIALIZER:

        def count_moments(self, amplitude, scale):
            event = self.event
            arguments = (
                amplitude, self.offsets, self.packed, event.charge, self.charge_bounds, scale, event.prompt_lower,
                event.prompt_upper, *self.tables
            )
            if self.gate_cache is None:
                return count_moments(*arguments)
            return self.cached_count_moments(*arguments, self.gate_cache)

    def one(self, amplitude):
        if not NATIVE_INITIALIZER:
            if hasattr(self.event, "fixed_selected_kernel"):
                return (float(self.nll_many([amplitude])[0]), self.norm, None, None, None, None, 0.0)
        if amplitude in self.selected_cache:
            return self.selected_cache[amplitude]
        event = self.event
        scale = self.norm
        self.uncached_amplitude_calls += 1
        if self.gate_cache is None and self.uncached_amplitude_calls > 1:
            self.prepare_window_cache()
        if NATIVE_INITIALIZER:
            if self.gate_cache is None:
                totals, limits, moments, span = count_moments(
                    amplitude, self.offsets, self.packed, event.charge, self.charge_bounds, scale, event.prompt_lower,
                    event.prompt_upper, *self.tables
                )
            else:
                totals, limits, moments, span = self.cached_count_moments(
                    amplitude, self.offsets, self.packed, event.charge, self.charge_bounds, scale, event.prompt_lower,
                    event.prompt_upper, *self.tables, self.gate_cache
                )
        else:
            totals, limits, moments, span = self.count_moments(amplitude, scale)
            upper_scale = 1.25 * scale
        integration_ns = float(getattr(event, "digitizer_integration_window_ns", 40.0))
        if span > integration_ns + 1e-5:
            event.selection_checks["invalid_source_span"] += 1
            raise ValueError(f"Optical source span {span:.6g} ns exceeds the {integration_ns:g} ns digit group")
        target = float(event.charge.sum())
        fixed_scale = hasattr(event, "fixed_light_scale")
        for _ in range(1 if fixed_scale else 20):
            if not NATIVE_INITIALIZER:
                if scale > upper_scale:
                    totals, limits, moments, span = self.count_moments(amplitude, scale)
                    upper_scale = 1.25 * scale
                    checks = event.selection_checks
                    checks["count_bound_rebuilds"] = (checks.get("count_bound_rebuilds", 0) + 1)
            mean, slope = mean_selected(scale, totals, limits, moments)
            if fixed_scale or abs(mean - target) < 1e-8:
                break
            if slope <= 0:
                break
            scale = max(0.2 * scale, scale - (mean - target) / slope)
        if not fixed_scale and abs(mean - target) > 1e-5:
            event.selection_checks["invalid_normalization"] += 1
            raise ValueError("Selected charge normalization did not converge")
        value, ds, coefficients, gate = conditional(
            scale, amplitude, totals, limits, moments, event.charge, self.response, self.totals[2:4], self.reflected,
            event.prompt_upper - event.prompt_lower, event.settings.direct_support_pe,
            event.settings.reflection_occupancy_mixture
        )
        checks = event.selection_checks
        checks["evaluations"] += 1
        checks["maximum_valid_source_span_ns"] = max(checks["maximum_valid_source_span_ns"], float(span))
        checks["maximum_valid_charge_mean_error_pe"] = max(
            checks["maximum_valid_charge_mean_error_pe"], abs(mean - target)
        )
        result = (value, scale, totals, limits, coefficients, gate, 0.0 if fixed_scale else -ds / slope)
        self.selected_cache[amplitude] = result
        while len(self.selected_cache) > 256:
            self.selected_cache.pop(next(iter(self.selected_cache)))
        return result

    def nll_many(self, amplitudes):
        if not NATIVE_INITIALIZER:
            if hasattr(self.event, "fixed_selected_kernel"):
                from .selected_fixed import evaluate

                # An optical hypothesis is immutable. Integration and its reverse check often ask for the same
                # brightness nodes; reuse that batch without changing the literal/polynomial evaluation path.
                key = tuple(map(float, amplitudes))
                if key not in self.native_cache:
                    self.native_cache[key] = evaluate(self, amplitudes)
                return self.native_cache[key].copy()
        return np.array([self.one(float(a))[0] for a in amplitudes])

    def pullback(self):
        # Score and reverse use the same complete amplitude measure.
        amplitudes, probability = self.quadrature
        if not NATIVE_INITIALIZER:
            self.reverse_summary = dict(full_nodes=len(amplitudes), reverse_nodes=len(amplitudes))
            if hasattr(self.event, "fixed_selected_kernel"):
                from .selected_fixed import evaluate

                return evaluate(self, amplitudes, probability)
        gradient = dict(
            packed=np.zeros((6, self.packed.shape[1])), totals=np.zeros((2, self.na)),
            reflected=np.zeros_like(self.reflected), raw_charge=np.zeros_like(self.raw_charge),
            delta=np.zeros_like(self.delta)
        )
        times = np.zeros(self.packed.shape[1])
        values = []
        for amplitude, weight in zip(amplitudes, probability):
            value, scale, totals, limits, coefficients, gate, normalization = self.one(float(amplitude))
            values.append(value)
            if self.gate_cache is None:
                reverse(
                    scale, amplitude, weight, self.offsets, self.packed, self.event.charge, self.event.times,
                    self.relocation[1] * np.sqrt(2 * np.pi), totals, limits, self.response, self.event.prompt_lower,
                    self.event.prompt_upper, *self.tables, coefficients, normalization, gradient["packed"], times
                )
            else:
                self.cached_reverse(
                    scale, amplitude, weight, self.offsets, self.packed, self.event.charge, self.event.times,
                    self.relocation[1] * np.sqrt(2 * np.pi), totals, limits, self.response, self.event.prompt_lower,
                    self.event.prompt_upper, *self.tables, coefficients, normalization, gradient["packed"], times,
                    self.gate_cache
                )
            gradient["totals"] += (weight * scale * np.array([gate[0], amplitude * gate[0]]))
            gradient["reflected"] += (weight * scale * np.array([gate[1], amplitude * gate[1]]))
        return gradient, times, np.asarray(values)

class SelectedAmplitude(SelectedLikelihood, AmplitudeLikelihood):
    """Apply the common readout law to fixed plus amplitude-scaled light."""
    def __init__(self, light, kernels):
        if NATIVE_INITIALIZER:
            AmplitudeLikelihood.__init__(self, light, kernels, threshold=0.0)
        else:
            AmplitudeLikelihood.__init__(self, light, kernels, threshold=1e-16)
        self.initialize_selected()
        self.light.norm = self.norm
