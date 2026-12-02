"""One fixed pose and range, with detector-selected Fermi–Eyges bend coordinates.

Global track changes construct a new instance. This owns the straight indirect-light reference, zero-bend electron
field, receiver support and small event-local caches. Every accepted bend is evaluated with the nonlinear path. The
Gaussian bend prior belongs to ``posterior.py``, outside the data NLL.
"""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from ..trajectory.curved_path import PhysicalDomainError
from ..optics.component_mixture import (MolecularReference, ZeroBendLight, combine_light, match_electron_sources)
from ..physics.secondary_electrons.electron_cells import constrain_cells, requires_boundary_difference
from ..physics.cherenkov.primary_spectrum import shift_spectral_sources
from ..physics.cherenkov.source_normalization import normalize_sources
from ..optics.source_variations import LocalFields, response_variations
from ..readout.source_gradient import field_gradient
from ..readout.source_gradient import source_nll_gradient
from .finite_difference import feasible_difference
from .search_metric import source_mean_time

def remember(cache, key, value, maximum, *, preserve_zero=False):
    """Bound insertion-ordered caches, retaining the zero reference if asked."""
    if len(cache) >= maximum:
        for previous in cache:
            if not preserve_zero or any(previous):
                del cache[previous]
                break
    cache[key] = value
    return value

def shifted_primary(path, mode, step):
    changed = dict(path)
    changed["primary_spectrum"] = shift_spectral_sources(path["primary_spectrum"], mode, step)
    return changed

class CurvedObjective:
    def __init__(
        self, track, fixed, reference, cells, primary, electrons, path_factory, boundary, neighbors, event,
        derivative_backend, *, pe_scale, charge_floor_pe=1e-4, event_mean=False
    ):
        self.track, self.fixed, self.reference = track, fixed, reference
        self.cells, self.electrons = cells, electrons
        self.paths, self.boundary, self.event = path_factory, boundary, event
        self.derivative_backend = derivative_backend
        self.pe_scale, self.charge_floor = float(pe_scale), float(charge_floor_pe)
        self.event_total_pe = float(np.sum(event.charge)) if event_mean else None
        self.active = reference.active if isinstance(reference, MolecularReference) else reference.arrivals.active
        self.n_modes = 2 * path_factory.modes
        self.predictions, self.electron_cache, self.charge_nll_cache = {}, {}, {}
        self.electron_nodes = {}
        self.response_caches = {purpose: {} for purpose in ("fisher", "analytic", "full", "boundary")}
        self.zero_path = self.paths.path(fixed, np.zeros(self.n_modes), boundary)

        # Observed and reference-primary PMTs already belong to the support. Only the remaining PMTs need an extra
        # zero-curve support evaluation.
        support = (event.charge > 0.0) | (reference.primary_charge > 0.0)
        unknown = ~support
        if np.any(unknown):
            field = primary.selected(unknown).evaluate(fixed, self.zero_path, support_only=True)
            support[unknown] = field.charge > 0.0
        self.primary_indices = neighbors.expand(support)
        self.primary = primary.selected(self.primary_indices)
        self.timed_primary = primary.selected(self.active)
        self.timed_electrons = electrons.selected(self.active)

        if not isinstance(reference, MolecularReference):
            zero = np.zeros(self.n_modes)
            charge, mass, time, _ = self.electron_prediction(zero, self.zero_path)
            self.zero = ZeroBendLight(reference.primary_charge, charge, mass, time)
        # Do not cache the straight primary as the zero-bend final prediction: the retained model uses absolute
        # wavelength-resolved curved light.

    def path(self, coefficients, *, derivatives=False):
        return self.paths.path(self.fixed, coefficients, self.boundary, derivatives=derivatives)

    def electron_prediction(self, coefficients, path):
        key = tuple(np.round(coefficients, 10))
        if key not in self.electron_cache:
            value = self.electrons.curved(self.track, self.cells, path, self.boundary, self.active)
            if self.electrons.backend is not None and self.electrons.backend.native_sources:
                remember(self.electron_nodes, key, self.electrons.last_source_rows[1], 4)
            remember(self.electron_cache, key, value, 128, preserve_zero=True)
        return self.electron_cache[key]

    def direct(self, path):
        """Restore primary outputs to all-PMT order; retain spectral sources."""
        field = self.primary.evaluate(self.fixed, path)
        size = len(self.event.charge)
        selected = self.primary_indices
        charge, time = np.zeros(size), np.full(size, np.nan)
        derivative = np.zeros((size, field.charge_derivative.shape[1]))
        time_derivative = np.zeros_like(derivative)
        charge[selected], time[selected] = field.charge, field.time
        derivative[selected], time_derivative[selected] = (field.charge_derivative, field.time_derivative)
        path["primary_spectrum"] = dict(
            mu=field.spectral_charge, time_ns=field.spectral_time, mu_jacobian=field.spectral_charge_derivative,
            time_jacobian=field.spectral_time_derivative
        )
        return charge, time, derivative, time_derivative

    def assemble(self, primary, primary_time, path, electrons, sources, source_times):
        return combine_light(
            self.reference, self.zero, primary, primary_time, path, electron_charge=electrons,
            electron_source_charge=sources, electron_source_time=source_times, scale=self.pe_scale,
            charge_floor_pe=self.charge_floor, primary_receiver_indices=self.primary_indices,
            spectral_sources=path["primary_spectrum"], event_total_pe=self.event_total_pe
        )

    def prediction(self, coefficients):
        u = np.asarray(coefficients, dtype=np.float64).reshape(self.n_modes)
        # Preserve the supplied cache's ten-decimal bend keys. No physical prediction is otherwise rounded, and full
        # global coordinates remain exact.
        key = tuple(np.round(u, 10))
        if key not in self.predictions:
            path = self.path(u)
            primary, primary_time, _, _ = self.direct(path)
            electron, mass, time, _ = self.electron_prediction(u, path)
            value = self.assemble(primary, primary_time, path, electron, mass, time)
            remember(self.predictions, key, value, 16, preserve_zero=True)
        return self.predictions[key]

    def data_nll(self, coefficients, *, t0=0.0):
        prediction = self.prediction(coefficients)
        key = tuple(np.round(coefficients, 10))
        if key not in self.charge_nll_cache:
            remember(self.charge_nll_cache, key, self.event.charge_nll(prediction.expected_pe), 64, preserve_zero=True)
        return self.charge_nll_cache[key] + self.event.timing_nll(
            prediction.arrivals, time_shift=t0, expected_pe=prediction.expected_pe
        )

    def timing_mean(self, coefficients):
        """The supplied inexpensive timing metric on timestamped PMTs only.

        This mean guides search steps; it is not the first-photon likelihood. It retains the aggregate primary time
        instead of expanding wavelength sources. Accepted proposals always use the complete prediction.
        """
        path = self.path(coefficients)
        primary = self.timed_primary.evaluate(self.fixed, path)
        direct = np.maximum(
            self.reference.primary_charge[self.active] + (primary.charge - self.zero.primary_charge[self.active]), 0.0
        )
        mass = self.reference.arrivals.base_mass.copy().astype(np.float64)
        time = self.reference.arrivals.base_time.copy().astype(np.float64)
        mass[0], time[0] = direct, np.where(direct > 0.0, primary.time, np.inf)
        key = tuple(np.round(coefficients, 10))
        cached = self.electron_cache.get(key)
        if cached is None:
            selected = np.arange(len(self.active), dtype=np.int32)
            charge, sources, source_time, _ = self.timed_electrons.curved(
                self.track, self.cells, path, self.boundary, selected
            )
        else:
            full_charge, sources, source_time, _ = cached
            charge = full_charge[self.active]
        stop = 1 + len(self.zero.electron_source_charge)
        target = (self.reference.electron_charge[self.active] + charge - self.zero.electron_charge[self.active])
        mass[1:stop], time[1:stop] = match_electron_sources(
            mass[1:stop], time[1:stop], self.zero.electron_source_charge, self.zero.electron_source_time, sources,
            source_time, target
        )
        return source_mean_time(mass, time)

    def local_fields(self, coefficients):
        path = self.path(coefficients, derivatives=True)
        primary, primary_time, derivative, time_derivative = self.direct(path)
        electron, _, _, cells = self.electron_prediction(coefficients, path)
        _, electron_derivative = self.electrons.gradient(self.track, cells, path, self.active)
        mass, times, mass_derivative, source_time_derivative = self.electrons.gradient(
            self.track, cells, path, self.active, resolved=True
        )
        mass, mass_derivative = normalize_sources(
            mass, electron[self.active], source_derivative=mass_derivative,
            total_derivative=electron_derivative[self.active]
        )
        absent = mass <= 0.0
        times = np.where(absent, np.inf, times)
        source_time_derivative = np.array(source_time_derivative, copy=True)
        source_time_derivative[absent, :] = 0.0
        return LocalFields(
            primary, primary_time, derivative, time_derivative, electron, electron_derivative, mass, times,
            mass_derivative, source_time_derivative, path
        )

    def boundary_response(self, coefficients, time_shift, step=2e-4):
        """Differentiate the complete likelihood when the water exit moves."""
        key = (coefficients.tobytes(), float(time_shift), float(step))
        cache = self.response_caches["boundary"]
        if key in cache:
            return cache[key]
        centre = self.prediction(coefficients)
        value = self.data_nll(coefficients, t0=time_shift)
        state = np.r_[value, centre.expected_pe]
        gradient, jacobian = np.empty(self.n_modes), np.empty((len(centre.expected_pe), self.n_modes))
        stencils = []
        for mode in range(self.n_modes):

            def evaluate(delta):
                trial = coefficients.copy()
                trial[mode] += delta
                try:
                    predicted = self.prediction(trial)
                    nll = self.data_nll(trial, t0=time_shift)
                    return (np.r_[nll, predicted.expected_pe] if np.isfinite(nll) else None)
                except (PhysicalDomainError, ValueError, FloatingPointError):
                    return None

            derivative, stencil = feasible_difference(evaluate, state, step)
            gradient[mode], jacobian[:, mode] = derivative[0], derivative[1:]
            stencils.append(stencil)
        self.boundary_stencils = stencils
        return remember(cache, key, (centre.expected_pe, jacobian, value, gradient, centre), 4)

    def response(self, coefficients, *, purpose, t0=0.0, likelihood_fd_step=1e-5, evaluate_centre_nll=False):
        """Assemble only the local response needed by the selected search step.

        Fisher scaling needs charge means/Jacobians. Analytic nuisance search also needs source variants; full polishing
        evaluates their timing NLLs. A moving water boundary instead uses complete feasible track differences, since its
        changing support has no interior derivative.
        """
        u = np.asarray(coefficients, dtype=np.float64).reshape(self.n_modes)
        path = self.path(u)
        visible = constrain_cells(self.cells, path, self.boundary, self.track.energy_at_distance)
        if requires_boundary_difference(path, self.cells, visible):
            if purpose == "analytic":
                return None
            result = self.boundary_response(u, t0)
            return result if purpose == "full" else (result[0], result[1], result[4])
        step = float(likelihood_fd_step)
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError("Optical response step must be positive and finite")
        key = (u.tobytes(), float(t0), step, bool(evaluate_centre_nll))
        cache = self.response_caches[purpose]
        if key in cache:
            return cache[key]
        fields = self.local_fields(u)
        centre = fields.centre(self.assemble)
        centre_nll = (
            self.event.joint_nll(centre.expected_pe, centre.arrivals, time_shift=t0)
            if purpose == "full" and evaluate_centre_nll else float("nan")
        )
        mean, jacobian, centre, variants = response_variations(
            fields, self.assemble, shifted_primary, step=step, retain_variants=purpose != "fisher", centre=centre
        )
        if (purpose == "fisher"):
            result = mean, jacobian, centre
        else:
            if (purpose == "analytic"):
                result = mean, jacobian, centre, variants
            else:
                if (getattr(self, "fast_full_gradient", False)):
                    gradient, _ = ((
                        source_nll_gradient(
                            self.event, mean, jacobian, centre.arrivals, [p.arrivals for p in variants], t0,
                            self.derivative_backend, field_step=step
                        )
                    ) if NATIVE_INITIALIZER else (
                        source_nll_gradient(
                            self.event, mean, jacobian, centre.arrivals, [p.arrivals for p in variants], t0,
                            self.derivative_backend, field_step=step, allow_scale=self.event_total_pe is not None
                        )
                    ))
                else:
                    gradient = field_gradient(
                        self.event, mean, jacobian, [p.arrivals for p in variants], t0, field_step=step,
                        centre=centre.arrivals
                    )
                result = (mean, jacobian, float(centre_nll), np.ascontiguousarray(gradient), centre)
        return remember(cache, key, result, 4)

    def charge_response_for_native_fisher(self, coefficients, **options):
        return self.response(coefficients, purpose="fisher", **options)

    def charge_time_response_and_gradient(self, coefficients, **options):
        return self.response(coefficients, purpose="full", **options)

    def nuisance_gradient(self, state):
        """Clock by feasible differences, bend likelihood by source derivatives."""
        pack = self.response(state[7:], purpose="analytic", t0=state[6])
        if pack is None:
            from .curved_search import clock_bend_gradient

            return clock_bend_gradient(self, state)
        mean, jacobian, centre, variants = pack
        if self.event_total_pe is not None or getattr(self.event, "requires_all_source_channels", False):
            # Selected digits use their own joint charge/time reverse pass through the common joint response. Other
            # event-mean responses retain literal field differences.
            gradient = field_gradient(
                self.event, mean, jacobian, [p.arrivals for p in variants], state[6], centre=centre.arrivals
            )
            detail = dict(
                status="event_mean_selected_reverse_gradient", source_field_step=1e-5, absolute_light_used=False
            )
        else:
            gradient, detail = source_nll_gradient(
                self.event, mean, jacobian, centre.arrivals, [p.arrivals for p in variants], state[6],
                self.derivative_backend
            )
        prior = 0.5 * float(state[7:] @ state[7:])
        value = self.data_nll(state[7:], t0=state[6]) + prior

        def clock(delta):
            shifted = self.data_nll(state[7:], t0=state[6] + delta) + prior
            return (np.array([shifted]) if np.isfinite(shifted) and shifted < 1e29 else None)

        derivative, stencil = feasible_difference(clock, np.array([value]), 0.00025)
        return np.r_[derivative[0], gradient + state[7:]], dict(clock_stencil=stencil, **detail)
