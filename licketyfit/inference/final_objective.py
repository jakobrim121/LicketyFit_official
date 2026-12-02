"""The complete 38-coordinate posterior for one event.

Coordinates are vertex (3), direction chart (2), range, clock, bends (24), energy-loss fluctuation, azimuth (2), polar
brightness, birth position, angular spread, and subthreshold brightness. Electron amplitude is integrated out. No
simulated truth enters this object.
"""

from licketyfit import NATIVE_INITIALIZER

from types import SimpleNamespace
from copy import copy
import numpy as np
from scipy.special import digamma
from ..physics.energy_loss.energy_fluctuations import prior as loss_prior
from ..optics.physical_light import PhysicalLight
from ..readout.amplitude import AmplitudeLikelihood
from ..readout.amplitude_integral import evaluate, parameters
from ..readout.amplitude_pullback import pullback, time_pullback
from ..readout.arrival_moments import moments, inputs, mean_derivative
from .curved_evaluator import CurvedEvaluator
from .optical_adjoint import adjoint, optical_difference, contract, direct_rows
from .source_derivatives import derivatives as source_derivatives
from .bending_derivatives import derivatives as bending_derivatives

SCALES = np.r_[np.full(3, 50.0), 0.02, 0.02, 40.0, 0.5, np.ones(31)]

class FinalObjective:
    def __init__(self, fitter, event, chart, *, angular_order=2, literal=False, timing_bins=None, background=None):
        self.fitter, self.event, self.chart = fitter, event, chart
        if not NATIVE_INITIALIZER:
            self.background = background
        self.statistics, self.fields = fitter.source_statistics, fitter.source_fields
        self.wall, self.kernels = fitter.curved_reflection, fitter.amplitude_kernels
        direction = chart.direction(0.0, 0.0)
        self.anchor = np.eye(3)[np.argmin(abs(direction))]
        if not NATIVE_INITIALIZER:
            if (
                not literal and timing_bins is None and fitter.profile.name == "WCTE"
                and getattr(event, "requires_all_source_channels", False)
            ):
                timing_bins = getattr(fitter, "response_timing_bins", None)
        self.literal, self.timing_bins = literal, timing_bins
        self.source_response = fitter.source_response_type(self.statistics)
        # A shared source table must not select another detector's boundary rule.
        if ((self.statistics.fast_iwcd and not literal and angular_order == 2) if NATIVE_INITIALIZER else
            (fitter.profile.name == "IWCD" and self.statistics.fast_iwcd and not literal and angular_order == 2)):
            angular_order = None
        if not NATIVE_INITIALIZER:
            optics = fitter.optics
            cells = getattr(fitter, "electron_primary_cells", 4)
            if fitter.profile.name == "WCTE" and cells != 4:
                # This diagnostic changes only final WCTE electron quadrature. The initializer and IWCD retain their
                # original optical services.
                optics = copy(optics)
                optics.electron_primary_cells = cells
        self.evaluator = CurvedEvaluator((fitter.optics if NATIVE_INITIALIZER else optics), event, chart,
                                         fitter.derivatives, source_statistics=self.statistics,
                                         angular_order=angular_order, modes_per_plane=12,
                                         time_limits=fitter.time_limits)
        if not NATIVE_INITIALIZER:
            if background is not None:
                self.evaluator = self.evaluator.probe(background.model.molecular)
        self.evaluator.molecular_reference_only = fitter.profile.name == "IWCD"
        self.cache = {}
        self.invalid = []
        self.calls = 0

    def light(self, state, *, molecular=None, source_parameters=None, pack_electron_timing=True):
        z = np.asarray(state)
        if (z.shape != (38, ) or not np.isfinite(z).all() or z[5] <= 5.0 or abs(z[31]) > 4.0):
            raise ValueError("Final state outside the physical parameter domain")
        evaluator = (self.evaluator if molecular is None else self.evaluator.probe(molecular))
        model = evaluator.model(z[:7], float(z[31]))
        if model is None:
            raise ValueError(self.evaluator.last_model_build_error or "Invalid global track geometry")
        if NATIVE_INITIALIZER:
            return PhysicalLight(
                model, z[7:31], z[31], z[32:34], z[[35, 36, 34, 37]], self.anchor, self.fields, self.wall, t0=z[6],
                literal=self.literal, electron_timing_bins=self.timing_bins, primary_timing_bins=self.timing_bins,
                source_parameters=source_parameters, pack_electron_timing=pack_electron_timing
            )
        else:
            return PhysicalLight(
                model, z[7:31], z[31], z[32:34], z[[35, 36, 34, 37]], self.anchor, self.fields, self.wall, t0=z[6],
                literal=self.literal, electron_timing_bins=self.timing_bins, primary_timing_bins=self.timing_bins,
                source_parameters=source_parameters, pack_electron_timing=pack_electron_timing,
                background=self.background
            )

    def amplitude_prior(self, state, source_parameters=None):
        # The physical model already solved this exact range after its range/energy round trip. Avoid repeating the same
        # closure one ULP away solely to construct the amplitude prior.
        material = self.fitter.optics.material
        mean_range = float(material.energy_to_range_mm(material.range_mm_to_energy(float(state[5]))))
        law = self.statistics.amplitude_law(mean_range, float(state[31]), source_parameters)
        values = np.asarray(parameters(law))
        return law, values, float(law["mean"] / law["reference_mean"])

    def calculate(self, state, *, order=32):
        key = (tuple(state), order)
        if key in self.cache:
            return self.cache[key]
        self.calls += 1
        previous = self.cache.get((tuple(state), 32)) if order != 32 else None
        if previous is not None and self.statistics.fast_iwcd:
            # Changing the amplitude integration rule leaves photon transport unchanged. A shallow copy keeps each
            # rule's posterior weights.
            basis = copy(previous[1])
        else:
            light = self.light(state)
            if getattr(self.event, "requires_all_source_channels", False):
                from ..readout.selected_amplitude import SelectedAmplitude

                basis = SelectedAmplitude(light, self.kernels)
            else:
                basis = AmplitudeLikelihood(light, self.kernels)
        if not NATIVE_INITIALIZER:
            if self.fitter.profile.name == "WCTE" and getattr(self.event, "requires_all_source_channels", False):
                basis.search_amplitude_nodes = getattr(self.fitter, "amplitude_nodes", 8)
                basis.search_proposal_steps = getattr(self.fitter, "amplitude_proposal_steps", 2)
        law, _, amplitude = self.amplitude_prior(state)
        if not NATIVE_INITIALIZER:
            if (
                self.fitter.profile.name == "WCTE" and basis.model.event_total_pe is not None
                and getattr(self.fitter, "eager_window_cache", False)
            ):
                basis.prepare_window_cache()
        value, detail = evaluate(basis, law, order)
        value += 0.5 * (state[7:31] @ state[7:31] + state[32:] @ state[32:])
        value += loss_prior(float(state[5]), float(state[31]))
        if not np.isfinite(value):
            raise ValueError("Nonfinite complete posterior")
        result = (float(value), basis, amplitude, detail)
        self.cache[key] = result
        while len(self.cache) > 4:
            self.cache.pop(next(iter(self.cache)))
        return result

    def scalar(self, state):
        try:
            return self.calculate(state)[0]
        except (ValueError, RuntimeError, FloatingPointError) as error:
            self.invalid.append(str(error))
            return 1e30

    def features(self, basis, amplitude):
        mean, variance, probability = moments(basis, amplitude)
        probability[self.event.charge[basis.model.active] <= 0.0] = 0.0
        return np.r_[basis.light.charge_mean(amplitude), mean], probability / variance

    def thin_basis(self, state, center):
        """Rebuild physical fields without repeating timing packing or integration."""
        material = self.fitter.optics.material
        mean_range = float(material.energy_to_range_mm(material.range_mm_to_energy(float(state[5]))))
        source_parameters = self.source_response.parameters(mean_range, float(state[31]))
        # Follow the same molecular field as the IWCD scored likelihood.
        molecular = None  # Rebuild molecular transport for range/loss derivatives.
        light = self.light(
            state, molecular=molecular, source_parameters=source_parameters,
            pack_electron_timing=((self.fitter.profile.name != "IWCD") if NATIVE_INITIALIZER else
                                  (not self.statistics.fast_iwcd))
        )
        rows = direct_rows(light)
        mass, times = light.mu[rows], light.times[rows]
        valid = (mass > 0.0) & np.isfinite(mass) & np.isfinite(times)
        live = np.where(valid, mass, 0.0)
        direct_electron = live[light.start:light.direct_stop].sum(0)
        direct_fixed = live.sum(0) - direct_electron
        active = light.model.active
        wall, electron = (light.primary_wall[0][active], light.electron_wall_charge[active])
        total = np.stack(
            (direct_fixed + wall, direct_electron + electron, direct_fixed, direct_electron, np.ones(len(active)))
        )
        return SimpleNamespace(
            light=light, model=light.model, event=self.event, norm=light.norm, raw_charge=light.raw_charge,
            delta=light.delta, reflected=np.stack((wall, electron)), totals=total, na=center.na, kernels=self.kernels,
            relocation=center.relocation, response=center.response, source_parameters=source_parameters,
            charge_bounds=center.charge_bounds
        )

    def gradient(self, state, iteration, *, navigation):
        """Use physical reverse derivatives; fall back per unsupported group."""
        value, basis, amplitude, _ = self.calculate(state)
        center, precision = (self.features(basis, amplitude) if navigation else (np.empty(0), None))
        physical, jacobian = np.zeros(38), np.zeros((len(center), 38))
        if not NATIVE_INITIALIZER:
            deferred = frozenset(getattr(self, "deferred_physical_axes", ()))
        completed = ((set()) if NATIVE_INITIALIZER else (set(deferred) if not navigation else set()))
        errors = []
        if not NATIVE_INITIALIZER:
            optical_probe_axes = []
        try:
            if basis.replay is not None:
                amplitudes, probability = basis.quadrature
                if (np.max(abs(basis.replay.nll_many(amplitudes) - basis.nll_many(amplitudes))) <= 2e-8):
                    basis.replay.quadrature = (amplitudes, probability)
                    basis = basis.replay
            if hasattr(basis, "pullback"):
                gradient, timing, conditional = basis.pullback()
            else:
                gradient, conditional = pullback(basis)
                timing = time_pullback(basis, gradient)
            if np.max(abs(conditional - basis.nll_many(basis.quadrature[0]))) > 2e-8:
                raise ValueError("Reverse likelihood does not reproduce the conditional score")
            optical = adjoint(basis, gradient, timing)
            for axes, method, options in ((list(range(32, 38)), source_derivatives, {}), (
                list(range(7, 31)) + list(range(5)), bending_derivatives, (({
                    "pose": (self.chart, state)
                }) if NATIVE_INITIALIZER else ({
                    "pose": (self.chart, state),
                    "allow_partial_pose":
                    bool(
                        getattr(self.event, "requires_all_source_channels", False)
                        or getattr(self.event, "allow_partial_molecular_pose", False)
                    )
                }))
            )):
                try:
                    g, j = method(basis, gradient, optical, amplitude if navigation else None, **options)
                    if not NATIVE_INITIALIZER:
                        if len(g) != len(axes):
                            if method is not bending_derivatives or len(g) != len(axes) - 5:
                                raise ValueError("Derivative group returned an unexpected size")
                            axes = axes[:len(g)]
                            errors.append(
                                "Molecular pose stencil needs a fallback; exact bends retained: " +
                                basis.partial_pose_error
                            )
                    prior_gradient = np.where(np.asarray(axes) >= 7, state[axes], 0.0)
                    physical[axes] = g + prior_gradient
                    if navigation:
                        jacobian[:, axes] = j * SCALES[axes]
                    completed.update(axes)
                except (ValueError, RuntimeError, FloatingPointError) as error:
                    errors.append(str(error))
            physical[6] = timing.sum()
            if navigation:
                mass = inputs(basis, amplitude)[0]
                jt = mean_derivative(
                    basis, amplitude, np.zeros((*mass.shape, 1)), np.ones((*mass.shape, 1)), np.zeros((basis.na, 1))
                )
                jacobian[:, 6] = (np.r_[np.zeros(len(basis.raw_charge)), jt[:, 0]] * SCALES[6])
            completed.add(6)
            prior, values, _ = self.amplitude_prior(state)
            shape, scale, atom = values
            amplitudes, probability = basis.quadrature
            live = amplitudes > 0.0
            a, p = amplitudes[live], probability[live]
            prior_score = np.array([
                p @ (digamma(shape) + np.log(scale) - np.log(a)), p @ (shape / scale - a / scale**2),
                p.sum() / (1.0 - atom)
            ])
            if np.any(~live):
                if atom <= 0.0:
                    raise ValueError("Posterior zero atom without prior mass")
                prior_score[2] -= probability[~live].sum() / atom
            self.source_response.update(basis.model.track.energy_range_mm, float(state[31]))
            if not NATIVE_INITIALIZER:
                probe_axes = [0, 1, 2, 3, 4, 5, 31]
                if getattr(self, "boundary_optical_probes", False):
                    probe_axes += list(range(7, 31))
            for axis in (
                a for a in (((0, 1, 2, 3, 4, 5, 31)) if NATIVE_INITIALIZER else (probe_axes)) if a not in completed
            ):
                try:
                    step = (1.0 if iteration %
                            2 == 0 else -1.0) * (1e-3 if axis < 3 or axis == 5 else 1e-5 if axis == 31 else 1e-6)
                    if NATIVE_INITIALIZER:
                        trial = state.copy()
                        trial[axis] += step
                        other = self.thin_basis(trial, basis)
                        differences = optical_difference(basis, other)
                        tangent = {name: (change / step)[..., None] for name, change in differences.items()}
                        physical[axis] = contract(tangent, gradient, optical)[0]
                        new_amplitude = amplitude
                    else:
                        # The loss slope can have appreciable curvature. A symmetric probe avoids the one-sided error in
                        # WCTE.
                        bend_probe = 7 <= axis < 31
                    if ((axis in (5, 31)) if NATIVE_INITIALIZER else (bend_probe)):
                        if NATIVE_INITIALIZER:
                            _, new_prior, new_amplitude = self.amplitude_prior(trial, other.source_parameters)
                            physical[axis] += prior_score @ ((new_prior - values) / step)
                            physical[axis] += (
                                loss_prior(float(trial[5]), float(trial[31])) -
                                loss_prior(float(state[5]), float(state[31]))
                            ) / step
                        else:
                            step = 1e-5
                    if not NATIVE_INITIALIZER:
                        boundary_probe = getattr(self, "boundary_optical_probes", False)
                    if (navigation if NATIVE_INITIALIZER else boundary_probe):
                        if NATIVE_INITIALIZER:
                            new_features, _ = self.features(other, new_amplitude)
                            jacobian[:, axis] = ((new_features - center) * SCALES[axis] / step)
                        else:
                            step = SCALES[axis] * 1e-5
                    if not NATIVE_INITIALIZER:
                        central = (
                            boundary_probe or bend_probe
                            or (axis == 31 and self.fitter.profile.name in ("WCTE", "IWCD"))
                        )
                        probes = (step, -step) if central else (step, )
                        first_slope, first_jacobian = None, None
                        for step in probes:
                            trial = state.copy()
                            trial[axis] += step
                            other = self.thin_basis(trial, basis)
                            if axis not in deferred:
                                differences = optical_difference(basis, other)
                                tangent = {name: (change / step)[..., None] for name, change in differences.items()}
                                physical[axis] = contract(tangent, gradient, optical)[0]
                            if bend_probe:
                                physical[axis] += state[axis]
                            new_amplitude = amplitude
                            if axis in (5, 31):
                                _, new_prior, new_amplitude = self.amplitude_prior(trial, other.source_parameters)
                                if axis not in deferred:
                                    physical[axis] += prior_score @ ((new_prior - values) / step)
                                    physical[axis] += (
                                        loss_prior(float(trial[5]), float(trial[31])) -
                                        loss_prior(float(state[5]), float(state[31]))
                                    ) / step
                            if navigation:
                                new_features, _ = self.features(other, new_amplitude)
                                jacobian[:, axis] = ((new_features - center) * SCALES[axis] / step)
                            if central:
                                if first_slope is None:
                                    first_slope = physical[axis]
                                    if navigation:
                                        first_jacobian = jacobian[:, axis].copy()
                                else:
                                    physical[axis] = 0.5 * (first_slope + physical[axis])
                                    if navigation:
                                        jacobian[:, axis] = 0.5 * (first_jacobian + jacobian[:, axis])
                    completed.add(axis)
                    if not NATIVE_INITIALIZER:
                        if bend_probe:
                            optical_probe_axes.append(axis)
                except (ValueError, RuntimeError, FloatingPointError) as error:
                    errors.append(str(error))
        except (ValueError, RuntimeError, AttributeError, FloatingPointError) as error:
            errors.append(str(error))
        # Full score differences preserve boundary and exceptional-response branches. They cost more, so use them only
        # for unsupported columns.
        for axis in sorted(set(range(38)) - completed):
            step = SCALES[axis] * 0.002 * (1.0 if iteration % 2 == 0 else -1.0)
            for _ in range(2):
                trial = state.copy()
                trial[axis] += step
                trial_value = self.scalar(trial)
                if trial_value < 1e29:
                    break
                step = -step
            else:
                raise ValueError(f"No feasible derivative for coordinate {axis}")
            physical[axis] = (trial_value - value) / step
            if navigation:
                _, other, other_amplitude, _ = self.calculate(trial)
                trial_features, _ = self.features(other, other_amplitude)
                jacobian[:, axis] = (trial_features - center) * SCALES[axis] / step
        if not np.isfinite(physical).all() or not np.isfinite(jacobian).all():
            raise ValueError("Nonfinite final posterior derivative")
        if NATIVE_INITIALIZER:
            return (
                physical, jacobian, center, precision,
                dict(
                    analytic_axes=sorted(completed), fallbacks=errors, approximation=(
                        "IWCD range/loss probes rebuild molecular transport; source-parameter slopes remain local"
                        if self.fitter.profile.name == "IWCD" else
                        "Range/loss probes rebuild molecular transport; source-parameter slopes remain local"
                    )
                )
            )
        else:
            return (
                physical, jacobian, center, precision,
                dict(
                    amplitude_reverse_rule=getattr(basis, "reverse_summary", None),
                    deferred_physical_axes=sorted(deferred), boundary_optical_probe_axes=optical_probe_axes,
                    analytic_axes=sorted(completed), fallbacks=errors, approximation=(
                        "IWCD range/loss probes rebuild molecular transport; source-parameter slopes remain local"
                        if self.fitter.profile.name == "IWCD" else
                        "Range/loss probes rebuild molecular transport; source-parameter slopes remain local"
                    )
                )
            )
