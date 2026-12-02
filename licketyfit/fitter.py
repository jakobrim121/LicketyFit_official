"""Reconstruct a track from observed PMT digits.

Start here to follow preparation, seeding, and likelihood fitting. config.py builds reusable detector services.
IWCD advances the prompt estimate with a light-source likelihood and an optional stopping-point observation.
WCTE uses its own fit schedule with the same underlying track and water physics.
"""

from licketyfit import NATIVE_INITIALIZER

from contextlib import contextmanager
import time
import numpy as np
from .config import initialize
from .io.hits import DigitizedHits
from .detectors.iwcd.event_clock import mapped_frame, publish_clock, raw_frame
from .io.fit_result import convert_seed_range, finish
from .readout.observed_event import make_event
from .seeding.initialization import select_seed
from .inference.fit_stage import refine_stage, navigate_and_polish
from .inference.final_fit import refine as refine_final, literal_score, recovery_alarm
from .inference.recovery import restart_straight, recover_low_light

class Fitter:
    """Reusable detector model with event-local likelihood and search state.

    ``profile`` changes detector response/calibration; ``layout`` changes its geometry. Their detector names must agree.
    The normal constructor loads the bundled simulation configuration. ``cache_directory`` stores native binaries only
    and never supplies physics constants or fitted results.
    """
    def __init__(
        self, detector="IWCD", *, data_directory=None, cache_directory=None, profile=None, layout=None,
        mapping_file=None, time_limits=None, geometry=None, particle="muon", interaction_mode="full_length",
        exact_source=False, mean_loss_only=False
    ):
        initialize(
            self, detector, data_directory=data_directory, cache_directory=cache_directory, profile=profile,
            layout=layout, mapping_file=mapping_file, time_limits=time_limits, geometry=geometry, particle=particle,
            interaction_mode=interaction_mode, exact_source=exact_source, mean_loss_only=mean_loss_only
        )
        if NATIVE_INITIALIZER and self.profile.name == "IWCD":
            from .detectors.iwcd.near_pupil import NearPupil

            self.optics.near_pupil = NearPupil(self.optics.layout, data_directory=self.optics.data_directory)

    def prepare(self, pmt_id, charge_pe, time_ns, *, prompt_bounds=None):
        """Map digits and retain the original charge-weighted time convention."""
        hits = DigitizedHits(pmt_id, charge_pe, time_ns)
        if self.profile.name == 'IWCD':
            (charge, times, bounds), origin = self._prepare_iwcd(hits, prompt_bounds)
            return charge, times + origin, tuple(value + origin for value in bounds)
        lower, upper = (self.prompt.bounds(hits.time_ns) if prompt_bounds is None else map(float, prompt_bounds))
        if not np.isfinite([lower, upper]).all() or upper <= lower:
            raise ValueError("Prompt selection requires finite ordered bounds")
        charge, times = self.channels.combine(hits, prompt_min_ns=lower, prompt_max_ns=upper)
        if not np.any(charge > 0.0):
            raise ValueError("No mapped charge survives the prompt selection")
        return charge, times, (lower, upper)

    def _prepare_iwcd(self, hits, prompt_bounds=None):
        return raw_frame(self.channels, hits, self.prompt.detector_diagonal_mm, prompt_bounds)

    @contextmanager
    def iwcd_clock_scope(self, origin):
        if self._absolute_iwcd_time_limits is None:
            yield
            return
        limits = self.time_limits
        self.time_limits = tuple(value - origin for value in self._absolute_iwcd_time_limits)
        try:
            yield
        finally:
            self.time_limits = limits

    def _event(self, charge, times, prompt_bounds):
        return make_event(self, charge, times, prompt_bounds)

    def _seed(self, search, *, selection="ranked"):
        return select_seed(self, search, selection=selection)

    if not NATIVE_INITIALIZER:

        def _initialize_track(self, refine, seed):
            if self.profile.name == "IWCD":
                return refine(seed, polish=True, max_iterations=4, adaptive_refinement=False)
            return navigate_and_polish(refine, seed)

    def fit_arrays(self, charge, times, prompt_bounds, *, robust_search=True):
        """Fit arrays already mapped to this detector's active-PMT order."""
        if self.profile.name == 'IWCD':
            prepared, origin = mapped_frame(
                charge, times, prompt_bounds, self.prompt.detector_diagonal_mm, self.channels.active_geometry_ids
            )
            return self._fit_iwcd(prepared, origin, robust_search=robust_search)
        return self._fit_in_input_frame(charge, times, prompt_bounds, robust_search=robust_search)

    def fit_iwcd_native(self, hits):
        """Fit IWCD prompt light, with an additional seed for highly concentrated events."""
        from .seeding.iwcd.concentrated_runtime import candidate_selector

        prepared, origin = self._prepare_iwcd(hits)
        select = candidate_selector(self, hits, prepared, origin)
        return self._fit_iwcd(prepared, origin, robust_search=True, select=select)

    def _fit_iwcd(self, prepared, origin, *, robust_search, select=None):
        with self.iwcd_clock_scope(origin):
            result = self._fit_in_input_frame(*prepared, robust_search=robust_search, select=select)
        return publish_clock(result, origin)

    def _fit_in_input_frame(self, charge, times, prompt_bounds, *, robust_search, select=None):
        with self.arithmetic():
            if NATIVE_INITIALIZER and hasattr(self.optics, "near_pupil"):
                with self.optics.near_pupil.event_scope():
                    return self._fit_arrays(charge, times, prompt_bounds, robust_search=robust_search, select=select)
            return self._fit_arrays(charge, times, prompt_bounds, robust_search=robust_search, select=select)

    def _fit_arrays(self, charge, times, prompt_bounds, *, robust_search, select=None):
        """Fresh observed-data initialization, full physics, then guarded retry."""
        cpu, wall = time.process_time(), time.perf_counter()
        seed_search, response = self._event(charge, times, prompt_bounds)
        if not self.joint_muon_model:
            from .inference.particle_fit import fit

            result = fit(self, response, seed_search, robust_search=robust_search)
            return self._finish(result, response, prompt_bounds, result["recovery"], cpu, wall)

        select = self._seed if select is None else select

        def attempt(selection="ranked"):
            # The seed's range uses a simpler response. Convert it before optimizing the physical model.
            raw_seed = select(seed_search, selection=selection)
            seed = convert_seed_range(raw_seed, self.optics.seed_material, self.optics.material)

            def refine(start, **options):
                return refine_stage(
                    self.optics, response, self.derivatives, start, time_limits=self.time_limits, **options
                )

            if NATIVE_INITIALIZER:

                if self.profile.name == "IWCD":
                    # Four damped physical updates initialize the complete fit. Each proposal must improve this stage's
                    # posterior score.
                    initializer = refine(seed, polish=True, max_iterations=4, adaptive_refinement=False)
                else:
                    initializer = navigate_and_polish(refine, seed)
            else:

                initializer = self._initialize_track(refine, seed)
            if ((robust_search and self.network is None) if NATIVE_INITIALIZER else
                (robust_search and self.network is None and not getattr(self, "skip_initializer_restart", False))):
                initializer = restart_straight(initializer, refine)
            initializer = recover_low_light(self, response, seed_search, seed, initializer, refine)
            result, chart = refine_final(self, response, initializer, seed)
            result.update(seed_diagnostic=raw_seed, initializer=initializer)
            return result, chart

        # A recovery alarm may trigger another seed. Score both in the same full likelihood.
        result, chart = attempt()
        alarm = recovery_alarm(result, self.time_limits)
        alarm["alternative_selected"] = False
        if robust_search and self.network is not None and alarm["triggered"]:
            # Keep a valid incumbent even if the alternative leaves the water, loses optical support, or fails a
            # numerical consistency check.
            incumbent = literal_score(self, response, chart, np.asarray(result["state"]))
            first = result["seed_diagnostic"]["synthetic_initialization"]["selected"]
            try:
                other, other_chart = attempt("augmented" if first == "original" else "original")
                alternative = literal_score(self, response, other_chart, np.asarray(other["state"]))
                if alternative["posterior_nll"] < incumbent["posterior_nll"]:
                    result, chart = dict(other, **alternative), other_chart
                    alarm["alternative_selected"] = True
                else:
                    result.update(incumbent)
                alarm["alternative_literal_nll"] = alternative["posterior_nll"]
            except (ValueError, RuntimeError, FloatingPointError) as error:
                result.update(incumbent)
                alarm["alternative_error"] = str(error)
        return self._finish(result, response, prompt_bounds, alarm, cpu, wall)

    def _finish(self, result, response, prompt_bounds, alarm, cpu, wall):
        return finish(self, result, response, prompt_bounds, alarm, cpu, wall)

    def fit_hits(self, pmt_id, charge_pe, time_ns, *, prompt_bounds=None, robust_search=True):
        """Reconstruct one digitized event. Input ID convention is detector-owned."""
        if self.profile.name == 'IWCD':
            prepared, origin = self._prepare_iwcd(DigitizedHits(pmt_id, charge_pe, time_ns), prompt_bounds)
            return self._fit_iwcd(prepared, origin, robust_search=robust_search)
        charge, times, bounds = self.prepare(pmt_id, charge_pe, time_ns, prompt_bounds=prompt_bounds)
        return self.fit_arrays(charge, times, bounds, robust_search=robust_search)

    def close(self):
        """The shared model owns no child workers or external resources."""

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

def advance_iwcd(fitter, hits, native, *, uncertainties=False):
    """Advance the native fit in the same observed event clock frame."""
    from .physics.energy_loss.collision_process import using_physics_data
    from .detectors.iwcd.event_clock import relative_ns, state_in_frame

    prepared, origin = fitter.native._prepare_iwcd(hits)
    local_hits = DigitizedHits(hits.pmt_id, hits.charge_pe, relative_ns(hits.time_ns, origin))
    initial = state_in_frame(native, origin)
    with (fitter.native.iwcd_clock_scope(origin), using_physics_data(fitter.native.physics_data)):
        result = _correlated_increment(
            fitter.native, prepared, local_hits, native, initial, uncertainties=uncertainties
        )
    seed_note = native.get("seed_diagnostic", {}).get("concentrated_seed")
    if seed_note is not None:
        result["concentrated_seed"] = seed_note
    return publish_clock(result, origin)

def _correlated_increment(fitter, prepared, hits, native, initial, *, uncertainties=False):
    """One bounded update from a fresh native fit, retaining all source axes."""
    from licketyfit_fast.runtime_iwcd.adaptive_support import increment
    from .detectors.iwcd.wall_refinement import refine as refine_wall, wall_scope
    from .physics.michel_electrons.stop_update import updater
    from .trajectory.direction import TangentDirectionChart

    chart = TangentDirectionChart.from_direction(native["seed_direction"])
    momentum = native["estimates"]["initial_momentum_mev_c"]
    mass = fitter.optics.material.mass_mev
    # At beta squared <= 0.9 the velocity term in the cone-angle
    # derivative still carries appreciable momentum information.
    lower_speed = momentum * momentum <= 9. * mass * mass
    scope = wall_scope(fitter) if lower_speed else fitter.optics.near_pupil.event_scope()
    fixed = (31, ) if lower_speed else (5, 31)
    with scope:
        result = increment(
            fitter, prepared, chart, initial, 1, after_fit=updater(fitter, hits), fixed_rows=fixed,
            uncertainties=uncertainties
        )
    # For a stopping track next to a boundary, use the resolved direct/return optics in the joint update.
    physical = refine_wall(fitter, prepared, chart, hits, result, uncertainties=uncertainties)
    delay = result["delayed_stop"]
    output = dict(
        state=result["state"], estimates=result["estimates"], posterior_nll=result["nll"],
        initial_nll=result["initial_nll"], trace=result["trace"],
        count_support_attempts=result["count_support_attempts"], seed_direction=native["seed_direction"],
        absolute_light_used=True, truth_used_for_fit=False, source_shape_coordinates="six source coordinates retained",
        score_scope=
        "Complete IWCD correlated likelihood; bounded native-start updates with numerical count-support retry",
        statistics=dict(full_stationarity_certified=False, reason="Fixed-update analytic fitter")
    )
    report, stage = result, "correlated_prompt"
    if "state" in delay:
        report, stage = delay, "delayed_stop"
        output["prompt_fit"] = {key: output[key] for key in ("state", "estimates", "posterior_nll", "score_scope")}
        output.update(
            state=delay.pop("state"), estimates=delay.pop("estimates"), posterior_nll=None,
            score_scope="Prompt likelihood and delayed stopping-point update in its local metric"
        )
    if physical["status"] == "refined":
        report, stage = physical, "wall_refinement"
        output.setdefault(
            "prompt_fit", {key: output[key]
                           for key in ("state", "estimates", "posterior_nll", "score_scope")}
        )
        output.update(
            state=physical.pop("state"), estimates=physical.pop("estimates"), posterior_nll=None,
            score_scope="Detailed prompt optics and independent stop likelihood"
        )
    if uncertainties:
        output["uncertainty"] = dict(report["uncertainty"], fit_stage=stage)
        delay.pop("uncertainty", None)
        physical.pop("uncertainty", None)
    return dict(output, delayed_stop=delay, wall_refinement=physical)

def fit_wcte_arrays(adapter, charge, times, bounds):
    """Run the selected WCTE estimator in its installed detector and numerical scopes."""
    if adapter.options is not None:
        from licketyfit_fast.runtime_wcte.hypothesis import fit

        native = adapter.engine.native
        with native.arithmetic():
            return fit(native, charge, times, bounds, adapter.options, uncertainties=adapter.uncertainties)
    adapter._traces.clear()
    adapter._search.uncertainties = adapter.uncertainties
    try:
        fit = adapter.engine.native.fit_arrays(charge, times, bounds)
        fit["bounded_search"] = adapter._traces[tuple(fit["research_state"])]
        fit["native_warm_start"]["search_policy"
                                 ] = "Bounded frozen-field native proposal, accepted by complete native likelihood"
        fit["native_warm_start"]["updates"] = 3
        fit["score_scope"] = ("Complete WCTE correlated likelihood; bounded native-start search")
        fit["stationarity_claim"] = False
        fit["handoff_cache"] = dict(adapter.cache_statistics)
        return fit
    finally:
        adapter._traces.clear()
