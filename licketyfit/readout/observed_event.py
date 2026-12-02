"""Create an event's observed likelihood and independent seed search.

The charge workspace is shared by this event's seed and final likelihood. The energy screen evaluates the same seed
light model used by optimization.
"""

from licketyfit import NATIVE_INITIALIZER

from dataclasses import replace
import numpy as np
from .seed_response import SeedResponse
from .event_response import EventResponse
from ..seeding.search_context import SeedSearch
from ..trajectory.direction import TangentDirectionChart
from ..trajectory.straight_extent import resolve_range_clipped_track
from ..physics.secondary_electrons.electron_cells import make_cells
from ..inference.curved_evaluator import CurvedEvaluator

def make_event(fitter, charge, times, prompt_bounds):
    """Share one observed charge law between seed and final objectives.

    The closures below belong to this event. In particular, the analytic energy screen can reuse its charge response
    without retaining state from a different event or reading simulation truth.
    """
    seed_response = SeedResponse(charge, times, prompt_bounds, fitter.profile.response, fitter.compiler)
    response_type = EventResponse
    if fitter.profile.prompt_charge_selection:
        if (fitter.profile.name != "WCTE" or fitter.profile.charge_normalization not in {"event_mean", "global_scale"}):
            raise ValueError("Prompt-selected charge is validated only for WCTE with event-mean normalization")
        from .prompt_selected import PromptSelectedResponse

        response_type = PromptSelectedResponse
    response = response_type(
        charge, times, prompt_bounds, fitter.profile.response, fitter.compiler,
        charge_workspace=seed_response.charge_workspace
    )
    if (fitter.profile.prompt_charge_selection and fitter.profile.charge_normalization == "global_scale"):
        response.fixed_light_scale = fitter.profile.refined_light_scale
        if NATIVE_INITIALIZER:
            response.digitizer_integration_window_ns = (fitter.profile.digitizer_integration_window_ns)
    if not NATIVE_INITIALIZER:
        if fitter.profile.prompt_charge_selection:
            # The timestamp gate and the digit charge-integration interval differ. Both yield modes must use the actual
            # detector integration setting.
            response.digitizer_integration_window_ns = (fitter.profile.digitizer_integration_window_ns)
            response.fast_return_timing = getattr(fitter, "fast_return_timing", False)
            response.fast_wall_pullback = getattr(fitter, "fast_wall_pullback", False)
            response.consistent_navigation = getattr(fitter, "consistent_navigation", False)
    search = SeedSearch(fitter.optics, seed_response, time_limits=fitter.time_limits)
    if not NATIVE_INITIALIZER:
        # Capture the material, not the search object that owns this callback. This avoids retaining the event through
        # search -> callback -> search.
        range_material = search.material

    def energy_screen(direction, energy_mev):
        chart = TangentDirectionChart.from_direction(direction)
        if (fitter.profile.name == "IWCD"):
            # The independent IWCD seed's zero-bend energy screen is exactly its straight reference. Avoid building a
            # curved model whose cached zero prediction returns this same field.
            length = (search.material if NATIVE_INITIALIZER else range_material).energy_to_range_mm(energy_mev)
            track = resolve_range_clipped_track(
                fitter.layout.water, fitter.layout.water.reference_center, chart.direction(0.0, 0.0), length,
                starts_at_boundary=False, inset_mm=0.5
            )
            if track is None or track.exits_detector:
                return None
            track = fitter.optics.track(
                track, refined=False, range_material=(search.material if NATIVE_INITIALIZER else range_material)
            )
            track = replace(track, range_coordinate_scale=track.energy_range_mm / length)
            # This screening calculation describes a stopped particle, including its electron-emitting subthreshold
            # tail. Local seed optimization instead retains an abrupt endpoint.
            reference = fitter.optics.reference[False].predict(
                track,
                make_cells(
                    length, track.energy_at_distance,
                    tail_length_mm=fitter.optics.material.metadata.get("subthreshold_tail_mm", 120.0)
                ), seed_response.active, pe_scale=fitter.profile.seed_light_scale, need_times=False
            )
            return np.maximum(reference.charge * fitter.profile.seed_light_scale, 1e-4)
        evaluator = CurvedEvaluator(
            fitter.optics, response, chart, fitter.derivatives, model_cache_size=1, time_limits=fitter.time_limits
        )
        parameters = np.array([
            *fitter.layout.water.reference_center, 0.0, 0.0,
            fitter.optics.material.energy_to_range_mm(energy_mev), 0.0
        ])
        model = evaluator.model(parameters)
        return (None if model is None else model.prediction(np.zeros(2 * fitter.optics.paths.modes)).expected_pe)

    search.energy_screen = energy_screen
    return search, response
