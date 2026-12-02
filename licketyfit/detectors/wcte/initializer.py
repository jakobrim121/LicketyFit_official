"""Start WCTE muon fits with analytic seeding and the compact collision model."""

from pathlib import Path
import os
import numpy as np
from licketyfit.fitter import Fitter
from licketyfit.io.hits import PromptSelection
from licketyfit.seeding.analytic import fit_analytic_seed
from licketyfit.physics.secondary_electrons.statistics import SourceStatistics
from licketyfit.physics.secondary_electrons.fields import SourceFields
from licketyfit.physics.secondary_electrons.collision_backend import JointCollisionMoments
from licketyfit.physics.secondary_electrons.physical_grid import PhysicalGrid
from licketyfit.physics.secondary_electrons.physical_slope_response import PhysicalSlopeResponse
from licketyfit import __file__ as package_file

class FastWCTE(Fitter):
    """Use prompt timing for seeds, then a measured coarse-search budget."""
    def _event(self, charge, times, prompt_bounds):
        search, response = super()._event(charge, times, prompt_bounds)
        upper = min(PromptSelection().bounds(times[np.isfinite(times)])[1], prompt_bounds[1])
        if upper < prompt_bounds[1]:
            q, t = charge.copy(), times.copy()
            keep = np.isfinite(t) & (t > prompt_bounds[0]) & (t < upper)
            q[~keep], t[~keep] = 0, np.nan
            search, _ = super()._event(q, t, (prompt_bounds[0], upper))
        if os.environ.get("LF_NATIVE_SELECTED") == "1" and hasattr(response, "fixed_light_scale"):
            from licketyfit.readout.selected_fixed import kernel

            response.fixed_selected_kernel = kernel(self.compiler)
        return search, response

    def _seed(self, search, *, selection="ranked"):
        if selection != "ranked":
            return super()._seed(search, selection=selection)
        return fit_analytic_seed(
            search, search.charge, search.times, self.profile.seed_light_scale,
            candidate_count=int(os.environ.get("LF_SEED_COUNT", "2")),
            sweeps=int(os.environ.get("LF_SEED_SWEEPS", "3")), freeze_molecular=True
        )

    def _initialize_track(self, refine, seed):
        return refine(
            seed, polish=True, max_iterations=int(os.environ.get("LF_INITIAL_UPDATES", "4")), adaptive_refinement=False,
            fixed_pose=os.environ.get("LF_FIXED_SEED_POSE") == "1",
            initializer_readout=os.environ.get("LF_INITIAL_READOUT", "selected")
        )

def compact_source(fitter):
    """Use the detector-independent native covariance grid and its derivatives."""
    statistics = SourceStatistics(
        fitter.compiler, degree=int(os.environ.get("LF_SOURCE_DEGREE", "256")),
        angular_bins=int(os.environ.get("LF_SOURCE_BINS", "240"))
    )
    statistics.fast_iwcd = True
    statistics.physical_grid = PhysicalGrid(Path(package_file).parent / "data/physics/physical_source_grid.npz")
    statistics.polar.joint_moments = JointCollisionMoments(fitter.compiler)
    statistics.polar.joint_source_counters = dict(
        optical_requests=0, joint_calls=0, single_source_calls=0, QE_cache_hits=0, QE_fallbacks=0
    )
    fitter.source_statistics = statistics
    fitter.source_fields = SourceFields(statistics, fitter.compiler)
    fitter.source_response_type = PhysicalSlopeResponse
