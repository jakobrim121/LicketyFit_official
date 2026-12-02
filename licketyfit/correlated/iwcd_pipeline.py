"""Construct the IWCD correlated objective and its numerical services."""

from contextlib import ExitStack, contextmanager

from .bounded_count_sums import installed as bounded_counts
from .amplitude_node_cache import installed as cached_amplitudes
from licketyfit.correlated.operators.return_time_grids import installed as timing
from licketyfit.correlated.operators.fine_receiver_pose import installed as fine_pose
from .direct_reverse import installed as direct_reverse
from .optical_reuse import installed as optical_reuse
from .track_interpolation import installed as shared_interpolation
from licketyfit.readout.literal_polynomial import installed as bounded_literal
from licketyfit.correlated.operators.constant_return_reverse import installed as indexed_return
from licketyfit.correlated.operators.reuse_path_boundaries import installed as path_boundaries
from licketyfit.inference.final_objective import FinalObjective
from licketyfit.trajectory.path_factory import PathFactory

class IWCDObjective(FinalObjective):
    def __init__(self, *args, **kwargs):
        # Apply the same repaired timing grid to the native IWCD photon fields.
        if not kwargs.get("literal", False):
            kwargs.setdefault("timing_bins", 16)
        super().__init__(*args, **kwargs)
        # Forty covariance modes require more than IWCD's native 41 samples. Use the candidate's WCTE 81-point path
        # quadrature in both final stages; the detector's ML seed and ordinary initializer keep their native grid.
        paths = self.evaluator.paths
        self.evaluator.paths = PathFactory(
            modes_per_plane=12, grid_points=81, radiation_length_mm=paths.radiation_length,
            mcs_enabled=paths.mcs_enabled
        )

@contextmanager
def installed(fitter, *, absolute_yield):
    if not absolute_yield:
        raise ValueError("IWCD qualification requires absolute yield.")
    with ExitStack() as stack:
        enter = stack.enter_context
        enter(fitter.arithmetic())
        enter(timing(fitter))
        enter(shared_interpolation())
        enter(bounded_counts())
        enter(cached_amplitudes())
        enter(bounded_literal())
        enter(direct_reverse())
        enter(optical_reuse())
        enter(fine_pose())
        for context in (indexed_return(), path_boundaries()):
            enter(context)
        yield
