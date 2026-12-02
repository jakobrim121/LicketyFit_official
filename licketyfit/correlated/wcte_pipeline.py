"""Scope the checked WCTE likelihood and numerical implementations to a fit."""

from contextlib import ExitStack, contextmanager
import numpy as np
from unittest.mock import patch

from licketyfit.correlated.operators.wcte_joint_seed import installed as joint_seed
from licketyfit.correlated.operators.return_time_grids import installed as timing
from licketyfit.correlated.operators.source_coordinate_policy import source_model
from licketyfit.correlated.operators.correlated_fit_stage import installed as complete_fit
from .wcte_transfer import transfer_objective, numerical_context
from licketyfit.correlated.operators.fine_receiver_pose import installed as fine_pose
from licketyfit.correlated.operators.coarse_amplitude_navigation import QuadratureView
from licketyfit.correlated.operators.reuse_initial_photons import cached_parent
from licketyfit.correlated.operators.fixed_source_derivatives import installed as fixed_source
from licketyfit.correlated.operators.ordinary_fit_start import installed as native_start
from licketyfit.correlated.operators.primary_rate_model import installed as primary_only
from licketyfit.correlated.operators.constant_return_reverse import installed as indexed_return
from licketyfit.correlated.operators.reuse_path_boundaries import installed as path_boundaries
from licketyfit.correlated.operators.unique_return_geometry import installed as return_geometry
from licketyfit.correlated.operators.initial_count_support import installed as charge_prefix
from licketyfit.correlated.operators.amplitude_count_tables import installed as charge_tables
from licketyfit.correlated.operators.charge_adjoint_rate_factors import installed as charge_adjoint
from licketyfit.correlated.operators.fixed_window_reuse import installed as fixed_windows
from licketyfit.correlated.operators.native_count_expansion import installed as count_expansion
from licketyfit.inference import final_fit
from licketyfit.inference.final_objective import FinalObjective
from licketyfit.physics.rayleigh.molecular_nodes import InteractionQuadrature

class WCTEObjective(FinalObjective):
    """Two angular source panels, as in the checked candidate."""
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("angular_order", 2)
        super().__init__(*args, **kwargs)
        self.boundary_optical_probes = True

    def calculate(self, *args, **kwargs):
        result = super().calculate(*args, **kwargs)
        result[1].light.boundary_optical_probes = True
        return result

def complete_objective(parent, fitter, event, chart, *, free):
    model = transfer_objective(parent, fitter, event, chart, free=free)
    model.transport_parent = parent
    return QuadratureView(model, 8)

@contextmanager
def installed(fitter, *, absolute_yield, search=None):
    """Keep all patches local to a sequential fit or batch in one process."""
    if fitter.profile.name == "IWCD":
        from .iwcd_pipeline import installed as iwcd

        with iwcd(fitter, absolute_yield=absolute_yield):
            yield
        return
    if search is None:
        raise ValueError("WCTE transport requires an explicit fitting search")
    fitted_source = search.fitted_source
    with ExitStack() as stack:
        enter = stack.enter_context
        enter(fitter.arithmetic())
        enter(patch.object(final_fit, "FinalObjective", WCTEObjective))
        for context in (joint_seed(), timing(fitter)):
            enter(context)
        enter(patch.object(fitter.optics.reference[True], "quadrature", InteractionQuadrature(3, 24, 4)))
        if fitted_source:
            selected = WCTEObjective
            enter(fine_pose())
        else:
            projected = enter(source_model(fitter, WCTEObjective))
            selected = enter(fixed_source(projected))
        for context in (
            primary_only(), indexed_return(), path_boundaries(), return_geometry(), charge_prefix(), charge_tables(),
            charge_adjoint(fitter.optics.compiler), fixed_windows(), count_expansion(fitter)
        ):
            enter(context)
        enter(numerical_context())
        parent = cached_parent(selected)
        options = dict(search=search, objective=complete_objective)
        if fitted_source:
            options["project"] = lambda state, source: np.asarray(state).copy()
        enter(complete_fit(parent, free=not absolute_yield, **options))
        enter(native_start(updates=5))
        yield
