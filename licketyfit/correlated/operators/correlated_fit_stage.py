"""WCTE correlated stage with an explicit search and brightness policy.

The ordinary initialization supplies the track and direction chart. This stage constructs the complete correlated
likelihood and delegates its search. Yield OFF adds one unpenalized global brightness coordinate.
"""

from contextlib import contextmanager
from copy import copy
from unittest.mock import patch

import numpy as np

from licketyfit.correlated.operators.source_coordinate_policy import projected
from licketyfit.inference import final_fit
from licketyfit.readout.selected_fixed import kernel

@contextmanager
def installed(parent, *, free, search, objective, project=projected):
    import licketyfit.fitter as controller

    original = controller.refine_final

    def refine(fitter, response, initializer, seed):
        if (fitter.profile.name not in ("WCTE", "IWCD") or fitter.optics.material.particle != "muon"):
            return original(fitter, response, initializer, seed)
        chart, state = final_fit.initial_state(initializer, seed, fitter.optics.material)
        state = project(state, "zero")
        event = response
        if free:
            old = parent(fitter, response, chart)
            _, basis, _, _ = old.calculate(state)
            nodes, probability = basis.quadrature
            brightness = float(probability @ np.array([basis.one(float(a))[1] for a in nodes]))
            event = copy(response)
            event.fixed_light_scale = float(fitter.profile.refined_light_scale)
            event.selection_checks = dict(event.selection_checks)
            # The established reference is constructed in fixed-scale mode, even when brightness is an additional free
            # coordinate.
            event.fixed_selected_kernel = kernel(fitter.optics.compiler)
            state = np.r_[state, np.log(brightness / event.fixed_light_scale)]
            del basis, old
        complete = objective(parent, fitter, event, chart, free=free)
        fitted = search(complete, state)
        endpoint = fitted["state"]
        estimates = (complete.reported_estimates(endpoint) if free else final_fit.estimates(complete, endpoint))
        result = dict(
            state=endpoint[:38].tolist(), research_state=endpoint.tolist(), estimates=estimates,
            posterior_nll=fitted["nll"], initial_nll=fitted["initial_nll"], amplitude=complete.calculate(endpoint)[3],
            trace=[], convergence_search=fitted["rounds"], metric_gradient=fitted["metric_gradient"],
            seed_direction=chart.anchor.tolist(), invalid_trials=complete.invalid,
            score_scope="Complete frozen correlated_zero likelihood", truth_used=False
        )
        if "uncertainty_information" in fitted:
            from licketyfit.inference.uncertainty import from_correlated

            result["uncertainty"] = from_correlated(complete, endpoint, estimates, fitted["uncertainty_information"])
        return result, chart

    with patch.object(controller, "refine_final", refine):
        yield
