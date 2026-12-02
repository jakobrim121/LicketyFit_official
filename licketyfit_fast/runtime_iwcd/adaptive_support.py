"""Restart a complete increment with more count support when its bound fails.

Only the numerical count-support error triggers growth. Every retry rebuilds the event and objective and restarts from
the same observed native fit. No previous score, gradient, or line-search history crosses a response table. The existing
probability/moment bounds and all physical laws are unchanged.
"""

from contextlib import contextmanager, ExitStack
from dataclasses import replace
from unittest.mock import patch
import numpy as np

class CountSupportRequired(Exception):
    """Bypass ordinary invalid-geometry/backtracking handling."""

@contextmanager
def expose_support_errors():
    import licketyfit.correlated.operators.correlated_charge as correlated_charge
    from licketyfit.correlated import iwcd_posterior as iwcd_objective, iwcd_charge_adjoint

    def wrap(function):
        def guarded(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except ValueError as error:
                if str(error) == "Insufficient count support for correlated rate":
                    raise CountSupportRequired(str(error)) from error
                raise

        return guarded

    with ExitStack() as stack:
        for module in (correlated_charge, iwcd_objective):
            stack.enter_context(patch.object(module, "conditional_rows", wrap(module.conditional_rows)))
        stack.enter_context(patch.object(iwcd_charge_adjoint, "count_moments", wrap(iwcd_charge_adjoint.count_moments)))
        yield

def increment(
    fitter, prepared_hits, chart, initial, updates, *, minimum_cap=None, after_fit=None, transform_objective=None,
    fixed_rows=(5, 31), uncertainties=False
):
    from licketyfit.correlated.iwcd_posterior import objective
    from licketyfit.correlated.iwcd_pipeline import IWCDObjective
    from licketyfit.inference import final_fit
    from licketyfit.correlated.bounded_search import search

    original = fitter.profile
    first = original.response.count_cap if minimum_cap is None else minimum_cap
    caps = sorted(set([first] + [cap for cap in (512, 1024, 2048) if cap > first]))
    attempts = []
    try:
        with expose_support_errors():
            for cap in caps:
                fitter.profile = replace(original, response=replace(original.response, count_cap=cap))
                _, event = fitter._event(*prepared_hits)
                obj = objective(IWCDObjective, fitter, event, chart, free=False)
                last = {}
                try:
                    metric = []
                    active, start = (obj, np.asarray(initial)) if transform_objective is None else (
                        transform_objective(obj, np.asarray(initial))
                    )
                    information = search(
                        active, start, lambda step, fit: last.update(fit), updates=updates,
                        metric_listener=metric.append if after_fit is not None else None, fixed_rows=fixed_rows,
                        uncertainties=uncertainties
                    )
                    estimates = final_fit.estimates(obj, last["state"])
                    attempts.append(dict(cap=cap, status="complete"))
                    result = dict(last, estimates=estimates, count_support_attempts=attempts)
                    if after_fit is not None:
                        reporting = {} if information is None else {"information": information}
                        result["delayed_stop"] = after_fit(obj, last["state"], estimates, metric[0], **reporting)
                    if information is not None and "uncertainty" not in result.get("delayed_stop", {}):
                        from licketyfit.inference.uncertainty import from_correlated

                        result["uncertainty"] = from_correlated(
                            active, last["state"], estimates, information,
                            stop_information=getattr(active, "stop_information", None)
                        )
                    return result
                except CountSupportRequired as error:
                    attempts.append(dict(cap=cap, status="support_retry", reason=str(error)))
            raise CountSupportRequired("Count support still insufficient after bounded retries: " + repr(attempts))
    finally:
        fitter.profile = original
