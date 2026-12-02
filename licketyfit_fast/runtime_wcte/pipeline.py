"""Accepted WCTE search: one bounded update after ordinary initialization."""
import numpy as np
from licketyfit.correlated.bounded_search import search

class WCTESearch:
    """Keep the fitted axes, update budget and per-fit trace together."""
    def __init__(self, updates=1, *, fitted_source=False):
        self.updates, self.fitted_source = updates, fitted_source
        self.uncertainties = False
        self.records = {}

    def __call__(self, objective, initial):
        state = np.asarray(initial)
        axes = (
            np.arange(len(state)) if self.fitted_source else np.r_[np.arange(32),
                                                                   [38] if len(state) == 39 else []].astype(int)
        )
        last = {}
        information = search(
            objective, state, lambda step, result: last.update(result), updates=self.updates, axes=axes,
            uncertainties=self.uncertainties
        )
        key = tuple(last["state"])
        self.records[key] = dict(
            last, requested_updates=self.updates, native_policy="cheap",
            source_coordinates="fitted" if self.fitted_source else "fixed_zero"
        )
        result = dict(last, rounds=[], metric_gradient=None)
        if information is not None:
            result["uncertainty_information"] = information
        return result
