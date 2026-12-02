"""Spend the full optical gradient in the correlated fit after initialization."""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np

@contextmanager
def installed(updates):
    from licketyfit.inference import final_fit
    from licketyfit.inference.final_search import search as update

    def search(objective, initial, **unused):
        initial_value, basis, _, _ = objective.calculate(initial)
        inner = final_fit.FinalObjective(objective.fitter, objective.event, objective.chart, background=basis.light)
        if abs(inner.scalar(initial) - initial_value) > 1e-8:
            raise ValueError("Frozen native initializer does not match its full-field anchor")
        proposed = update(inner, initial, updates=updates, final_order=32)
        candidate = np.asarray(proposed["state"])
        value = objective.scalar(candidate)
        accepted = value < initial_value
        state = candidate if accepted else np.asarray(initial)
        final, _, _, amplitude = objective.calculate(state)
        return dict(
            state=state.tolist(), posterior_nll=final, initial_nll=initial_value, amplitude=amplitude,
            trace=proposed["trace"], scalar_calls=objective.calls + inner.calls,
            invalid_trials=objective.invalid + inner.invalid, score_scope="complete native objective",
            cheap_initializer=dict(
                inner_updates=updates, accepted=accepted, candidate_nll=value, anchor_nll=initial_value,
                full_native_gradients=0
            )
        )

    with patch.object(final_fit, "search", search):
        yield
