"""Accelerate only native final scalar arbitration; preserve all fit gradients.

Per-channel polynomial error bounds retain literal recurrence fallback. Near an arbitration boundary, recompute both
scores with the original evaluator.
"""

from contextlib import contextmanager
from unittest.mock import patch
import importlib
from licketyfit.readout.literal_polynomial import installed as polynomial

@contextmanager
def installed():
    final = importlib.import_module("licketyfit.inference.final_fit")
    fitter = importlib.import_module("licketyfit.fitter")
    original = final.literal_score
    recent = []
    statistics = dict(calls=0, ambiguous_rescores=0)

    def evaluate(*args, **kwargs):
        statistics["calls"] += 1
        with polynomial():
            score = original(*args, **kwargs)
        event = args[1]
        order = args[4] if len(args) > 4 else kwargs.get("order", 32)
        timing = args[5] if len(args) > 5 else kwargs.get("timing_bins", 0)
        for prior_args, prior_kwargs, prior_score, prior_order, prior_timing in recent:
            if prior_args[1] is not event or (order, timing) != (prior_order, prior_timing):
                continue
            gap = abs(score["posterior_nll"] - prior_score["posterior_nll"])
            if min(gap, abs(gap - 1.0)) <= 1e-7:
                prior_score.update(original(*prior_args, **prior_kwargs))
                score = original(*args, **kwargs)
                statistics["ambiguous_rescores"] += 2
        recent.append((args, kwargs, score, order, timing))
        del recent[:-8]
        return score

    with patch.object(final, "literal_score", evaluate), patch.object(fitter, "literal_score", evaluate):
        yield statistics
