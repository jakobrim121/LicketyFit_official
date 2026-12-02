"""Reuse an identical ordinary likelihood at the two-stage handoff.

The key includes the live event and chart, physics services, integration rule, normalization, optical resolution and all
physical coordinates. Frozen fields and literal diagnostics bypass reuse. Both users rebuild their own correlated
corrections and retain the same scoped posterior-weight patches as before.
"""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np

@contextmanager
def installed(*, verify=False):
    from licketyfit.inference.final_objective import FinalObjective

    original = FinalObjective.calculate
    saved = {}
    record = dict(hits=0, checked=0, misses=0, max_score_difference=0.0, maximum_cache_entries=4)

    def calculate(self, state, *, order=32):
        ownkey = (tuple(state), order)
        if self.background is not None or self.literal or ownkey in self.cache:
            return original(self, state, order=order)
        key = (
            id(self.fitter), id(self.event), id(self.chart), id(self.statistics), id(self.fields), id(self.wall),
            id(self.kernels), self.literal, self.timing_bins, self.evaluator.angular_order,
            getattr(self.event, "fixed_light_scale",
                    None), getattr(self.fitter, "amplitude_nodes",
                                   8), getattr(self.fitter, "amplitude_proposal_steps",
                                               2), getattr(self.fitter, "eager_window_cache", False), ownkey
        )
        if key not in saved:
            result = original(self, state, order=order)
            # Strong references prevent ID reuse between events or charts.
            saved[key] = (self.event, self.chart, result)
            record["misses"] += 1
            while len(saved) > 4:
                saved.pop(next(iter(saved)))
            return result
        record["hits"] += 1
        result = saved[key][2]
        if verify:
            fresh = original(self, state, order=order)
            difference = abs(fresh[0] - result[0])
            record["max_score_difference"] = max(record["max_score_difference"], float(difference))
            if difference != 0.0 or fresh[2] != result[2]:
                raise ValueError("Handoff score/amplitude changed")
            for name in ("packed", "raw_charge", "delta", "totals", "reflected", "norm", "offsets", "response"):
                if not np.array_equal(getattr(fresh[1], name), getattr(result[1], name)):
                    raise ValueError("Handoff readout changed: " + name)
            for x, y in zip(fresh[1].quadrature, result[1].quadrature):
                if not np.array_equal(x, y):
                    raise ValueError("Handoff posterior quadrature changed")
            record["checked"] += 1
        self.cache[ownkey] = result
        while len(self.cache) > 4:
            self.cache.pop(next(iter(self.cache)))
        return original(self, state, order=order)

    with patch.object(FinalObjective, "calculate", calculate):
        yield record
