"""Memoize independent amplitude nodes and preserve their replay error bounds."""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np

@contextmanager
def installed():
    from licketyfit.readout.amplitude import AmplitudeLikelihood
    from licketyfit.readout.empty_charge_sum import ZeroChargeMoments

    original = AmplitudeLikelihood.nll_many
    statistics = dict(calls=0, full_hits=0, partial_hits=0, hit_nodes=0, miss_nodes=0)
    names = (
        "offsets", "totals", "packed", "response", "charge_bounds", "reflected", "raw_charge", "delta", "relocation"
    )

    def cached(self, amplitudes):
        a = np.ascontiguousarray(amplitudes, dtype=float).reshape(-1)
        # Native chooses a bounded empty-channel charge representation for a batch of at least 64 nodes. Decide using
        # the ORIGINAL batch size, never the cache-miss subset, and segregate entries across that change.
        if self.empty_charge is None and len(a) >= 64:
            self.empty_charge = ZeroChargeMoments(self)
        settings = self.event.settings
        arrays = tuple(getattr(self, n) for n in names)
        parameters = (
            self.norm, self.exact, self.threshold, self.tolerance, self.maximum_polynomial_amplitude,
            self.event.prompt_lower, self.event.prompt_upper, settings.direct_support_pe,
            int(settings.reflection_occupancy_mixture), self.empty_charge
        )
        saved = getattr(self, "_iwcd_node_cache", None)
        if (saved is None or saved[1] != parameters or not all(x is y for x, y in zip(saved[0], arrays))):
            # Retain the array objects: an allocator reusing an old id cannot accidentally validate an entry from a
            # replaced input field.
            saved = (arrays, parameters, {})
            self._iwcd_node_cache = saved
        cache = saved[2]
        keys = [x.tobytes() for x in a]
        missing = np.array([i for i, k in enumerate(keys) if k not in cache], dtype=int)
        statistics["calls"] += 1
        statistics["hit_nodes"] += len(a) - len(missing)
        statistics["miss_nodes"] += len(missing)
        if not len(missing):
            statistics["full_hits"] += 1
        elif len(missing) < len(a):
            statistics["partial_hits"] += 1
        if len(missing):
            values = original(self, a[missing])
            errors = self.last_error
            for i, v, e in zip(missing, values, errors):
                cache[keys[i]] = (float(v), float(e))
        out = np.array([cache[k][0] for k in keys])
        self.last_error = np.array([cache[k][1] for k in keys])
        # Evict only after assembling this requested vector (it can exceed the persistent limit). No underlying photon
        # or coefficient array mutates.
        while len(cache) > 512:
            cache.pop(next(iter(cache)))
        return out

    with patch.object(AmplitudeLikelihood, "nll_many", cached):
        yield statistics
