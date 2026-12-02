"""Skip a general timing cache that the fixed-scale readout discards.

The fixed-scale readout builds its own smaller cache on its first call. Building the general cache beforehand changes no
probabilities: that cache is immediately replaced. Keep the general path for the initial free-yield normalization, which
still uses it.
"""

from contextlib import contextmanager
from unittest.mock import patch

from licketyfit.readout.selected_amplitude import SelectedLikelihood

@contextmanager
def installed(*, enabled=True):
    original = SelectedLikelihood.prepare_window_cache
    record = dict(skipped_general_caches=0, retained_general_caches=0)

    def prepare(self):
        if hasattr(self.event, "fixed_selected_kernel"):
            record["skipped_general_caches"] += 1
            return
        record["retained_general_caches"] += 1
        return original(self)

    if enabled:
        with patch.object(SelectedLikelihood, "prepare_window_cache", prepare):
            yield record
    else:
        yield record
