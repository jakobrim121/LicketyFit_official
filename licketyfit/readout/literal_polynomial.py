"""Evaluate literal photon fields with the existing bounded polynomial kernel.

All literal atoms remain. The native polynomial evaluator already reverts per PMT to the literal count recurrence if its
error bound is insufficient. No timing grid, photon truncation, or likelihood tolerance changes.
"""

from contextlib import contextmanager
from unittest.mock import patch

_enabled = True

@contextmanager
def installed():
    from licketyfit.readout.amplitude import AmplitudeLikelihood

    original = AmplitudeLikelihood.__init__
    statistics = dict(literal_bases=0)

    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if _enabled and self.exact and self.threshold == 0.0:
            self.exact = False
            statistics["literal_bases"] += 1

    with patch.object(AmplitudeLikelihood, "__init__", initialize):
        yield statistics
