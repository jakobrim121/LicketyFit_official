"""Skip derivatives only for source coordinates already fixed by the model.

The ordinary fixed-source objective computes six electron-shape derivatives and then discards them. Return their known
zeros instead. Photon transport, the six-coordinate projection, all active derivatives and the scored model remain
unchanged. The context accepts only an explicitly projected parent.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

def zeros(basis, gradient, optical, amplitude=None):
    rows = len(basis.light.raw_charge) + basis.na
    jacobian = np.zeros((rows, 6)) if amplitude is not None else None
    return np.zeros(6), jacobian

@contextmanager
def installed(parent):
    from licketyfit.inference import final_fit, final_objective

    probe = np.arange(38, dtype=float) + 1.0
    expected = np.r_[probe[:32], np.zeros(6)]
    assert np.array_equal(parent.projected(probe), expected)

    class FixedSource(parent):
        def gradient(self, state, iteration, *, navigation):
            assert self.fitter.profile.name in ("WCTE", "IWCD")
            with patch.object(final_objective, "source_derivatives", zeros):
                return super().gradient(state, iteration, navigation=navigation)

    with patch.object(final_fit, "FinalObjective", FixedSource):
        yield FixedSource
