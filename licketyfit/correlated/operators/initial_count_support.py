"""Avoid building a photon-count table that the existing gate will reject.

The original readout starts at 64 counts and doubles its support as needed. Use the same Poisson-tail check at the known
mean to choose that first size. All later probability and moment bounds remain in the original readout.
"""

from contextlib import contextmanager
import math
from unittest.mock import patch

import numpy as np
import licketyfit.correlated.operators.bounded_charge_readout as bounded
import licketyfit.correlated.operators.selected_correlated_posterior as fast

class SizedCharge(bounded.BoundedCharge):
    def prefix(self, width):
        if self.prefix_builds == 0:
            offsets, packed = self.inputs[:2]
            starts = offsets[:-1][np.diff(offsets) > 0]
            mean = self.readout_scale * np.max(packed[0, starts] + packed[2, starts], initial=0.0)
            while width < self.full_width and mean > 0.0:
                log_tail = ((width * math.log(mean) - math.lgamma(width + 1) -
                             math.log1p(-mean / (width + 1))) if mean < width else math.inf)
                if log_tail <= math.log(1e-12):
                    break
                width = min(2 * width, self.full_width)
        return super().prefix(width)

@contextmanager
def installed():
    with patch.object(bounded, "BoundedCharge", SizedCharge), patch.object(fast, "BoundedCharge", SizedCharge):
        yield
