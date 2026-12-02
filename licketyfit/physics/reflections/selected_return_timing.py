"""WCTE return timing with unchanged source moments and photon mass."""

import numpy as np
from ..secondary_electrons.electron_timing import make_histogram

def receiver_rows(array, active):
    """Contiguous receiver selections need a view, not a large copy."""
    if len(active) and np.array_equal(active, np.arange(active[0], active[0] + len(active))):
        return np.ascontiguousarray(array[active[0]:active[0] + len(active)])
    return np.ascontiguousarray(array[active])

histogram = make_histogram(sparse=True)
