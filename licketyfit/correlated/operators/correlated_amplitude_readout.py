"""Selected-charge marginal at a specified secondary-electron amplitude.

Pool the existing fixed and electron atom masses without changing arrival times. Use the original fixed light scale at
every amplitude. The rate Jacobian currently contains primary light only.
"""

import numpy as np

from licketyfit.readout.selected_window_cache import prepare_fixed_windows

def window_cache(basis):
    return prepare_fixed_windows(
        basis.offsets, basis.packed, basis.event.charge, basis.event.times, basis.relocation[1] * np.sqrt(2 * np.pi),
        basis.event.prompt_lower, basis.event.prompt_upper, basis.tables[0], basis.tables[3]
    )
