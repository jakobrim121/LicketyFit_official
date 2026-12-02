"""Use the fast charge-table kernel when a photon-count bound must grow.

The initial tables already use this kernel. Rare larger count prefixes previously fell back to the slower, unpooled
builder. Keep the same requested count support and tail checks; change only how the extra table is evaluated.
"""

from contextlib import contextmanager
import ctypes
from licketyfit.numerics.native import array_address
from pathlib import Path
from unittest.mock import patch

import numpy as np
import licketyfit.correlated.operators.bounded_charge_readout as bounded

def prefix(basis, amplitude, width, function):
    nodes = np.ascontiguousarray([amplitude], dtype=float)
    channels, atoms = len(basis.event.charge), basis.packed.shape[1]
    total, coefficients = np.zeros((channels, 1)), np.zeros((channels, width, 1))
    edge = np.ascontiguousarray(basis.tables[0][:, -1])
    arrays = (
        basis.offsets, basis.packed, basis.response, basis.event.charge, *basis.gate_cache, edge, nodes, total,
        coefficients
    )
    assert all(a.flags.c_contiguous for a in arrays)
    status = function(channels, atoms, 1, width, basis.response.shape[1], *map(array_address, arrays))
    if status:
        raise ValueError(f"Expanded native charge table failed: {status}")
    # Preserve the original NumPy arithmetic for the total-rate invariant.
    live = np.flatnonzero(np.diff(basis.offsets) > 0)
    starts, packed = basis.offsets[live], basis.packed
    canonical = np.zeros(channels)
    mass = packed[0, starts] + amplitude * packed[1, starts]
    later = packed[2, starts] + amplitude * packed[3, starts]
    canonical[live] = mass + later
    return canonical, coefficients[:, :, 0].copy()

@contextmanager
def installed(fitter, *, enabled=True):
    record = dict(expansions=0, requested_widths=[])
    if not enabled:
        yield record
        return
    assert fitter.profile.name == "WCTE"
    source = (Path(__file__).resolve().parent / "kernels/dynamic_count_tables.cpp")
    library = fitter.optics.compiler.load(source, openmp=True)
    if library is None:
        raise RuntimeError(fitter.optics.compiler.status[source.name])
    function = library.charge_tables
    function.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 11
    function.restype = ctypes.c_int
    original = bounded.BoundedCharge.prefix

    def expanded(self, width):
        # PreparedCharge calls its parent only when its existing native table is too short. Other readout paths retain
        # their own builder.
        if not hasattr(self, "basis") or not hasattr(self, "node"):
            return original(self, width)
        self.prefix_builds += 1
        record["expansions"] += 1
        record["requested_widths"].append(int(width))
        return prefix(self.basis, self.amplitude, width, function)

    with patch.object(bounded.BoundedCharge, "prefix", expanded):
        yield record
