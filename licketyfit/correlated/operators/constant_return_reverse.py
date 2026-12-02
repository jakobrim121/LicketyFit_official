"""Reuse one adjoint when a whole photon group has the same readout weight.

No photons are removed. A constant mass score has zero timing derivative, so its contribution can be summed once per
wall patch. Resolved groups keep the original timing and moment derivatives.
"""

from contextlib import contextmanager
from unittest.mock import patch

import licketyfit.correlated.operators.continuous_return_timing as electron
from licketyfit.correlated.operators.indexed_primary_reverse import receiver_vjp
from licketyfit.readout.wall_pullback import make_wall_transport_pullback

electron_reverse = electron.make_reverse(pooled=True)

primary_reverse = make_wall_transport_pullback(receiver_vjp, constant_groups=True)

@contextmanager
def installed():
    from licketyfit.inference import optical_adjoint

    original = optical_adjoint.wall_vjp

    def reverse(*args):
        return primary_reverse(*args) if args[8] == 257 else original(*args)

    with patch.object(optical_adjoint, "wall_vjp", reverse), patch.object(electron, "reverse", electron_reverse):
        yield
