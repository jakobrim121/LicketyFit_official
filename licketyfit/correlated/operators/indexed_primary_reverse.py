"""Indexed fixed-grid wall reverse, using the common moment adjoint."""

from contextlib import contextmanager
from unittest.mock import patch

from licketyfit.readout.wall_pullback import make_wall_pullback

receiver_vjp, wall_vjp = make_wall_pullback(0.5, reuse_forward=True, indexed=True)

@contextmanager
def installed():
    from licketyfit.inference import optical_adjoint

    original = optical_adjoint.wall_vjp

    def reverse(*args):
        return wall_vjp(*args) if args[8] == 257 else original(*args)

    with patch.object(optical_adjoint, "wall_vjp", reverse):
        yield
