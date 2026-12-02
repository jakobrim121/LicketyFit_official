"""Select the IWCD wall-light pullback within the correlated fit scope."""

from contextlib import contextmanager
from unittest.mock import patch
from licketyfit_fast.runtime_iwcd.primary_wall_reverse import wall_vjp

@contextmanager
def installed():
    from licketyfit.inference import optical_adjoint

    with patch.object(optical_adjoint, "wall_vjp", wall_vjp):
        yield
