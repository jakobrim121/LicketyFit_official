"""Shared rate fluctuations and physical gradients with WCTE readout.

The free-brightness class adds an unpenalized global light scale. Both use the same primary/electron transport, source
priors and module-return model.
"""

from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from licketyfit.correlated.operators.optical_gradient_objective import TransportGradient, FreeBrightnessTransport
from licketyfit.correlated.operators.coarse_amplitude_navigation import QuadratureView as QuadratureView

class Shared(TransportGradient):
    defer_range_gradient = True
    reverse_covariance_bends = True
    reverse_covariance_pose = True

class Free(FreeBrightnessTransport):
    posterior_type = Shared

def transfer_objective(parent, fitter, event, chart, *, free):
    return (Free if free else Shared)(parent, fitter, event, chart, law="correlated")

@contextmanager
def numerical_context():
    from .visible_pose import installed as visible_pose
    from .support_safe_pose import installed as safe_pose
    from .track_interpolation import installed as interpolation
    from .optical_reuse import installed as optics
    from .path_reverse import direct_factors
    import licketyfit.correlated.operators.selected_correlated_posterior as fast_correlated_amplitude

    with ExitStack() as stack:
        stack.enter_context(visible_pose())
        stack.enter_context(safe_pose())
        stack.enter_context(interpolation())
        stack.enter_context(optics())
        stack.enter_context(patch.object(fast_correlated_amplitude, "direct_factors", direct_factors))
        yield
