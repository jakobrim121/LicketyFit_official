"""Construct the WCTE source-shape and residual-scattering policy."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

@contextmanager
def installed(parent):
    from licketyfit.inference import final_fit

    class Controlled(parent):
        def __init__(self, fitter, *args, **kwargs):
            assert fitter.profile.name in ("WCTE", "IWCD")
            super().__init__(fitter, *args, **kwargs)

        @staticmethod
        def projected(state):
            result = np.asarray(state, dtype=float).copy()
            result[32:] = 0.0
            return result

        def calculate(self, state, **kwargs):
            return super().calculate(self.projected(state), **kwargs)

        def light(self, state, **kwargs):
            return super().light(self.projected(state), **kwargs)

        def amplitude_prior(self, state, source_parameters=None):
            return super().amplitude_prior(self.projected(state), source_parameters)

        def gradient(self, state, iteration, *, navigation):
            gradient, jacobian, *rest = super().gradient(self.projected(state), iteration, navigation=navigation)
            gradient[32:] = 0.0
            jacobian[:, 32:] = 0.0
            return gradient, jacobian, *rest

    original_initial = final_fit.initial_state

    def initial_state(*args):
        chart, state = original_initial(*args)
        return chart, Controlled.projected(state)

    with patch.object(final_fit, "FinalObjective", Controlled), patch.object(final_fit, "initial_state", initial_state):
        yield Controlled
