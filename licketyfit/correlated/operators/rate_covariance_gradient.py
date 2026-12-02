"""Test one-sided covariance derivatives using an already computed centre.

The scored covariance is unchanged. Its central weighted derivative is available from the charge calculation, so a
single small physical probe can replace a positive/negative pair. This numerical approximation needs gradient and
matched-fit checks before use. Range retains its separate symmetric rule.
"""

from unittest.mock import patch

import numpy as np

from licketyfit.correlated.operators.posterior_gradients import PosteriorGradient
from licketyfit.correlated.operators.contracted_rate_response import rate_contract
from licketyfit.inference.final_objective import SCALES

def gradient(self, state, iteration, *, navigation):
    if getattr(self, "fixed_rate_response", False):
        return PosteriorGradient.gradient(self, state, iteration, navigation=navigation)
    saved = {}
    original = self.charge_reverse

    def remember(basis, data):
        result = original(basis, data)
        saved.update(weights=result[2], model=basis.model, center=float(np.sum(result[2] * data["factors"])))
        return result

    with patch.object(self, "charge_reverse", remember), patch.object(self, "fixed_rate_response", True, create=True):
        result = list(PosteriorGradient.gradient(self, state, iteration, navigation=navigation))
    fallback = set(result[4].get("complete_score_fallback_axes", []))
    reverse_axes = set()
    reverse_fallback = None
    if getattr(self, "reverse_covariance_bends", False):
        try:
            if getattr(self, "reverse_covariance_pose", False):
                from licketyfit.correlated.covariance_reverse import bend_pose_hvp

                response = bend_pose_hvp(self, state, saved["weights"], saved["model"])
                if not np.isfinite(response).all():
                    raise ValueError("Nonfinite combined covariance derivative")
                bend_response = response[:24]
                for axis in range(5):
                    if axis not in fallback:
                        result[0][axis] += response[24 + axis]
                        reverse_axes.add(axis)
            else:
                from licketyfit.correlated.path_reverse import bend_hvp

                bend_response = bend_hvp(self, state, saved["weights"], saved["model"])
            if not np.isfinite(bend_response).all():
                raise ValueError("Nonfinite reverse covariance derivative")
            for axis in range(7, 31):
                if axis not in fallback:
                    result[0][axis] += bend_response[axis - 7]
                    reverse_axes.add(axis)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            reverse_fallback = str(error)
    # TransportGradient computes range from two symmetric complete optical probes.
    for axis in list(range(5)) + list(range(7, 32)):
        if axis in fallback or axis in reverse_axes:
            continue
        step = SCALES[axis] * 1e-7
        trial = state.copy()
        trial[axis] += step
        model = saved["model"] if 7 <= axis < 31 else None
        if axis == 31:
            # The cached factor centre and a rebuilt loss hypothesis differ slightly after the range/energy round trip.
            # Keep the symmetric reference stencil on this one axis to cancel that offset.
            step = SCALES[axis] * 1e-5
            trial[axis] = state[axis] + step
            lower = state.copy()
            lower[axis] -= step
            slope = (rate_contract(self, trial, saved["weights"]) -
                     rate_contract(self, lower, saved["weights"])) / (2 * step)
        else:
            slope = (rate_contract(self, trial, saved["weights"], model) - saved["center"]) / step
        result[0][axis] += slope
    result[4] = dict(
        result[4], reverse_covariance_axes=sorted(reverse_axes), reverse_covariance_fallback=reverse_fallback,
        covariance_derivatives="forward pose/bend probes; symmetric loss probe", covariance_scaled_probe_step=1e-7
    )
    return tuple(result)
