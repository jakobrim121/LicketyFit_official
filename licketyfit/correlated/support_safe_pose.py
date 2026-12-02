"""Complete-score pose derivatives when molecular timing support changes.

Only the explicitly reported exceptional molecular-pose branch is replaced. The ordinary reverse derivative and
navigation metric remain untouched. The central scalar difference includes all amplitude, charge, timing and covariance
terms. No truth, output calibration or likelihood change enters.
"""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np

@contextmanager
def installed(posterior_type=None):
    if posterior_type is None:
        from .wcte_transfer import Shared as posterior_type
    from licketyfit.inference.final_objective import SCALES

    original = posterior_type.gradient

    def gradient(self, state, iteration, *, navigation):
        result = list(original(self, state, iteration, navigation=navigation))
        reasons = result[4].get("fallbacks", [])
        if not any("Molecular pose stencil needs a fallback" in reason for reason in reasons):
            return tuple(result)
        result[0] = result[0].copy()
        used = []
        for axis in range(5):
            step = float(SCALES[axis]) * 1e-5
            for _ in range(6):
                high = np.array(state, copy=True)
                low = np.array(state, copy=True)
                high[axis] += step
                low[axis] -= step
                plus = self.scalar(high)
                minus = self.scalar(low)
                if np.isfinite(plus) and np.isfinite(minus) and max(plus, minus) < 1e29:
                    break
                step *= 0.5
            else:
                raise ValueError("No feasible central molecular-support pose derivative")
            result[0][axis] = (plus - minus) / (2 * step)
            used.append(dict(axis=axis, step=step))
        result[4] = dict(result[4], central_scalar_molecular_pose=used)
        return tuple(result)

    with patch.object(posterior_type, "gradient", gradient):
        yield
