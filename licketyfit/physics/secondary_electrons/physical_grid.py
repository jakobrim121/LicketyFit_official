"""Interpolate physical covariance closures; retain their exact mean light.

The table is generated without events from the native collision model. Only three covariance fields, one amplitude and
six azimuth coefficients are tabulated. The visible/tail coupling is reconstructed algebraically, preserving its zero
cross covariance. Unsupported neighborhoods use the original solve.
"""

from functools import lru_cache
import numpy as np
from .local_response import SCALES

def polynomial_weights(nodes, x):
    weights, slopes = [], []
    for j in range(4):
        others = [k for k in range(4) if k != j]
        denominator = np.prod([nodes[j] - nodes[k] for k in others])
        weights.append(np.prod([x - nodes[k] for k in others]) / denominator)
        slopes.append(sum(np.prod([x - nodes[k] for k in others if k != m]) for m in others) / denominator)
    return np.asarray(weights), np.asarray(slopes)

class PhysicalGrid:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.ranges, self.losses = data["log_ranges"], data["losses"]
            self.values, self.valid = data["values"], data["valid"]
            self.tail = float(data["tail_log_second"])
        shape = (len(self.ranges), len(self.losses))
        if (
            self.values.shape != (*shape, 37) or self.valid.shape != shape or self.tail <= 0
            or not np.all(np.diff(self.ranges) > 0) or not np.all(np.diff(self.losses) > 0)
            or not np.isfinite(self.values[self.valid]).all()
        ):
            raise ValueError("Invalid physical source grid")

    @lru_cache(maxsize=64)
    def response(self, range_mm, loss):
        radius = np.log(range_mm)
        if not (self.ranges[0] <= radius <= self.ranges[-1] and self.losses[0] <= loss <= self.losses[-1]):
            return None
        i = int(np.clip(np.searchsorted(self.ranges, radius) - 2, 0, len(self.ranges) - 4))
        j = int(np.clip(np.searchsorted(self.losses, loss) - 2, 0, len(self.losses) - 4))
        if not self.valid[i:i + 4, j:j + 4].all():
            return None
        wr, dr = polynomial_weights(self.ranges[i:i + 4], radius)
        wl, dl = polynomial_weights(self.losses[j:j + 4], loss)
        block = self.values[i:i + 4, j:j + 4]
        value = np.einsum("i,j,ijk->k", wr, wl, block)
        jacobian = (
            np.column_stack((np.einsum("i,j,ijk->k", dr, wl, block) / range_mm, np.einsum("i,j,ijk->k", wr, dl, block)))
            * SCALES
        )
        V, T = np.exp(value[30]), self.tail
        root = np.sqrt(V + T)
        g = V * T / (V + T)
        fields = np.zeros((4, 2, 5))
        fields[:3] = value[:30].reshape(3, 2, 5)
        fields[3, 0, 0] = -V / root
        tail = np.r_[np.zeros(3), T / root]
        variance = np.expm1(g)
        response = np.zeros((45, 2))
        response[:30] = jacobian[:30]
        dV = V * jacobian[30]
        response[30] = -(T + V / 2) / root**3 * dV
        response[43] = -0.5 * T / root**3 * dV
        response[44] = np.exp(g) * (T / (V + T))**2 * dV
        if (not np.isfinite(response).all() or not np.isfinite(fields).all() or variance <= 0):
            return None
        parameters = dict(
            field_coefficients=fields, tail_field_values=tail, residual_amplitude_variance=variance,
            interpolated_physical_covariance=True
        )
        parameters["azimuth_coefficients"] = value[31:37]
        return parameters, response
