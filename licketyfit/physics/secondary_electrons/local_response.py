"""Cheap derivatives of the expensive source covariance solution.

Every scored track still solves the complete physical source law. Only the tiny range/loss derivative probes use this
local linear response. A physical lookup table supplies slopes when it agrees with the exact center. Otherwise, measure
slopes every third call and update them between calls using the change between two exactly solved centers (a Broyden
secant update).
"""

from functools import lru_cache
from licketyfit.physics.energy_loss.collision_process import physics_data
from scipy.interpolate import RectBivariateSpline
import numpy as np

KEYS = ("field_coefficients", "tail_field_values", "residual_amplitude_variance")
SCALES = np.array([1000.0, 1.0])  # millimeters and dimensionless loss coordinate

def pack(parameters):
    return np.concatenate([np.asarray(parameters[key]).ravel() for key in KEYS])

def physical_map():
    return _physical_map(physics_data())

@lru_cache(maxsize=4)
def _physical_map(data):
    """A detector-independent table of exact source solves; no fitted events."""
    path = data / "source_derivative_map.npz"
    with np.load(path) as data:
        ranges, losses, values = data["ranges_mm"], data["losses"], data["values"]
    values[:, :, -1] = np.log(values[:, :, -1])
    splines = [RectBivariateSpline(np.log(ranges), losses, values[:, :, k], s=0) for k in range(45)]
    return ranges, losses, splines

def table_derivative(x, center):
    ranges, losses, splines = physical_map()
    radius, loss = x
    if not (ranges[0] <= radius <= ranges[-1] and losses[0] <= loss <= losses[-1]):
        return None
    log_range = np.log(radius)
    value = np.array([s.ev(log_range, loss) for s in splines])
    value[-1] = np.exp(value[-1])
    if (np.max(abs(value[:44] - center[:44])) > 5e-4 or abs(value[-1] / center[-1] - 1) > 0.005):
        return None
    derivative = np.array([[s.ev(log_range, loss, dx=1) / radius, s.ev(log_range, loss, dy=1)] for s in splines])
    derivative[-1] *= value[-1]
    return derivative * SCALES if np.isfinite(derivative).all() else None

class LocalResponse:
    def __init__(self, statistics):
        self.statistics = statistics
        self.calls = 0

    def update(self, range_mm, loss):
        x = np.array([range_mm, loss])
        center = self.statistics.parameters(*x)
        value = pack(center)
        delta = None if self.calls == 0 else (x - self.x) / SCALES
        refresh = self.calls % 3 == 0 or np.any(abs(delta) > [0.3, 0.8])
        # Match the fast fitter: prefer the tabulated derivative only when its value agrees with this freshly solved
        # physical center.
        jacobian = table_derivative(x, value)
        if jacobian is not None:
            pass
        elif refresh:
            jacobian = np.empty((len(value), 2))
            for axis, step in enumerate((0.001, 0.00001)):
                trial = x.copy()
                trial[axis] += step
                jacobian[:, axis] = (pack(self.statistics.parameters(*trial)) - value) / (step / SCALES[axis])
        else:
            jacobian = self.jacobian.copy()
            distance = delta @ delta
            if distance > 1e-18:
                jacobian += (np.outer(value - self.value - jacobian @ delta, delta) / distance)
        self.x, self.center, self.value, self.jacobian = x, center, value, jacobian
        self.calls += 1

    def parameters(self, range_mm, loss):
        delta = (np.array([range_mm, loss]) - self.x) / SCALES
        if np.max(abs(delta)) > 1e-4:
            raise ValueError("Local source response used outside a derivative probe")
        values = self.value + self.jacobian @ delta
        result, start = dict(self.center), 0
        for key in KEYS:
            original = np.asarray(self.center[key])
            value = values[start:start + original.size].reshape(original.shape)
            result[key] = float(value) if original.ndim == 0 else value
            start += original.size
        if result["residual_amplitude_variance"] <= 0:
            raise ValueError("Local source response gives nonpositive amplitude variance")
        return result
