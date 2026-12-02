"""Use a fine feasible stencil for the WCTE receiver geometry map."""

from contextlib import contextmanager
from unittest.mock import patch
from licketyfit.inference import pose_derivatives
from licketyfit.trajectory.transverse_frame import stable_frame

@contextmanager
def installed():
    original = pose_derivatives.extend

    def extend(light, chart, state, path):
        extended, receiver = original(light, chart, state, path)
        optics, fixed = light.wall.optics, light.model.fixed
        assert optics.profile.name in ("WCTE", "IWCD")
        receiver = receiver.copy()
        for axis in range(5):
            step = 1e-4 if axis < 3 else 2e-7
            points = []
            for sign in (1.0, -1.0):
                shifted = dict(fixed)
                if axis < 3:
                    shifted["start"] = fixed["start"].copy()
                    shifted["start"][axis] += sign * step
                else:
                    coordinates = state[3:5].copy()
                    coordinates[axis - 3] += sign * step
                    shifted.update(zip(("direction", "e1", "e2"), stable_frame(chart.direction(*coordinates))))
                points.append(optics.primary(shifted).position)
            receiver[:, :, axis] = (points[0] - points[1]) / (2 * step)
        return extended, receiver

    with patch.object(pose_derivatives, "extend", extend):
        yield
