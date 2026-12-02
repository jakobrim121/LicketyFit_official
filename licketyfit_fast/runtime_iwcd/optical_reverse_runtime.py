"""Reverse the native scalar optical derivative while preserving navigation.

Use the qualified candidate chain rule on the original native forward model. The forward likelihood and navigation
metric remain unchanged.
"""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np

def wall_pullback(light, geometry, gradient, optical):
    from licketyfit.inference import bending_derivatives as reference

    sources = len(geometry[0])
    eye = np.broadcast_to(np.eye(3), (sources, 3, 3))
    zero = np.zeros_like(eye)
    local = (geometry[0], geometry[1], np.concatenate((eye, zero), axis=2), np.concatenate((zero, eye), axis=2))
    mass, time, _ = reference.electron_wall_tangents(light, local)
    score = (gradient["raw_charge"] + gradient["delta"]).copy()
    score[light.model.active] += gradient["reflected"][1]
    weights = optical["electron_light"] + (light.wall.grouped.transfer @ score)[None, :]
    local_score = np.einsum("spk,sp->sk", mass, weights) + np.einsum("spk,sp->sk", time, optical["electron_time"])
    return np.einsum("si,sik->k", local_score[:, :3],
                     geometry[2]) + np.einsum("si,sik->k", local_score[:, 3:], geometry[3])

@contextmanager
def installed():
    from licketyfit.inference import final_objective, bending_derivatives
    from licketyfit.correlated import direct_reverse

    original = final_objective.bending_derivatives

    def derivatives(basis, gradient, optical, amplitude=None, pose=None):
        if amplitude is not None or not basis.light.fields.statistics.fast_iwcd:
            return original(basis, gradient, optical, amplitude, pose)
        return direct_reverse.derivatives(basis, gradient, optical, None, pose)

    with patch.object(bending_derivatives, "electron_wall_pullback", wall_pullback,
                      create=True), patch.object(final_objective, "bending_derivatives", derivatives):
        yield
