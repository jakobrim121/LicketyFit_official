"""Differentiate angular weights without storing three full ray Jacobians.

The source frame is (tangent, transverse x, transverse y). A moving source changes both the ray direction and this
frame. Contract their three angular derivatives immediately, keeping one source × receiver × parameter array.
"""

import math
import numpy as np
from numba import njit

def log_jacobian(geometry, receivers, anchor, coordinates, slopes):
    position, tangent, dposition, dtangent = geometry
    first = np.cross(tangent, anchor)
    norm = np.linalg.norm(first, axis=1)
    first /= norm[:, None]
    dfirst = np.cross(dtangent.transpose(0, 2, 1), anchor).transpose(0, 2, 1)
    dfirst = (dfirst - first[:, :, None] * np.einsum("si,sik->sk", first, dfirst)[:, None, :]) / norm[:, None, None]
    second = np.cross(tangent, first)
    dsecond = (
        np.cross(dtangent.transpose(0, 2, 1), first[:, None]) + np.cross(tangent[:, None], dfirst.transpose(0, 2, 1))
    ).transpose(0, 2, 1)
    frames = np.stack((tangent, first, second), axis=1)
    derivatives = np.stack((dtangent, dfirst, dsecond), axis=1)
    shifts = np.einsum("sik,sfi->sfk", dposition, frames)
    return _contract(position, receivers, dposition, derivatives, shifts, coordinates, slopes)

@njit(cache=True)
def _contract(position, receivers, dposition, dframes, shifts, coordinates, slopes):
    columns = dposition.shape[-1]
    result = np.empty((len(position), len(receivers), columns))
    for source in range(len(position)):
        for receiver in range(len(receivers)):
            dx = receivers[receiver, 0] - position[source, 0]
            dy = receivers[receiver, 1] - position[source, 1]
            dz = receivers[receiver, 2] - position[source, 2]
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            rx, ry, rz = dx / distance, dy / distance, dz / distance
            for column in range(columns):
                dr = -(
                    rx * dposition[source, 0, column] + ry * dposition[source, 1, column] +
                    rz * dposition[source, 2, column]
                )
                value = 0.0
                for frame in range(3):
                    # d(ray.frame) = -(dsource.frame + projection*dr)/r
                    #                + ray.dframe.
                    projection = coordinates[frame][source, receiver]
                    derivative = (-shifts[source, frame, column] - projection * dr) / distance
                    derivative += (
                        rx * dframes[source, frame, 0, column] + ry * dframes[source, frame, 1, column] +
                        rz * dframes[source, frame, 2, column]
                    )
                    value += slopes[frame][source, receiver] * derivative
                result[source, receiver, column] = value
    return result
