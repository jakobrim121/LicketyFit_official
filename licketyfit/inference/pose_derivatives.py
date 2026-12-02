"""Append vertex/direction tangents to the same path used for bend derivatives.

Only the small orthonormal frame and photocathode-centroid map use central numerical differences. Photon emission, ray
transport, and wall derivatives then share one 29-column pass: 24 bends, three translations, two rotations.
"""

import numpy as np
from ..trajectory.transverse_frame import stable_frame

def extend(light, chart, state, path):
    fixed = light.model.fixed
    frame = np.column_stack([fixed[k] for k in ("direction", "e1", "e2")])
    frame_derivative, receiver_derivative = np.zeros((3, 3, 2)), np.zeros((len(light.raw_charge), 3, 5))
    optics = light.wall.optics
    exact_receiver = (getattr(optics, "exact_iwcd_receiver_pose", False) and optics.profile.use_cap_centroid)
    for axis in range(5):
        # IWCD gets receiver translations analytically below. The frame still needs direction probes.
        if exact_receiver and axis < 3:
            continue
        step = 0.001 if axis < 3 else 1e-5
        receivers, frames = [], []
        for sign in (1.0, -1.0):
            shifted = dict(fixed)
            if axis < 3:
                shifted["start"] = fixed["start"].copy()
                shifted["start"][axis] += sign * step
            else:
                coordinates = state[3:5].copy()
                coordinates[axis - 3] += sign * step
                current = stable_frame(chart.direction(*coordinates))
                shifted.update(zip(("direction", "e1", "e2"), current))
                frames.append(np.column_stack(current))
            if not exact_receiver:
                receivers.append(optics.primary(shifted).position)
        if not exact_receiver:
            receiver_derivative[:, :, axis] = (receivers[0] - receivers[1]) / (2 * step)
        if axis >= 3:
            frame_derivative[:, :, axis - 3] = (frames[0] - frames[1]) / (2 * step)
    if (not np.isfinite(frame_derivative).all() or np.linalg.norm(frame_derivative) > 100):
        raise ValueError("Direction crosses the transverse-frame chart boundary")
    relative = (path["position"] - fixed["start"]) @ frame
    body_tangent = path["tangent"] @ frame
    rotation = np.einsum("sj,ijk->sik", relative, frame_derivative)
    tangent_rotation = np.einsum("sj,ijk->sik", body_tangent, frame_derivative)
    count = len(path["s"])
    path = dict(path)
    path["position_derivative"] = np.ascontiguousarray(
        np.concatenate((path["position_derivative"], np.broadcast_to(np.eye(3), (count, 3, 3)), rotation), axis=-1)
    )
    path["tangent_derivative_coeff"] = np.ascontiguousarray(
        np.concatenate((path["tangent_derivative_coeff"], np.zeros((count, 3, 3)), tangent_rotation), axis=-1)
    )
    path["frame_derivative"] = np.zeros((2, 3, path["position_derivative"].shape[-1]))
    path["frame_derivative"][:, :, -2:] = frame_derivative[:, 1:, :].transpose(1, 0, 2)
    if exact_receiver:
        from ..detectors.iwcd.receiver_derivatives import receiver_jacobian

        direction = []
        for axis in range(2):
            point = state[3:5].copy()
            point[axis] += 1e-5
            hi = chart.direction(*point)
            point[axis] -= 2e-5
            lo = chart.direction(*point)
            direction.append((hi - lo) / (2e-5))
        receiver_derivative = receiver_jacobian(optics, fixed, np.column_stack(direction))
    return path, receiver_derivative

def moving_receivers(value, receiver_derivative):
    """Apply the opposite of a source translation to moving PMT centroids."""
    translations = value[..., -5:-2].copy()
    value[..., -5:] -= np.einsum("...pi,pij->...pj", translations, receiver_derivative)
