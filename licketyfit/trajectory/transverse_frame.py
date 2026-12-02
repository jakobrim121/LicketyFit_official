"""A right-handed transverse frame with stable curvature-coefficient meaning.

The FE coefficients describe deflections along two axes normal to the initial direction. During optimization, transport
those axes from the fixed seed frame: rebuilding an arbitrary frame at every trial would rotate the meaning of unchanged
coefficients. All functions return (direction, first, second).
"""

import numpy as np

def stable_frame(direction):
    """Choose a deterministic frame, including the negative-z pole.

    The input is copied; callers retain ownership of their direction array. The exceptional south-pole branch avoids
    division by nearly zero.
    """
    direction = np.array(direction, dtype=np.float64, copy=True)
    direction /= max(float(np.linalg.norm(direction)), 1e-30)
    if direction[2] < -0.999999999:
        first = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        second = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    else:
        reciprocal = 1.0 / (1.0 + direction[2])
        product = -direction[0] * direction[1] * reciprocal
        first = np.array([1.0 - direction[0] * direction[0] * reciprocal, product, -direction[0]])
        second = np.array([product, 1.0 - direction[1] * direction[1] * reciprocal, -direction[1]])
    return tuple(np.ascontiguousarray(vector) for vector in (direction, first, second))

def checked_frame(direction, first=None, second=None):
    """Validate supplied axes, or construct the stable default frame."""
    if first is None or second is None:
        return stable_frame(direction)
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-30)
    first = np.asarray(first, dtype=np.float64).reshape(3)
    second = np.asarray(second, dtype=np.float64).reshape(3)
    frame = np.column_stack((direction, first, second))
    if (
        np.any(~np.isfinite(frame)) or not np.allclose(frame.T @ frame, np.eye(3), rtol=0.0, atol=2e-10)
        or float(np.linalg.det(frame)) <= 0.0
    ):
        raise ValueError("The supplied transverse frame must be right-handed and orthonormal")
    return tuple(np.ascontiguousarray(vector) for vector in (direction, first, second))
