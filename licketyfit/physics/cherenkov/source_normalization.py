"""Match resolved electron sources to the authoritative charge calculation."""

import numpy as np

def normalize_sources(source_charge, total_charge, *, source_derivative=None, total_derivative=None):
    """Normalize each PMT's source column and, optionally, its Jacobian.

    Charge uses the integrated electron-light kernel. Timing divides that charge among emission locations. Both
    calculations must describe the same mean occupancy, so the resolved sources are rescaled to that charge. This is a
    change of decomposition, not a fitted yield correction.

    Array axes are ``(source, PMT[, bend])``. The derivative follows the quotient rule, including the derivative of the
    column's normalization. A positive target with no source support is an invalid optical state.
    """
    raw = np.asarray(source_charge, dtype=np.float64)
    target = np.asarray(total_charge, dtype=np.float64)
    if np.any(~np.isfinite(raw)) or np.any(~np.isfinite(target)):
        raise FloatingPointError("Electron source charges must be finite")
    charge = np.maximum(raw, 0.0)
    target = np.maximum(target, 0.0)
    if charge.ndim != 2 or target.ndim != 1 or charge.shape[1] != target.size:
        raise ValueError("Source columns and total charges have different shapes")
    column_sum = np.sum(charge, axis=0)
    if np.any((target > 1e-12) & (column_sum <= 0.0)):
        raise FloatingPointError("Resolved sources cannot reproduce the charge field")
    supported = (target > 0.0) & (column_sum > 0.0)
    scale = np.zeros_like(target)
    scale[supported] = target[supported] / column_sum[supported]
    normalized = charge * scale[None, :]
    if source_derivative is None and total_derivative is None:
        return np.ascontiguousarray(normalized)
    if source_derivative is None or total_derivative is None:
        raise ValueError("Source and total derivatives must be supplied together")
    derivative = np.asarray(source_derivative, dtype=np.float64)
    target_derivative = np.asarray(total_derivative, dtype=np.float64)
    if (
        derivative.ndim != 3 or derivative.shape[:2] != charge.shape
        or target_derivative.shape != (target.size, derivative.shape[2])
    ):
        raise ValueError("Source and total derivatives have different shapes")
    if np.any(~np.isfinite(derivative)) or np.any(~np.isfinite(target_derivative)):
        raise FloatingPointError("Electron source derivatives must be finite")
    # Clamping a nonpositive source makes its local derivative zero.
    derivative = np.array(derivative, copy=True)
    derivative[raw <= 0.0, :] = 0.0
    sum_derivative = np.sum(derivative, axis=0)
    scale_derivative = np.zeros_like(target_derivative)
    scale_derivative[supported, :] = (
        target_derivative[supported, :] * column_sum[supported, None] -
        target[supported, None] * sum_derivative[supported, :]
    ) / (column_sum[supported, None] * column_sum[supported, None])
    normalized_derivative = (scale[None, :, None] * derivative + charge[:, :, None] * scale_derivative[None, :, :])
    return (np.ascontiguousarray(normalized), np.ascontiguousarray(normalized_derivative))
