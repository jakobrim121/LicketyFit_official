"""Sample a curved path and its bend derivatives at optical source positions.

Primary paths stop at Cherenkov threshold. Electron-light source cells can extend past that point, so positions continue
along the last tangent. Values before the first node clamp to it. Source directions are normalized after interpolation,
and their derivatives include that normalization explicitly.
"""

import numpy as np
from numba import njit

@njit(cache=True, inline="always")
def _bracket(value, grid):
    if np.isnan(value):
        return -2
    if value < grid[0]:
        return -1
    if value >= grid[-1]:
        return len(grid) - 1
    lower, upper = 0, len(grid) - 1
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if grid[middle] <= value:
            lower = middle
        else:
            upper = middle
    return lower

@njit(cache=True, inline="always")
def _component(value, grid, samples, index, coordinate):
    if index == -2:
        return value
    if index == -1:
        return samples[0, coordinate]
    if index == len(grid) - 1 or grid[index] == value:
        return samples[index, coordinate]
    slope = (samples[index + 1, coordinate] - samples[index, coordinate]) / (grid[index + 1] - grid[index])
    result = slope * (value - grid[index]) + samples[index, coordinate]
    if np.isnan(result):
        result = slope * (value - grid[index + 1]) + samples[index + 1, coordinate]
        if (np.isnan(result) and samples[index, coordinate] == samples[index + 1, coordinate]):
            result = samples[index, coordinate]
    return result

@njit(cache=True)
def _positions(distances, grid, positions, tangents):
    result = np.empty((distances.size, 3))
    last = grid[-1]
    for row in range(distances.size):
        value = distances[row] if not distances[row] > last else last
        index = _bracket(value, grid)
        for coordinate in range(3):
            position = _component(value, grid, positions, index, coordinate)
            if distances[row] > last:
                position += (distances[row] - last) * tangents[-1, coordinate]
            result[row, coordinate] = position
    return result

@njit(cache=True)
def _positions_and_tangents(distances, grid, positions, tangents):
    result_position, result_tangent = np.empty((distances.size, 3)), np.empty((distances.size, 3))
    last = grid[-1]
    for row in range(distances.size):
        value = distances[row] if not distances[row] > last else last
        index = _bracket(value, grid)
        for coordinate in range(3):
            position = _component(value, grid, positions, index, coordinate)
            if distances[row] > last:
                position += (distances[row] - last) * tangents[-1, coordinate]
            result_position[row, coordinate] = position
            result_tangent[row, coordinate] = _component(value, grid, tangents, index, coordinate)
    return result_position, result_tangent

def _arrays(path, distances):
    distances = np.asarray(distances, dtype=np.float64)
    if distances.ndim != 1 or len(path["s"]) < 1:
        raise ValueError("Source distances must be a vector and the path must have a node")
    return distances, *(np.asarray(path[name], dtype=np.float64) for name in ("s", "position", "tangent"))

def sample_positions(path, distances):
    """Interpolate position with one shared grid search per source."""
    return _positions(*_arrays(path, distances))

def sample_state(path, distances):
    """Interpolate positions and normalize the interpolated tangent vectors."""
    positions, tangents = _positions_and_tangents(*_arrays(path, distances))
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1)[:, None], 1e-30)
    return positions, tangents

def _weights(grid, distances):
    index = np.searchsorted(grid, np.minimum(distances, grid[-1]), side="right") - 1
    index = np.clip(index, 0, max(int(grid.size) - 2, 0))
    fraction = np.zeros_like(distances)
    inside = (distances > grid[0]) & (distances < grid[-1])
    if np.any(inside):
        selected = index[inside]
        fraction[inside] = (distances[inside] -
                            grid[selected]) / np.maximum(grid[selected + 1] - grid[selected], 1e-300)
    fraction[distances >= grid[-1]] = 1.0
    return index.astype(np.int64, copy=False), fraction

def sample_position_derivatives(path, distances):
    """Return positions and their (source, xyz, bend) Jacobian.

    The derivative path retains the baseline's weighted-endpoint arithmetic. It differs in rounding from the scalar
    interpolator's slope formula.
    """
    distances, grid, positions, tangents = _arrays(path, distances)
    derivative = np.asarray(path["position_derivative"], dtype=np.float64)
    if len(grid) < 2:
        raise ValueError("Derivative interpolation needs two path nodes")
    index, fraction = _weights(grid, distances)
    result = (1.0 - fraction)[:, None] * positions[index] + fraction[:, None] * positions[index + 1]
    jacobian = (1.0 - fraction)[:, None, None] * derivative[index] + fraction[:, None, None] * derivative[index + 1]
    below = distances <= grid[0]
    if np.any(below):
        result[below], jacobian[below] = positions[0], derivative[0]
    beyond = distances > grid[-1]
    if np.any(beyond):
        extra = (distances[beyond] - grid[-1])[:, None]
        result[beyond] = positions[-1][None, :] + extra * tangents[-1][None, :]
        jacobian[beyond] = (
            derivative[-1][None, :, :] + extra[:, :, None] * path["tangent_derivative_coeff"][-1][None, :, :]
        )
    return np.ascontiguousarray(result), np.ascontiguousarray(jacobian)

def sample_state_derivatives(path, distances):
    """Return position, unit tangent and both exact interpolation Jacobians."""
    positions, position_jacobian = sample_position_derivatives(path, distances)
    distances, grid, _, tangents = _arrays(path, distances)
    derivative = np.asarray(path["tangent_derivative_coeff"], dtype=np.float64)
    index, fraction = _weights(grid, distances)
    raw = (1.0 - fraction)[:, None] * tangents[index] + fraction[:, None] * tangents[index + 1]
    raw_jacobian = (1.0 - fraction)[:, None, None] * derivative[index] + fraction[:, None, None] * derivative[index + 1]
    below, beyond = distances <= grid[0], distances >= grid[-1]
    if np.any(below):
        raw[below], raw_jacobian[below] = tangents[0], derivative[0]
    if np.any(beyond):
        raw[beyond], raw_jacobian[beyond] = tangents[-1], derivative[-1]
    norm = np.maximum(np.linalg.norm(raw, axis=1), 1e-30)
    unit = raw / norm[:, None]
    projection = np.einsum("si,sik->sk", unit, raw_jacobian)
    tangent_jacobian = (raw_jacobian - unit[:, :, None] * projection[:, None, :]) / norm[:, None, None]
    return (positions, np.ascontiguousarray(unit), position_jacobian, np.ascontiguousarray(tangent_jacobian))
