"""Complete a Fermi–Eyges realization into one discretized physical curve.

Two transverse slope fields and the positive longitudinal component form a unit tangent. Trapezoidal integration of that
same tangent gives positions. The returned mapping uses s/position in mm, particle_time_ns in ns, energy in MeV,
dimensionless tangent/beta, and tangent_derivative in inverse mm.

Optical predictions and their derivatives share this curve. Geometry enters only through an optional
signed-boundary-distance callback; this module has no IWCD or WCTE dimensions.
"""

import numpy as np

class PhysicalDomainError(ValueError):
    """A sampled in-water trajectory lies outside the unit-tangent domain."""

def path_from_state(fixed, coefficients, *, boundary_distances=None, first_exit_segment=None):
    """Build a path from cached energy, clocks, FE modes and a fixed frame.

    The first half of the coefficients bends along e1, the second along e2. They are standardized Gaussian coordinates,
    so invalid in-water slopes must be rejected rather than rescaled without changing their prior.
    """
    coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if coefficients.size % 2:
        raise ValueError("Coefficients must contain equal transverse-plane blocks")
    modes = coefficients.size // 2
    distance, slope, curvature = fixed["s"], fixed["slope"], fixed["curvature"]
    direction, first_axis, second_axis = fixed["direction"], fixed["e1"], fixed["e2"]
    first, second = coefficients[:modes], coefficients[modes:]
    first_slope, second_slope = slope[:, :modes] @ first, slope[:, :modes] @ second
    first_curvature, second_curvature = (curvature[:, :modes] @ first, curvature[:, :modes] @ second)
    transverse_squared = first_slope * first_slope + second_slope * second_slope
    maximum_squared = 1.0 - 1e-10
    clipped_to_water = boundary_distances is not None or first_exit_segment is not None
    if np.any(~np.isfinite(transverse_squared)
              ) or (not clipped_to_water and np.any(transverse_squared >= maximum_squared)):
        raise PhysicalDomainError("FE transverse slope lies outside the unit-tangent domain")

    # Exterior placeholder tangents locate the first water crossing. Optical transport discards that suffix. The raw
    # slopes up to and including the first crossing sample still have to satisfy the physical domain.
    safe_first, safe_second = first_slope, second_slope
    if clipped_to_water:
        factor = np.minimum(1.0, np.sqrt((1.0 - 1e-10) / np.maximum(transverse_squared, 1e-30)))
        safe_first, safe_second = first_slope * factor, second_slope * factor
    safe_squared = (transverse_squared if not clipped_to_water else safe_first * safe_first + safe_second * safe_second)
    longitudinal_slope = np.sqrt(np.maximum(1.0 - safe_squared, 1e-12))
    tangent = (
        longitudinal_slope[:, None] * direction[None, :] + safe_first[:, None] * first_axis[None, :] +
        safe_second[:, None] * second_axis[None, :]
    )
    start = fixed["start"]
    position = np.empty((distance.size, 3), dtype=np.float64)
    position[0] = start
    if distance.size > 1:
        increments = (0.5 * (tangent[1:, :] + tangent[:-1, :]) * np.diff(distance)[:, None])
        position[1:, :] = start[None, :] + np.cumsum(increments, axis=0)
    if clipped_to_water:
        if first_exit_segment is not None:
            segment = first_exit_segment(position)
            count = int(segment) + 2 if segment is not None else len(transverse_squared)
        else:
            outside = np.flatnonzero(np.any(boundary_distances(position) < -1e-8, axis=1))
            count = int(outside[0]) + 1 if len(outside) else len(transverse_squared)
        if np.any(transverse_squared[:count] >= maximum_squared):
            raise PhysicalDomainError("In-water FE transverse slope lies outside the unit-tangent domain")
    longitudinal_position = np.zeros_like(distance)
    if distance.size > 1:
        longitudinal_position[1:] = np.cumsum(
            0.5 * (longitudinal_slope[1:] + longitudinal_slope[:-1]) * np.diff(distance)
        )
    longitudinal_curvature = -(first_slope * first_curvature +
                               second_slope * second_curvature) / np.maximum(longitudinal_slope, 1e-12)
    tangent_derivative = (
        longitudinal_curvature[:, None] * direction[None, :] + first_curvature[:, None] * first_axis[None, :] +
        second_curvature[:, None] * second_axis[None, :]
    )
    return dict(
        s=np.ascontiguousarray(distance), position=np.ascontiguousarray(position),
        tangent=np.ascontiguousarray(tangent), tangent_derivative=np.ascontiguousarray(tangent_derivative),
        energy=fixed["energy"], beta=fixed["beta"], cos_cherenkov=fixed["cos_cherenkov"], dcos_ds=fixed["dcos_ds"],
        frank_tamm=fixed["frank_tamm"], particle_time_ns=fixed["particle_time_ns"],
        parallel_coordinate=np.ascontiguousarray(longitudinal_position),
        basis_explained_fraction=fixed["basis_explained_fraction"]
    )

def add_coefficient_derivatives(path, fixed, coefficients, *, visible_end_mm=None):
    """Add analytic position and tangent Jacobians in (s, xyz, coefficient) order.

    Differentiating sqrt(1-q1²-q2²) supplies the longitudinal response. Integrate its complete tangent derivative by the
    same rule used for positions. ``visible_end_mm`` excludes a discarded exterior suffix from domain checks.
    """
    coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if coefficients.size % 2:
        raise ValueError("Coefficients must contain equal transverse-plane blocks")
    modes = coefficients.size // 2
    distance, slope = fixed["s"], fixed["slope"]
    direction, first_axis, second_axis = fixed["direction"], fixed["e1"], fixed["e2"]
    first_slope = slope[:, :modes] @ coefficients[:modes]
    second_slope = slope[:, :modes] @ coefficients[modes:]
    squared = first_slope * first_slope + second_slope * second_slope
    valid = np.ones(len(squared), dtype=bool)
    if visible_end_mm is not None:
        valid = distance <= float(visible_end_mm) + 1e-8
    if np.any(squared[valid] >= 1.0 - 1e-10):
        raise PhysicalDomainError("FE path derivative lies outside the unit-tangent domain")
    longitudinal = np.sqrt(np.maximum(1.0 - squared, 1e-15))
    first_gradient = np.zeros((distance.size, 2 * modes), dtype=np.float64)
    second_gradient = np.zeros_like(first_gradient)
    first_gradient[:, :modes], second_gradient[:, modes:] = (slope[:, :modes], slope[:, :modes])
    longitudinal_gradient = (
        -(first_slope[:, None] * first_gradient + second_slope[:, None] * second_gradient) / longitudinal[:, None]
    )
    tangent_gradient = (
        longitudinal_gradient[:, :, None] * direction[None, None, :] +
        first_gradient[:, :, None] * first_axis[None, None, :] +
        second_gradient[:, :, None] * second_axis[None, None, :]
    )
    position_gradient = np.zeros((distance.size, 2 * modes, 3), dtype=np.float64)
    if distance.size > 1:
        increments = (
            0.5 * (tangent_gradient[1:, :, :] + tangent_gradient[:-1, :, :]) * np.diff(distance)[:, None, None]
        )
        position_gradient[1:, :, :] = np.cumsum(increments, axis=0)
    path["position_derivative"] = np.ascontiguousarray(np.transpose(position_gradient, (0, 2, 1)), dtype=np.float64)
    path["tangent_derivative_coeff"] = np.ascontiguousarray(np.transpose(tangent_gradient, (0, 2, 1)), dtype=np.float64)
    return path
