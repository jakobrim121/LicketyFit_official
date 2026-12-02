"""Pose derivatives for the refracted and original IWCD entrance pupils."""

import numpy as np

from .native_receiver_derivatives import (
    cap_coefficients as cap_coefficients,
    incidence_geometry,
    linear_slope as linear_slope,
    receiver_jacobian as original_receiver_jacobian,
)

def refraction_receiver_jacobian(optics, fixed, direction_derivative):
    """Differentiate the refracted centroid with a fixed near-pupil displacement."""
    C, normal, v, dv, cos, dcos = incidence_geometry(optics, fixed, direction_derivative)
    from .wavefront_centroid import coefficients

    transverse, along_ray, dn, da = coefficients(cos, optics.negative_cap, optics.data_directory)
    value = C + transverse[:, None] * normal + along_ray[:, None] * v
    field = optics.primary(fixed)
    if hasattr(optics, "near_pupil"):
        value += optics.near_pupil.offset
    assert np.max(abs(value - field.position)) < 1e-9
    slope = dn[:, None] * normal + da[:, None] * v
    jac = slope[:, :, None] * dcos[:, None, :] + along_ray[:, None, None] * dv
    assert np.isfinite(jac).all()
    return jac

def receiver_jacobian(optics, *args, **kwargs):
    """Use the receiver map selected by the fit stage."""
    derivative = (
        original_receiver_jacobian
        if getattr(optics, "detailed_stop_native_receiver", False) else refraction_receiver_jacobian
    )
    return derivative(optics, *args, **kwargs)
