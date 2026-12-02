"""Apply the same positive source fluctuations to direct and reflected light."""

import ctypes
import numpy as np
from scipy.special import i0e
from ...numerics.bessel import log_i0
from .electron_backend import pointer

class SourceFields:
    def __init__(self, statistics, compiler):
        self.statistics = statistics
        self.apply_native = compiler.function(
            "source_fields.cpp", [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6 + [ctypes.c_double, ctypes.c_void_p],
            symbol="lf_four_field_apply"
        )

    @staticmethod
    def ray_coordinates(position, tangent, receivers, anchor):
        """Polar cosine and two transverse ray components in a transported frame."""
        first = np.cross(tangent, anchor)
        norm = np.linalg.norm(first, axis=1)
        if norm.min() < 1e-8:
            raise ValueError("Degenerate source azimuth frame")
        first /= norm[:, None]
        second = np.cross(tangent, first)
        rays = receivers[None] - position[:, None]
        distance = np.linalg.norm(rays, axis=2)
        rays /= np.maximum(distance[:, :, None], 1e-30)
        cosine = np.clip(np.einsum("spi,si->sp", rays, tangent), -1.0, 1.0)
        x = np.einsum("spi,si->sp", rays, first)
        y = np.einsum("spi,si->sp", rays, second)
        return cosine, x, y, distance, rays

    def azimuth_log_weight(self, range_mm, loss, coordinates, cosine, x, y):
        coefficients = self.statistics.azimuth_coefficients(range_mm, loss)
        polynomial = np.polynomial.legendre.legval(cosine, np.polynomial.legendre.legder(np.r_[0.0, coefficients]))
        argument = (np.linalg.norm(coordinates) * np.sqrt(np.maximum(1 - cosine * cosine, 0.0)) * polynomial)
        if self.statistics.fast_iwcd:
            return (coordinates[0] * x + coordinates[1] * y) * polynomial - log_i0(argument)
        return ((coordinates[0] * x + coordinates[1] * y) * polynomial - abs(argument) - np.log(i0e(argument)))

    def apply(self, values, cosine, distance, range_mm, loss, coordinates, *, offset=False, parameters=None):
        """Multiply by exp(z.f-|f|²/2), optionally representing weight minus one.

        The four coordinates are longitudinal, angular spread, polar brightness, and subthreshold brightness, in that
        order.
        """
        if parameters is None:
            parameters = self.statistics.parameters(range_mm, loss)
        arrays = [
            np.ascontiguousarray(a, dtype=float) for a in
            (values, cosine, distance, parameters["field_coefficients"], parameters["tail_field_values"], coordinates)
        ]
        output = np.empty_like(arrays[0])
        status = self.apply_native(*values.shape, int(offset), *map(pointer, arrays), float(range_mm), pointer(output))
        if status:
            raise RuntimeError(f"Source field evaluation failed: {status}")
        return output
