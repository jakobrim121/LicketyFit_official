"""Integer-count first-arrival likelihood, evaluated by the shared SIMD backend.

The detector charge response supplies P(n | q, mean PE). Each optical atom's first-photon probability is the difference
of this posterior's generating function at its inclusive and exclusive later-light fractions. Gaussian PMT transit-time
smearing follows the minimum; prompt-window conditioning and the retained reflection occupancy mixture follow that.
See numerics/native/count_timing.cpp and count_math.hpp for the editable probability calculation.
"""

import ctypes
import numpy as np

from .gaussian_timing import GAUSSIAN_SHAPE

class TimingBackend:
    def __init__(self, compiler):
        self.native = compiler.function(
            "count_timing.cpp", [ctypes.c_int] * 5 + [ctypes.c_void_p] * 12 + [ctypes.c_double] * 3 +
            [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        )

    def evaluate(
        self, base_mass, base_time, reflected_mass, reflected_time_moment, reflected_total, charge, times,
        inverse_sigma, pe_scales, time_shifts, prompt_lower, prompt_upper, occupancy_mixture, support_scale,
        charge_response, charge_bounds
    ):
        arrays = [
            np.ascontiguousarray(a, dtype=np.float64) for a in (
                base_mass, base_time, reflected_mass, reflected_time_moment, reflected_total, charge, times,
                inverse_sigma, pe_scales, time_shifts, charge_response
            )
        ]
        arrays.append(np.ascontiguousarray(charge_bounds, dtype=np.int64))
        variations, sources, channels = arrays[0].shape
        output = np.empty(variations)
        status = self.native(
            variations, sources, channels, arrays[2].shape[1], arrays[10].shape[1] - 1,
            *[ctypes.c_void_p(a.ctypes.data) for a in arrays], float(prompt_lower), float(prompt_upper),
            float(support_scale), int(occupancy_mixture), ctypes.c_void_p(GAUSSIAN_SHAPE.ctypes.data),
            len(GAUSSIAN_SHAPE), ctypes.c_void_p(output.ctypes.data)
        )
        if status:
            raise ValueError(f"Invalid timing kernel dimensions (status {status})")
        return output
