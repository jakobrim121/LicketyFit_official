"""Differentiate the count-conditioned first-arrival law in coefficient lanes.

One native formula handles every parameter count in blocks of eight. Source order and posterior sums remain scalar.
Flags identify PMTs: 0 masked, 1 smooth, 2 possible source crossing, 3 disappearing source, 4 unsupported/floored density.
The caller evaluates the original symmetric optical-field stencil for flags above one.
"""

import ctypes
from licketyfit.numerics.native import array_address
import numpy as np
from ..numerics.native.compiler import NativeCompiler
from .gaussian_timing import GAUSSIAN_SHAPE

class DerivativeBackend:
    def __init__(self, compiler):
        self.compiler = compiler
        self.strict_native = None
        self.native = self.bind(compiler)

    @staticmethod
    def bind(compiler):
        return compiler.function(
            "count_derivative.cpp",
            [ctypes.c_int] * 6 + [ctypes.c_void_p] * 13 + [ctypes.c_double] * 6 + [ctypes.c_int] + [ctypes.c_void_p] * 3
        )

    def strict_kernel(self):
        if self.strict_native is None:
            self.strict_native = self.bind(NativeCompiler(self.compiler.directory, self.compiler.compiler))
        return self.strict_native

    def evaluate(
        self, base_mass, base_time, mass_derivative, time_derivative, reflected_mass, reflected_time_moment,
        reflected_total, charge, times, inverse_sigma, prompt_lower, prompt_upper, pe_scale, occupancy_mixture,
        support_scale, charge_response, charge_bounds, time_shift, virtual_step=1e-5
    ):
        modes = mass_derivative.shape[-1]
        # Arbitrary widths and zero-support fallbacks retain strict arithmetic; the ordinary eight-lane path retains
        # fused arithmetic. Both use the same count law and native source, with distinct compiler cache identities.
        native = self.native if modes == 8 else self.strict_kernel()
        arrays = [
            np.ascontiguousarray(value, dtype=np.float64) for value in (
                base_mass, base_time, mass_derivative, time_derivative, reflected_mass, reflected_time_moment,
                reflected_total, charge, times, inverse_sigma, charge_response
            )
        ]
        arrays += [np.ascontiguousarray(charge_bounds, dtype=np.int64), GAUSSIAN_SHAPE]
        base_count, channels = arrays[0].shape
        terms, gradient = np.empty(channels), np.empty((channels, modes))
        flags = np.zeros(channels, dtype=np.int64)
        # Crossings override disappearing sources; floors override both. This is the scalar calculation's order of
        # decisions, including when different coefficient blocks detect different conditions in the same PMT.
        priority = np.array([0, 1, 3, 2, 4])
        for first in range(0, max(modes, 1), 8):
            width = min(8, modes - first)
            block = arrays.copy()
            if modes != 8:
                for index in (2, 3):
                    block[index] = np.zeros((*arrays[index].shape[:2], 8))
                    block[index][..., :width] = arrays[index][..., first:first + width]
            block_gradient = np.empty((channels, 8))
            block_flags = np.empty(channels, dtype=np.int64)
            arguments = (
                base_count, channels, arrays[4].shape[1], 8, arrays[10].shape[1] - 1, len(GAUSSIAN_SHAPE),
                *[array_address(value) for value in block], float(prompt_lower), float(prompt_upper), float(pe_scale),
                float(support_scale), float(time_shift), float(virtual_step), int(occupancy_mixture),
                array_address(terms), array_address(block_gradient), array_address(block_flags)
            )
            status = native(*arguments)
            if status == 2:
                status = self.strict_kernel()(*arguments)
            if status:
                raise ValueError(f"Invalid timing derivative dimensions (status {status})")
            gradient[:, first:first + width] = block_gradient[:, :width]
            flags = priority[np.maximum(priority[flags], priority[block_flags])]
        return terms, gradient, flags
