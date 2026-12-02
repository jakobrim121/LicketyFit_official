"""Preserve the supplied x86 handling of subnormal floating-point numbers.

The original molecular library was linked with fast-math and implicitly set the thread's DAZ (subnormal inputs become
zero) and FTZ (subnormal outputs become zero) flags. The seed stores source light in float32, so this hidden convention
can change its likelihood and starting point. Keep it explicit while retaining the seed receiver's inherited fast-math
arithmetic. The final model's native kernels use strict operation ordering.
"""

from contextlib import contextmanager
import ctypes
from pathlib import Path
from ..physics.energy_loss.collision_process import DATA, using_physics_data

class ReferenceArithmetic:
    """Scope the two thread-local x86 flags; restore the caller's settings."""
    def __init__(self, compiler, *, physics=DATA):
        self.physics = physics
        self.library = compiler.load(Path(__file__).parent / "native/floating_point.cpp")
        if self.library is not None:
            self.library.lf_get_arithmetic_mode.restype = ctypes.c_uint
            self.library.lf_set_arithmetic_mode.argtypes = [ctypes.c_uint]

    @contextmanager
    def __call__(self):
        with using_physics_data(self.physics), self.floating_point_mode():
            yield

    @contextmanager
    def floating_point_mode(self):
        # Other platforms retain scalar diagnostic support. The complete fast fitter already requires the supported
        # Linux/x86 native backends.
        if self.library is None:
            yield
            return
        flags = 0x8040  # FTZ: bit 15; DAZ: bit 6. Do not change rounding mode.
        previous = self.library.lf_get_arithmetic_mode()
        self.library.lf_set_arithmetic_mode(previous | flags)
        try:
            yield
        finally:
            current = self.library.lf_get_arithmetic_mode()
            self.library.lf_set_arithmetic_mode((current & ~flags) | (previous & flags))
