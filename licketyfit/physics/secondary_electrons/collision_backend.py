"""Lane-parallel evaluation of the unchanged native collision moments."""

import ctypes
from licketyfit.numerics.native import array_address
import numpy as np

class CollisionMoments:
    def __init__(self, compiler):
        self.function = compiler.function(
            "collision_moments.cpp", [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6, symbol="lf_collision_moments"
        )

    def __call__(self, kinetic, transfer, rate, energy, scalar):
        k, t, w, e, s = [np.ascontiguousarray(x, dtype=np.float64) for x in [kinetic, transfer, rate, energy, scalar]]
        if (
            k.ndim != 1 or t.ndim != 2 or t.shape != w.shape or len(k) != len(t) or s.ndim != 2 or s.shape[1] != len(e)
        ):
            raise ValueError("Inconsistent native moment inputs")
        out = np.empty((len(k), len(s)))
        status = self.function(len(k), t.shape[1], len(s), len(e), *(array_address(x) for x in [k, t, w, e, s, out]))
        if status:
            raise ValueError(f"Native collision moments failed: {status}")
        return out

class JointCollisionMoments:
    """Share one recoil recurrence between physical and QE-filtered moments."""
    def __init__(self, compiler):
        self.function = compiler.function(
            "collision_moments.cpp", [ctypes.c_int] * 5 + [ctypes.c_void_p] * 10, symbol="lf_collision_moments_joint"
        )

    def __call__(self, kinetic, transfer, rate, energy, scalar, qe, low):
        arrays = [np.ascontiguousarray(a, dtype=float) for a in [kinetic, transfer, rate, energy, scalar, qe, low]]
        kinetic, transfer, rate, energy, scalar, qe, low = arrays
        n = len(kinetic)
        levels, energies = scalar.shape
        low_levels = low.shape[0]
        assert (kinetic.shape == (n, ) and transfer.shape == rate.shape and transfer.shape[0] == n)
        assert (energy.shape == (energies, ) and scalar.shape == qe.shape and low.shape[1] == energies)
        outputs = [np.empty((n, levels)), np.empty((n, levels)), np.empty((n, low_levels))]
        status = self.function(
            n, transfer.shape[1], levels, low_levels, energies, *[a.ctypes.data for a in arrays + outputs]
        )
        if status:
            raise ValueError(("Invalid joint physical source", status))
        return tuple(outputs)
