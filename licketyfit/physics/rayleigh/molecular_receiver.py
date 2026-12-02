"""Detector-configured molecular receiver for Linux AVX512 execution."""

from dataclasses import dataclass
import ctypes
from licketyfit.numerics.native import array_address
import math
from numba import njit
import numpy as np

@dataclass(frozen=True)
class ReceiverTables:
    response: np.ndarray
    attenuation: np.ndarray
    attenuation_limit: float = 0.125
    exponential_table: bool = False

    @classmethod
    def create(cls, acceptance, *, size=65536, attenuation_limit=0.125):
        cosine = np.linspace(0.0, 1.0, size)
        power = cosine**acceptance.exponent
        response = np.ascontiguousarray(
            (acceptance.low + (acceptance.high - acceptance.low) *
             (power / (power + acceptance.half_power))) / acceptance.normalization, dtype=np.float64
        )
        attenuation = np.ascontiguousarray(np.exp(-np.linspace(0.0, attenuation_limit, size)), dtype=np.float64)
        response.flags.writeable = attenuation.flags.writeable = False
        return cls(response, attenuation, attenuation_limit, True)

class MolecularReceiver:
    def __init__(self, tables, *, aperture_mm, facing_width, compiler):
        if aperture_mm <= 0 or min(len(tables.response), len(tables.attenuation)) < 2:
            raise ValueError("Invalid receiver aperture or interpolation tables")
        self.tables, self.aperture_mm, self.facing_width = (tables, aperture_mm, facing_width)
        self.native = compiler.function(
            "molecular_receiver.cpp",
            [ctypes.c_int] * 5 + [ctypes.c_void_p] * 13 + [ctypes.c_double] * 5 + [ctypes.c_void_p] * 7
        )
        self.seed_native = compiler.function(
            "seed_molecular_receiver.cpp",
            [ctypes.c_int] * 2 + [ctypes.c_void_p] * 10 + [ctypes.c_double] * 2 + [ctypes.c_int] +
            [ctypes.c_double] * 2 + [ctypes.c_void_p, ctypes.c_int] * 2 + [ctypes.c_double] + [ctypes.c_void_p] * 5,
            fast_math=True
        )

    def evaluate(
        self, position, normal, selected, nodes, polarized_weight, isotropic_weight, *, bins, first_time, last_time,
        continuous=True, two_nodes=False
    ):
        """Return selected charge, two channels, time-bin mass and first moment."""
        selected = np.ascontiguousarray(selected, dtype=np.int64)
        channel = np.ascontiguousarray(nodes.channel, dtype=np.int64)
        floating = [
            np.ascontiguousarray(a, dtype=np.float64) for a in (
                position, normal, nodes.position_mm, nodes.polarization, polarized_weight, isotropic_weight,
                nodes.outgoing_scattering_coefficient_mm_inv, nodes.outgoing_group_index, nodes.base_time_ns,
                self.tables.response, self.tables.attenuation
            )
        ]
        p, n, source, pol, wa, wb, attenuation, group, clock, response, water = floating
        count, sources = selected.size, len(source)
        if (
            p.ndim != 2 or p.shape[1] != 3 or n.shape != p.shape or source.shape != (sources, 3)
            or pol.shape != source.shape
            or any(a.shape != (sources, ) for a in (wa, wb, channel, attenuation, group, clock))
            or np.any((selected < 0) | (selected >= len(p))) or bins < 0 or (bins > 0 and last_time <= first_time)
        ):
            raise ValueError("Inconsistent molecular receiver arrays or time interval")
        native = self.native if continuous else self.seed_native
        limit = self.tables.attenuation_limit
        if self.tables.exponential_table and len(water) == 65536 and limit == .125:
            limit = -limit
        output = [np.empty(count) for _ in range(3)] + [np.empty((bins, count)) for _ in range(2)]
        higher = ([np.empty((bins, count)) for _ in range(2)] if two_nodes and bins else [])
        if continuous:
            inputs = [p, n, selected, source, pol, wa, wb, channel, attenuation, group, clock, response, water]
            status = native(
                count, sources, bins, len(response), len(water), *(array_address(a) for a in inputs), self.aperture_mm,
                self.facing_width, first_time, last_time, limit, *(array_address(a) for a in output),
                *(tuple(array_address(a) for a in higher) if higher else (None, None))
            )
        else:
            # Seed and final receivers retain their respective arithmetic. The seed backend expects only selected PMTs
            # and byte channels.
            inputs = [p[selected], n[selected], source, pol, wa, wb, channel.astype(np.int8), attenuation, group, clock]
            status = native(
                count, sources, *(array_address(a) for a in inputs), self.aperture_mm, self.facing_width, bins,
                first_time, last_time, array_address(response), len(response), array_address(water), len(water), limit,
                *(array_address(a) for a in output)
            )
        if status:
            raise RuntimeError(f"Molecular receiver kernel failed: {status}")
        if higher:
            output[-2:] = two_node_moments(*output[-2:], *higher, first_time, last_time)
        return tuple(output)

@njit(cache=True)
def two_node_moments(mass, first, second, third, lower, upper):
    """Convert each bin's first four moments to at most two positive atoms.

    Moments use offsets from the bin center. Stable quadratic roots preserve skewed distributions; almost point-like
    bins keep their single atom.
    """
    bins, receivers = mass.shape
    width = (upper - lower) / bins
    weight = np.empty((2 * bins, receivers))
    moment = np.empty_like(weight)
    for b in range(bins):
        origin = lower + (b + 0.5) * width
        for i in range(receivers):
            total = mass[b, i]
            denominator = total if total > 0.0 else 1.0
            mean = first[b, i] / denominator
            raw_second = second[b, i] / denominator
            variance = max(raw_second - mean**2, 0.0)
            left, right = total, 0.0
            low, high = 0.0, 0.0
            if variance > 1e-10 * width**2:
                central_third = (third[b, i] / denominator - 3 * mean * raw_second + 2 * mean**3)
                skew = central_third / variance
                gap = math.hypot(skew, 2 * math.sqrt(variance))
                low = (-2 * variance / max(skew + gap, 1e-300) if skew >= 0.0 else 0.5 * (skew - gap))
                high = (2 * variance / max(gap - skew, 1e-300) if skew <= 0.0 else 0.5 * (skew + gap))
                left = min(max(total * high / gap, 0.0), total)
                right = total - left
            weight[b, i], weight[b + bins, i] = left, right
            moment[b, i] = left * (origin + mean + low)
            moment[b + bins, i] = right * (origin + mean + high)
    return weight, moment
