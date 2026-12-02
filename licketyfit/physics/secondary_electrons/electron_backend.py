"""Finite-receiver integration of secondary-electron light.

Inputs separate the muon path, electron emission table, water absorption and PMT response. Lengths are mm except cell
widths (cm), matching the emission table's yield per centimetre. Native loops retain source order and evaluate eight
independent receivers at once.
"""

from licketyfit import NATIVE_INITIALIZER

import ctypes
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .electron_kernel import make_electron_kernel
from ...detectors.angular_acceptance import native_acceptance

@dataclass(frozen=True)
class ElectronReceivers:
    position: np.ndarray
    normal: np.ndarray
    module_type: np.ndarray
    relative_efficiency: np.ndarray

@dataclass(frozen=True)
class ElectronSources:
    position: np.ndarray
    tangent: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    time_ns: np.ndarray
    width_cm: np.ndarray
    energy_mev: np.ndarray

@dataclass(frozen=True)
class ElectronYieldTable:
    energy_mev: np.ndarray
    cosine: np.ndarray
    yield_density: np.ndarray

@dataclass(frozen=True)
class ElectronSourceDerivatives:
    position: np.ndarray
    tangent: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

@dataclass(frozen=True)
class ElectronSettings:
    finite_disk: bool
    aperture_mm: float
    reference_radius_mm: float
    distance_power: float
    yield_scale: float
    energy_power: float
    reference_energy_mev: float
    minimum_energy_mev: float
    intensity: float
    time_per_mm: float
    facing_width: float
    segment_gate: bool
    apply_relative_efficiency: bool = False

    def scalars(self):
        return (
            self.aperture_mm, self.reference_radius_mm, self.distance_power, self.yield_scale, self.energy_power,
            self.reference_energy_mev, self.minimum_energy_mev, self.intensity, self.time_per_mm, self.facing_width
        )

@dataclass(frozen=True)
class StraightElectronClock:
    start_time_ns: float
    velocity_mm_ns: float
    offset_ns: float
    phase_index: float
    light_speed_mm_ns: float
    compute_mean_time: bool
    timing_column: np.ndarray
    timed_receivers: int
    return_sources: bool
    source_flight_time_ns: np.ndarray
    source_time_per_mm: float
    return_source_times: bool

def pointer(array):
    if NATIVE_INITIALIZER:
        return ctypes.c_void_p(array.ctypes.data)
    else:
        """Keep the NumPy allocation alive until the native call has finished."""
        # data_as() creates a ctypes reference cycle, delaying release of large temporary arrays. This direct owner link
        # keeps the array alive for the synchronous native call and releases it with the pointer afterward.
        address = ctypes.c_void_p(array.ctypes.data)
        address._array = array
        return address

class ElectronBackend:
    def __init__(self, compiler, acceptance):
        self.native_sources = compiler.fused_arithmetic
        self.acceptance = native_acceptance(acceptance, self.native_sources, folded=True)
        self.source_kernels = {
            output: make_electron_kernel(acceptance, output, self.native_sources)
            for output in ("sources", "charge_gradient", "source_gradient")
        }
        directory = Path(__file__).resolve().parents[2] / "numerics/native"
        integer, real, address = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
        common = [integer] * 6 + [address] * 14 + [integer] + [real] * 10
        common += [integer] * 2 + [address] * 3
        self.kernels = {}
        for mode in ("curved", "straight"):
            library_name = "electron_" + mode + ".cpp"
            library = compiler.load(directory / library_name)
            if library is None:
                raise RuntimeError(f"Electron kernel unavailable: {compiler.status[library_name]}")
            function = getattr(library, "electron_" + mode)
            function.argtypes = common.copy()
            if mode == "curved":
                function.argtypes += [address, address]
            if mode == "straight":
                function.argtypes += [
                    address, integer, address, integer, integer, address, real, real, integer, address, address, real,
                    real
                ]
                self.prepare = library.electron_straight_prepare
                self.prepare.argtypes = [
                    integer, address, address, address, real, real, real, integer, address, address
                ]
                self.prepare.restype = None
            function.restype = integer
            self.kernels[mode] = function

    def _inputs(self, receivers, sources, table, absorption):
        count, cells = len(receivers.position), len(sources.position)
        if (
            receivers.position.shape != (count, 3) or receivers.normal.shape != (count, 3)
            or any(a.shape != (cells, 3) for a in (sources.position, sources.tangent, sources.lower, sources.upper))
            or any(a.shape != (cells, ) for a in (sources.time_ns, sources.width_cm, sources.energy_mev))
            or table.yield_density.shape != (len(table.energy_mev), len(table.cosine))
            or min(len(table.energy_mev), len(table.cosine), len(absorption.table)) < 2
            or absorption.table.shape[1:] != (2, ) or absorption.wavelengths.shape[1:] != (2, )
        ):
            raise ValueError("Inconsistent electron-light input shapes")
        values = (
            receivers.position, receivers.normal, sources.position, sources.tangent, sources.lower, sources.upper,
            sources.time_ns, sources.width_cm, sources.energy_mev, table.energy_mev, table.cosine, table.yield_density,
            absorption.table, absorption.wavelengths
        )
        return [np.ascontiguousarray(a, dtype=np.float64) for a in values]

    def _call(self, mode, receivers, sources, table, settings, absorption, compute_time, extra=()):
        if settings.apply_relative_efficiency:
            raise ValueError("Module efficiency is not part of the supported detector profiles")
        if mode == "curved" and not extra:
            extra = (None, None)
        arrays = self._inputs(receivers, sources, table, absorption)
        count = len(receivers.position)
        charge, time = np.empty(count), np.empty(count)
        status = self.kernels[mode](
            count, len(sources.position), len(table.energy_mev), len(table.cosine), len(absorption.table),
            len(absorption.wavelengths), *map(pointer, arrays), int(settings.finite_disk),
            *map(float, settings.scalars()), int(settings.segment_gate), int(compute_time), pointer(self.acceptance),
            pointer(charge), pointer(time), *extra
        )
        if status:
            raise RuntimeError(f"Electron integration failed with status {status}")
        return charge, time

    def curved(self, receivers, sources, table, settings, absorption, *, compute_time=True):
        return self._call("curved", receivers, sources, table, settings, absorption, compute_time)

    def _source_call(self, output, receivers, sources, derivatives, table, settings, absorption):
        r, s, t, c, a = receivers, sources, table, settings, absorption
        # Four geometry Jacobians share the same source × xyz × parameter axes.
        jacobians = ((np.empty((0, 3, 0)), ) * 4 if derivatives is None else
                     (derivatives.position, derivatives.tangent, derivatives.lower, derivatives.upper))
        return self.source_kernels[output](
            r.position, r.normal, s.position, s.tangent, s.lower, s.upper, s.time_ns, *jacobians, s.width_cm,
            s.energy_mev, t.energy_mev, t.cosine, t.yield_density, c.finite_disk, *c.scalars(), c.segment_gate,
            r.module_type, r.relative_efficiency, c.apply_relative_efficiency, a.table, a.wavelengths
        )

    def resolved(self, receivers, sources, table, settings, absorption):
        """Return total and source-resolved light from one native transport."""
        shape = (len(sources.position), len(receivers.position))
        mass, times = np.zeros(shape), np.full(shape, np.inf)
        charge, _ = self._call(
            "curved", receivers, sources, table, settings, absorption, False, extra=(pointer(mass), pointer(times))
        )
        return charge, mass, times

    def sources(self, receivers, sources, table, settings, absorption):
        if self.native_sources:
            return self.resolved(receivers, sources, table, settings, absorption)[1:]
        return self._source_call("sources", receivers, sources, None, table, settings, absorption)

    def gradient(self, receivers, sources, derivatives, table, settings, absorption, *, resolved=False):
        """Differentiate source geometry at fixed cell energies and widths.

        Moving water boundaries instead use complete field differences, because they change which cells are present.
        ``resolved`` retains each source.
        """
        output = "source_gradient" if resolved else "charge_gradient"
        return self._source_call(output, receivers, sources, derivatives, table, settings, absorption)

    def straight(
        self, receivers, distance_mm, width_cm, energy_mev, start_mm, direction, lower_mm, upper_mm, table, settings,
        absorption, clock, acceptance_table
    ):
        """Straight reference light; preserve the two supplied time conventions.

        The aggregate diagnostic uses a constant muon velocity and phase index. Source-resolved likelihood timing
        instead uses the integrated muon flight time and group index. They are intentionally distinct.
        """
        cells = len(distance_mm)
        if (
            settings.apply_relative_efficiency or not settings.finite_disk or settings.aperture_mm <= 0
            or settings.reference_radius_mm <= 0 or len(acceptance_table) < 2
        ):
            raise ValueError("Straight electrons require finite-disk receivers without module efficiency")
        distance, start, tangent = [
            np.ascontiguousarray(a, dtype=np.float64) for a in (distance_mm, start_mm, direction)
        ]
        position, time = np.empty((cells, 3)), np.empty(cells)
        self.prepare(
            cells, pointer(distance), pointer(start), pointer(tangent), clock.velocity_mm_ns, clock.start_time_ns,
            clock.offset_ns, int(clock.compute_mean_time), pointer(position), pointer(time)
        )
        sources = ElectronSources(
            position, np.ascontiguousarray(np.broadcast_to(tangent, (cells, 3))), lower_mm, upper_mm, time, width_cm,
            energy_mev
        )
        shape = (cells, clock.timed_receivers) if clock.return_sources else (0, 0)
        source_charge, source_time = np.zeros(shape), np.full(shape, np.inf)
        columns = np.ascontiguousarray(clock.timing_column, dtype=np.int32)
        flight = np.ascontiguousarray(clock.source_flight_time_ns, dtype=np.float64)
        acceptance = np.ascontiguousarray(acceptance_table, dtype=np.float64)
        if (
            columns.shape != (len(receivers.position), ) or flight.shape != (cells, )
            or (clock.return_sources and np.any(columns >= clock.timed_receivers))
        ):
            raise ValueError("Invalid electron timing-column mapping")
        extra = (
            pointer(acceptance), len(acceptance), pointer(columns), clock.timed_receivers, int(clock.return_sources),
            pointer(flight), clock.start_time_ns, clock.source_time_per_mm, int(clock.return_source_times),
            pointer(source_charge), pointer(source_time), clock.phase_index, 1.0 / clock.light_speed_mm_ns
        )
        charge, mean_time = self._call(
            "straight", receivers, sources, table, settings, absorption, clock.compute_mean_time, extra
        )
        return charge, mean_time, source_charge, source_time
