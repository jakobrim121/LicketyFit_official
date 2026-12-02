"""Fast receiver integration of the wavelength-resolved primary field.

The array interface is explicit: this module knows no emitter, event, detector name, environment settings, or optimizer
state. Both detectors use these same kernels with their own receivers and acceptance tables.
"""

import ctypes
from licketyfit.numerics.native import array_address
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from ...detectors.angular_acceptance import native_acceptance

@dataclass(frozen=True)
class PrimaryGeometry:
    receiver_position: np.ndarray
    receiver_normal: np.ndarray
    distance: np.ndarray
    position: np.ndarray
    tangent: np.ndarray
    position_derivative: np.ndarray
    tangent_derivative: np.ndarray
    beta: np.ndarray
    cone_cosine: np.ndarray
    particle_time: np.ndarray
    residual_covariance: np.ndarray
    transverse_first: np.ndarray
    transverse_second: np.ndarray
    module_type: np.ndarray
    relative_efficiency: np.ndarray
    frame_derivative: np.ndarray | None = None

@dataclass(frozen=True)
class PrimarySettings:
    aperture_mm: float
    yield_normalization: float
    reference_radius_mm: float
    intensity: float
    start_time_ns: float
    mean_time_per_mm: float
    facing_width: float
    facing_centered: bool
    apply_relative_efficiency: bool
    reference_saturation: float
    support_only: bool = False
    chromatic_cosine_variance: float = 0.0

@dataclass(frozen=True)
class PrimaryResponse:
    charge: np.ndarray
    charge_derivative: np.ndarray
    time: np.ndarray
    time_derivative: np.ndarray
    emission_distance: np.ndarray
    spectral_charge: np.ndarray
    spectral_time: np.ndarray
    spectral_charge_derivative: np.ndarray
    spectral_time_derivative: np.ndarray

    def arrays(self):
        return (
            self.charge, self.charge_derivative, self.time, self.time_derivative, self.emission_distance,
            self.spectral_charge, self.spectral_time, self.spectral_charge_derivative, self.spectral_time_derivative
        )

def primary_call(
    kernel, dimensions, arrays, settings, spectrum, codes, efficiency, acceptance, outputs, *, support_only=0
):
    """Call a primary-light output policy with the common physical inputs.

    The geometry arrays precede seven scalar settings, four spectral arrays and the detector readout. Callers retain
    geometry ownership. Local arrays below stay alive throughout the synchronous C++ call. Every output policy uses this
    same ordering; dimensions and output buffers select its result.
    """
    spectral = [
        np.ascontiguousarray(a, dtype=np.float64)
        for a in (spectrum.phase_index, spectrum.yield_weight, spectrum.attenuation_per_mm, spectrum.time_per_mm)
    ]
    codes = np.ascontiguousarray(codes, dtype=np.int64)
    efficiency = np.ascontiguousarray(efficiency, dtype=np.float64)
    bins = efficiency.shape[1] if efficiency.ndim == 2 else 0
    scalars = [
        settings.aperture_mm, settings.yield_normalization, settings.reference_radius_mm, settings.intensity,
        settings.start_time_ns, settings.mean_time_per_mm, settings.facing_width
    ]
    return kernel(
        *dimensions, *map(array_address, arrays), *map(float, scalars), int(settings.facing_centered),
        float(settings.chromatic_cosine_variance), int(support_only), len(spectral[0]),
        *map(array_address, spectral[:3]), float(settings.reference_saturation), array_address(spectral[3]),
        int(settings.apply_relative_efficiency), bins, array_address(codes), array_address(efficiency),
        array_address(acceptance), *map(array_address, outputs)
    )

class PrimaryBackend:
    """Own the compiled value and Jacobian kernels for one fitter instance.

    Separate entry points avoid allocating or calculating derivatives in ordinary objective evaluations. The shared
    interval header documents the Gaussian integration and the rounding-sensitive difference between them.
    """
    def __init__(self, compiler, acceptance):
        self.acceptance = native_acceptance(acceptance, compiler.fused_arithmetic)
        directory = Path(__file__).resolve().parents[2] / "numerics/native"
        pointer, real, integer = ctypes.c_void_p, ctypes.c_double, ctypes.c_int
        common = [real] * 7 + [integer, real, integer, integer] + [pointer] * 3
        common += [real, pointer, integer, integer, pointer, pointer, pointer]
        self.kernels = {}
        for derivative in (False, True):
            name = "primary_derivative" if derivative else "primary_scalar"
            library = compiler.load(directory / (name + ".cpp"))
            if library is None:
                raise RuntimeError(f"Primary native kernel unavailable: {compiler.status[name + '.cpp']}")
            kernel = getattr(library, name)
            kernel.argtypes = ([integer] * (3 if derivative else 2) + [pointer] * (14 if derivative else 11) + common +
                               [pointer] * (9 if derivative else 5))
            kernel.restype = integer
            self.kernels[derivative] = kernel

    def evaluate(self, geometry, settings, spectrum):
        """Return charge, weighted times, source locations and their derivatives.

        Coordinates are mm and times ns. Jacobians use standardized bend coefficients as their final axis. A zero-sized
        axis selects the value kernel. Inputs are already checked physical paths; this boundary checks shapes needed to
        keep the native array access safe.
        """
        g, c = geometry, settings
        receivers, nodes = len(g.receiver_position), len(g.distance)
        modes, wavelengths = g.position_derivative.shape[-1], len(spectrum.phase_index)
        if nodes < 2 or wavelengths < 1:
            raise ValueError("Primary integration needs a path interval and wavelengths")
        if (
            g.receiver_position.shape != (receivers, 3) or g.receiver_normal.shape != (receivers, 3)
            or g.position.shape != (nodes, 3) or g.tangent.shape != (nodes, 3)
            or g.position_derivative.shape != (nodes, 3, modes) or g.tangent_derivative.shape != (nodes, 3, modes)
            or g.residual_covariance.shape != (nodes, 2, 2) or g.transverse_first.shape != (3, )
            or g.transverse_second.shape != (3, ) or g.module_type.shape != (receivers, )
            or any(a.shape != (nodes, ) for a in (g.beta, g.cone_cosine, g.particle_time)) or any(
                a.shape != (wavelengths, )
                for a in (spectrum.yield_weight, spectrum.attenuation_per_mm, spectrum.time_per_mm)
            )
        ):
            raise ValueError("Inconsistent primary receiver or path array shapes")
        efficiency = np.ascontiguousarray(g.relative_efficiency, dtype=np.float64)
        codes = np.ascontiguousarray(g.module_type, dtype=np.int64)
        bins = efficiency.shape[1] if efficiency.ndim == 2 else 0
        if c.apply_relative_efficiency and (bins < 2 or np.any(codes >= len(efficiency))):
            raise ValueError("Module type is outside the relative-efficiency table")

        inputs = [g.receiver_position, g.receiver_normal, g.distance, g.position, g.tangent]
        dimensions = [receivers, nodes]
        if modes:
            dimensions.append(modes)
            inputs += [g.position_derivative, g.tangent_derivative]
        inputs += [
            g.beta, g.cone_cosine, g.particle_time, g.residual_covariance, g.transverse_first, g.transverse_second
        ]
        if modes:
            inputs.append(np.zeros((2, 3, modes)) if g.frame_derivative is None else g.frame_derivative)
        arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in inputs]
        charge, time, source = (np.empty(receivers), np.empty(receivers), np.empty(receivers))
        spectral_charge = np.empty((wavelengths, receivers))
        spectral_time, derivative = np.empty_like(spectral_charge), np.empty((receivers, modes))
        time_derivative, spectral_derivative = np.empty_like(derivative), np.empty((wavelengths, receivers, modes))
        spectral_time_derivative = np.empty_like(spectral_derivative)
        outputs = [charge, time, source, spectral_charge, spectral_time]
        if modes:
            outputs += [derivative, time_derivative, spectral_derivative, spectral_time_derivative]
        status = primary_call(
            self.kernels[bool(modes)], dimensions, arrays, c, spectrum, codes, efficiency, self.acceptance, outputs,
            support_only=c.support_only
        )
        if status:
            raise RuntimeError(f"Primary integration failed with status {status}")
        return PrimaryResponse(
            charge, derivative, time, time_derivative, source, spectral_charge, spectral_time, spectral_derivative,
            spectral_time_derivative
        )
