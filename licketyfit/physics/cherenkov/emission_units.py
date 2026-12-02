"""Common emission measure for primary and secondary Cherenkov sources.

The common measure is millimetres of saturated charged-particle track per unit cosine. It contains no receiver distance,
aperture, or PE response. Electron tables contain the same measure in cm per muon cm per unit cosine. The primary cone
is a unit-normalized density in cosine. Azimuth is uniform before the existing conditional source fields are applied.

The legacy kernels can consume this measure without a numerical change to their hot loops. Their different geometric
conventions are converted here, once at construction. The inherited detector light scale is retained and is not
estimated or adjusted by this module.
"""

from dataclasses import dataclass
import math

@dataclass(frozen=True)
class EmissionUnits:
    primary_coefficient: float
    aperture_mm: float

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.primary_coefficient, self.aperture_mm)):
            raise ValueError("Emission and receiver scales must be positive")

    def electron_kernel_scale(self, reference_radius_mm):
        """Convert cm/cosine emission to the legacy disk-ratio kernel.

        N0/r² = (2*N0/a²) * a²/(2*r²). The electron kernel instead
        divides its finite-disk factor by omega(reference). Multiplication
        by 10 mm/cm and this exact geometric ratio gives the common unit.
        This is a unit conversion, independent of any event or its energy.
        """
        if not math.isfinite(reference_radius_mm) or reference_radius_mm <= 0:
            raise ValueError("Reference radius must be positive")
        radius = math.hypot(reference_radius_mm, self.aperture_mm)
        return 20 * self.primary_coefficient / (radius * (radius + reference_radius_mm))
