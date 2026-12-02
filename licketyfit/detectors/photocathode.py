"""R12199-02 photocathode surface centroid for IWCD primary-light geometry.

The stored coordinate is the centre of a 50 mm radius sphere whose exposed cap lies above z=30 mm. Positive incident
flux weights its first surface moment. This is a PMT geometry approximation, not a universal water law; WCTE therefore
selects its receiver geometry separately.
"""

from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np

class NegativeCapReference:
    """Retained reference coordinates when the straight ray faces backwards.

    Between cos(theta)=-0.8 and 0, part of the spherical cap still receives positive projected flux. The table stores
    cubic coefficients for its axial and transverse first moments. Its tiny endpoint adjustment (less than 0.0025 mm)
    joins the historical positive-facing quadrature.

    At cos(theta)<=-0.8 the projected flux is zero and a physical centroid is undefined. The supplied fitter uses a
    bounded rim-to-backpole coordinate convention there. This moves a reference point; it does not make a back-facing
    PMT sensitive to light.
    """

    SHA256 = "071151445eea335937541f9c987dfa25693226d51cfb9a60b1c2421c10b6451b"

    def __init__(self, path):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != self.SHA256:
            raise ValueError("Negative cap reference fingerprint mismatch")
        with np.load(path, allow_pickle=False) as table:
            grid = np.ascontiguousarray(table["grid"], dtype=np.float64)
            coefficients = np.ascontiguousarray(table["coefficients"], dtype=np.float64)
            bias = table["zero_compatibility_bias_mm"]
        if (
            grid.shape != (1025, ) or coefficients.shape != (4, 1024, 3) or not np.all(np.isfinite(coefficients))
            or grid[0] != -0.8 or grid[-1] != 0.0 or np.linalg.norm(bias) > 0.0025
        ):
            raise ValueError("Invalid negative cap reference table")
        grid.flags.writeable = coefficients.flags.writeable = False
        self.grid, self.coefficients = grid, coefficients

    def shift(self, toward_source, normal, cosine):
        transverse = toward_source - cosine[:, None] * normal
        shift = np.empty_like(toward_source)
        interior = cosine > -0.8
        if np.any(interior):
            facing = cosine[interior]
            interval = np.minimum(((facing + 0.8) * 1280.0).astype(np.int64), 1023)
            offset = (facing - self.grid[interval])[:, None]
            c = self.coefficients
            value = ((c[0, interval] * offset + c[1, interval]) * offset + c[2, interval]) * offset + c[3, interval]
            axial, radial = value[:, 0], value[:, 1]
            shift[interior] = (
                axial[:, None] * normal[interior] +
                (radial / np.sqrt(1 - facing * facing))[:, None] * transverse[interior]
            )
        outer = ~interior
        shift[outer] = 30.0 * normal[outer] + (40.0 / 0.6) * transverse[outer]
        return shift

@lru_cache(maxsize=1)
def partial_cap_table():
    height, weight = np.polynomial.legendre.leggauss(48)
    height, weight = (height + 1) * 0.2 + 0.6, weight * 0.2
    azimuth = 2 * np.pi * (np.arange(128) + 0.5) / 128
    transverse = np.sqrt(1 - height * height)[:, None] * np.cos(azimuth)[None, :]
    facing = np.linspace(0.0, 0.8, 801)
    moments = []
    for cosine in facing:
        flux = cosine * height[:, None] + np.sqrt(1 - cosine * cosine) * transverse
        measure = weight[:, None] * np.maximum(flux, 0.0)
        total = measure.sum()
        moments.append([(measure * height[:, None] * 50.0).sum() / total, (measure * transverse * 50.0).sum() / total])
    table = np.asarray(moments)
    facing.flags.writeable = table.flags.writeable = False
    return facing, table

def surface_centroid(toward_source, normal, negative_reference=None):
    cosine = np.clip(np.sum(toward_source * normal, axis=1), -1.0, 1.0)
    transverse = toward_source - cosine[:, None] * normal
    full = cosine >= 0.8
    partial = (cosine >= 0.0) & ~full
    shift = np.zeros_like(toward_source)
    shift[full] = (245.0 / 6) * normal[full] + (65.0 / (6 * cosine[full]))[:, None] * transverse[full]
    if np.any(partial):
        grid, table = partial_cap_table()
        facing = cosine[partial]
        axial = np.interp(facing, grid, table[:, 0])
        radial = np.interp(facing, grid, table[:, 1])
        shift[partial] = (
            axial[:, None] * normal[partial] + (radial / np.sqrt(1 - facing * facing))[:, None] * transverse[partial]
        )
    backwards = cosine < 0.0
    if negative_reference is not None and np.any(backwards):
        shift[backwards] = negative_reference.shift(toward_source[backwards], normal[backwards], cosine[backwards])
    return np.ascontiguousarray(shift)

def primary_receiver_positions(fixed, phase_index, positions, normals, negative_reference=None):
    """Shift receivers using a straight reference cone, fixed during bend fits.

    Four iterations locate reference illumination. The same shifted receiver enters primary charge and flight time. The
    optional negative reference preserves the supplied IWCD cap convention on the back-facing side.
    """
    displacement = positions - fixed["start"]
    direction, beta, distance = fixed["direction"], fixed["beta"], fixed["s"]
    parallel = displacement @ direction
    transverse = np.linalg.norm(displacement - parallel[:, None] * direction, axis=1)
    coordinate = np.clip(
        parallel - transverse / np.sqrt(max(beta[0]**2 * phase_index**2 - 1.0, 1e-12)), 0.0, distance[-1]
    )
    for _ in range(4):
        speed = np.interp(coordinate, distance, beta)
        coordinate = np.clip(
            parallel - transverse / np.sqrt(np.maximum(speed * speed * phase_index**2 - 1.0, 1e-12)), 0.0, distance[-1]
        )
    source = fixed["start"] + coordinate[:, None] * direction
    toward = source - positions
    toward /= np.maximum(np.linalg.norm(toward, axis=1), 1e-12)[:, None]
    effective = np.ascontiguousarray(positions + surface_centroid(toward, normals, negative_reference))
    effective.flags.writeable = False
    return effective
