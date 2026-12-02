"""WCTE mPMT construction and finite primary receiver surface.

The layout stores historical PMT reference points. The calibration supplies the measured construction's sphere center
and normal relative to those points, in module coordinates. Applying a survey still moves/rotates each module and
preserves individual PMT survey displacements. It never reads event positions, directions, photon histories, or
reconstruction residuals.
"""

from pathlib import Path
from functools import lru_cache
import hashlib
import json
import numpy as np

def module_frames(layout):
    for slot in np.unique(layout.module_slot):
        indices = np.flatnonzero(layout.module_slot == slot)
        ordered = indices[np.argsort(layout.geometry_id[indices] % 100)]
        if len(ordered) < 2 or layout.geometry_id[ordered[0]] % 100 != 0:
            raise ValueError("WCTE construction requires the central and first ring PMTs")
        first, second = ordered[:2]
        z = layout.inward_normal[first]
        x = layout.position_mm[second] - layout.position_mm[first]
        x = x - (x @ z) * z
        if np.linalg.norm(x) < 1e-6:
            raise ValueError("Degenerate WCTE module frame")
        x = x / np.linalg.norm(x)
        yield indices, first, np.array([x, np.cross(z, x), z]).T

@lru_cache(maxsize=1)
def cap_moments():
    """First surface moments under positive incident flux on the 53 mm cap."""
    height, weight = np.polynomial.legendre.leggauss(64)
    lower = 34.597 / 53.0
    height = (height + 1) * (1 - lower) / 2 + lower
    weight = weight * (1 - lower) / 2
    azimuth = 2 * np.pi * (np.arange(128) + 0.5) / 128
    radial = np.sqrt(1 - height * height)[:, None] * np.cos(azimuth)[None, :]
    grid = np.linspace(-0.8, 1.0, 1801)
    axial = []
    transverse = []
    for cosine in grid:
        flux = (np.maximum(cosine * height[:, None] + np.sqrt(1 - cosine * cosine) * radial, 0.0) * weight[:, None])
        total = flux.sum()
        axial.append((flux * height[:, None] * 53).sum() / total if total else 34.597)
        transverse.append((flux * radial * 53).sum() / total if total else np.sqrt(53**2 - 34.597**2))
    return grid, np.array(axial), np.array(transverse)

class WCTEPrimaryReceiver:
    def __init__(self, layout, calibration):
        path = Path(calibration)
        metadata = json.loads(path.with_suffix(".json").read_text())
        if (
            metadata.get("schema") != "wcte_mpmt_primary_reference_v1"
            or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]
        ):
            raise ValueError("Invalid WCTE primary-receiver construction calibration")
        with np.load(path, allow_pickle=False) as table:
            if not np.array_equal(table["geometry_id"], layout.geometry_id):
                raise ValueError("WCTE construction and layout PMT IDs differ")
            self.center = np.empty_like(layout.position_mm)
            self.normal = np.empty_like(layout.inward_normal)
            for indices, first, rotation in module_frames(layout):
                self.center[indices] = (
                    layout.position_mm[indices] + table["center_delta_local_mm"][indices] @ rotation.T
                )
                self.normal[indices] = (
                    layout.inward_normal[indices] + table["normal_delta_local"][indices] @ rotation.T
                )
        self.center = np.ascontiguousarray(self.center)
        self.normal = np.ascontiguousarray(self.normal)
        if not np.isfinite(self.center).all() or not np.allclose(np.linalg.norm(self.normal, axis=1), 1.0):
            raise ValueError("Invalid physical WCTE receiver geometry")
        self.metadata = metadata

    def positions(self, fixed):
        """Use the current global track hypothesis; hold it fixed over bends.

        This is the same separation of global pose and local bend parameters as the IWCD surface model. Global finite
        differences rebuild it.
        """
        delta = self.center - fixed["start"]
        direction = fixed["direction"]
        parallel = delta @ direction
        perpendicular = np.linalg.norm(delta - parallel[:, None] * direction, axis=1)
        coordinate = np.clip(
            parallel - perpendicular / np.sqrt(max(fixed["beta"][0]**2 * 1.344**2 - 1, 1e-12)), 0, fixed["s"][-1]
        )
        for _ in range(4):
            beta = np.interp(coordinate, fixed["s"], fixed["beta"])
            coordinate = np.clip(
                parallel - perpendicular / np.sqrt(np.maximum(beta * beta * 1.344**2 - 1, 1e-12)), 0, fixed["s"][-1]
            )
        source = fixed["start"] + coordinate[:, None] * direction
        toward = source - self.center
        toward /= np.maximum(np.linalg.norm(toward, axis=1), 1e-12)[:, None]
        cosine = np.clip(np.sum(toward * self.normal, axis=1), -1.0, 1.0)
        transverse = toward - cosine[:, None] * self.normal
        grid, axial, radial = cap_moments()
        return np.ascontiguousarray(
            self.center + np.interp(cosine, grid, axial)[:, None] * self.normal +
            (np.interp(cosine, grid, radial) / np.maximum(np.sqrt(1 - cosine * cosine), 1e-12))[:, None] * transverse
        )
