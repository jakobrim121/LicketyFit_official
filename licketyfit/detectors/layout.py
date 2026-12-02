"""Flat detector geometry with no dependency on the old geometry object tree.

The NPZ contains numeric arrays and UTF-8 metadata, never Python objects. Track containment, PMT receivers and
blacksheet openings are separate fields: they describe different surfaces and must not be substituted for one another.
"""

from dataclasses import dataclass, fields
from pathlib import Path
import hashlib
import json
import numpy as np
from .volume import ConvexDetectorVolume
from .reflection_surfaces import ReflectionPrism, SurfaceOpenings
from .photon_boundary import PhotonBoundary

@dataclass(frozen=True)
class DetectorLayout:
    detector: str
    position_mm: np.ndarray
    inward_normal: np.ndarray
    geometry_id: np.ndarray
    module_slot: np.ndarray
    water: ConvexDetectorVolume
    reflection_prism: ReflectionPrism
    openings: SurfaceOpenings
    photon_boundary: PhotonBoundary
    metadata: dict

    @classmethod
    def load(cls, path, *, detector):
        """Read a byte-verified layout, retaining the original PMT array order.

        The companion JSON records where the geometry came from. Its hash detects accidental mixing of detector assets,
        rather than authorizing arbitrary pickled geometry code at import time.
        """
        path = Path(path)
        manifest = json.loads(path.with_suffix(".json").read_text())
        if manifest.get("schema") != "licketyfit_flat_geometry_v1":
            raise ValueError("Unsupported detector layout schema")
        if manifest.get("detector") != detector:
            raise ValueError("Detector layout does not match the selected profile")
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
            raise ValueError("Detector layout fingerprint mismatch")
        with np.load(path, allow_pickle=False) as archive:

            def read(name):
                value = archive[name]
                if value.ndim == 0:
                    return value.item()
                return np.ascontiguousarray(value)

            water = ConvexDetectorVolume(
                **{field.name: read("water_" + field.name)
                   for field in fields(ConvexDetectorVolume)}
            )
            prism = ReflectionPrism(
                **{field.name: read("reflection_" + field.name)
                   for field in fields(ReflectionPrism)}
            )
            openings = SurfaceOpenings(
                **{field.name: read("openings_" + field.name)
                   for field in fields(SurfaceOpenings)}
            )
            photon_boundary = PhotonBoundary(
                **{field.name: read("photon_" + field.name)
                   for field in fields(PhotonBoundary)}
            )
            layout = cls(
                detector, read("pmt_position_mm"), read("pmt_inward_normal"), read("pmt_geometry_id"),
                read("pmt_module_slot"), water, prism, openings, photon_boundary, manifest
            )
        layout.validate()
        return layout

    def validate(self):
        """Reject malformed receiver order or water geometry before fitting."""
        count = len(self.geometry_id)
        if (
            count == 0 or self.position_mm.shape != (count, 3) or self.inward_normal.shape != (count, 3)
            or self.module_slot.shape != (count, ) or len(np.unique(self.geometry_id)) != count
            or np.any(self.geometry_id // 100 != self.module_slot)
        ):
            raise ValueError("Inconsistent detector receiver arrays")
        if (
            np.any(~np.isfinite(self.position_mm)) or np.any(~np.isfinite(self.inward_normal))
            or not np.allclose(np.linalg.norm(self.inward_normal, axis=1), 1.0)
        ):
            raise ValueError("Invalid PMT position or normal")
        water = self.water
        if (
            water.locations.ndim != 2 or water.locations.shape[1] != 3
            or water.locations.shape != water.inward_axes.shape or water.axis_lo.shape != (3, )
            or water.axis_hi.shape != (3, ) or np.any(~np.isfinite(water.axis_lo))
            or np.any(~np.isfinite(water.axis_hi)) or np.any(water.axis_lo >= water.axis_hi)
        ):
            raise ValueError("Invalid active-water boundary")
        # Geometry objects are immutable by contract. Keep array writeability unchanged: compiled kernels specialize on
        # it, and the supplied fast fitter uses writable geometry arrays. No event is allowed to edit them.
