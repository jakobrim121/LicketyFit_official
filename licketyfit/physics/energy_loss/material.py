"""One consistent mean energy-loss curve for range, beta, clocks and dE/dx.

The numerical law is detector independent. The selected material is not: the bundled custom-WCSim-water table describes
its declared simulation hypothesis and must not silently stand in for measured WCTE water properties.

The fitted range ends at the primary Cherenkov threshold. It excludes the subthreshold distance during which secondary
electrons may still emit light.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.integrate import cumulative_trapezoid

MUON_MASS_MEV = 105.6583755
LIGHT_SPEED_MM_PER_NS = 299.792458

@dataclass(frozen=True)
class MaterialCurve:
    """Immutable table with an explicit material identity and physical units.

    ``clock_ns`` is the integral of 1/(beta*c) from zero remaining range to each tabulated range. Differences of this
    antiderivative give flight time. ``stopping_mev_per_mm`` is supplied by the material calculation; deriving it by
    differencing nearly coincident range entries is deliberately avoided.
    """

    kinetic_energy_mev: np.ndarray
    visible_range_mm: np.ndarray
    stopping_mev_per_mm: np.ndarray
    clock_ns: np.ndarray
    table_sha256: str
    metadata: dict
    table_path: Path

    @classmethod
    def read(cls, table_path, manifest_path=None):
        """Load and validate once, before the timed event loop.

        The manifest binds bytes, particle, phase index and range convention. No fitted event, truth trajectory or
        detector gain enters this table.
        """
        table_path = Path(table_path)
        manifest_path = (Path(manifest_path) if manifest_path else table_path.with_suffix(".json"))
        metadata = json.loads(manifest_path.read_text())
        digest = hashlib.sha256(table_path.read_bytes()).hexdigest()
        if metadata.get("schema") not in {"explicit_muon_material_range_v1", "explicit_particle_material_range_v1"}:
            raise ValueError("Unsupported material table schema")
        if digest != metadata.get("table_sha256"):
            raise ValueError("Material fingerprint mismatch")
        mass = metadata.get("particle_mass_mev", metadata.get("muon_mass_mev"))
        if mass is None or not np.isfinite(mass) or mass <= 0:
            raise ValueError("Material table needs a positive particle mass")
        with np.load(table_path, allow_pickle=False) as table:
            energy = np.array(table["kinetic_energy_mev"], dtype=float)
            distance = np.array(table["visible_range_mm"], dtype=float)
            stopping = np.array(table["unrestricted_stop_mev_per_mm"], dtype=float)
        if (energy.ndim != 1 or len(energy) < 2 or energy.shape != distance.shape or energy.shape != stopping.shape):
            raise ValueError("Material arrays must be matching one-dimensional grids")
        if any(not np.all(np.isfinite(array)) for array in (energy, distance, stopping)):
            raise ValueError("Material table contains nonfinite values")
        if (
            distance[0] != 0 or np.any(np.diff(distance) <= 0) or np.any(np.diff(energy) <= 0) or np.min(stopping) <= 0
        ):
            raise ValueError("Material table is not physically monotone")
        if abs(energy[0] - metadata["threshold_kinetic_energy_mev"]) > 1e-12:
            raise ValueError("Material table and threshold disagree")
        if abs(energy[-1] - metadata["domain_mev"][1]) > 1e-6:
            raise ValueError("Material table and energy domain disagree")

        # Keep these operations in the same order as the supplied fitter.
        beta = np.sqrt(energy * (energy + 2 * mass)) / (energy + mass)
        clock = cumulative_trapezoid(1 / beta / LIGHT_SPEED_MM_PER_NS, distance, initial=0)
        for array in (energy, distance, stopping, clock):
            array.flags.writeable = False
        return cls(energy, distance, stopping, clock, digest, metadata, table_path)

    def energy_to_range_mm(self, kinetic_energy_mev):
        """Above-threshold range; preserve the supplied endpoint clamps."""
        values = np.asarray(kinetic_energy_mev, dtype=float)
        if np.any(~np.isfinite(values)):
            raise ValueError("Nonfinite particle energy")
        result = np.interp(
            values, self.kinetic_energy_mev, self.visible_range_mm, left=0.0, right=self.visible_range_mm[-1]
        )
        return float(result) if np.ndim(result) == 0 else result

    def range_mm_to_energy(self, range_mm):
        """Inverse mean range relation, including the threshold at zero range."""
        values = np.asarray(range_mm, dtype=float)
        if np.any(~np.isfinite(values)):
            raise ValueError("Nonfinite particle range")
        result = np.interp(values, self.visible_range_mm, self.kinetic_energy_mev)
        return float(result) if np.ndim(result) == 0 else result

    # These names describe the same arrays to the generic range interface.

    @property
    def threshold_mev(self):
        return self.metadata["threshold_kinetic_energy_mev"]

    @property
    def mass_mev(self):
        return self.metadata.get("particle_mass_mev", self.metadata.get("muon_mass_mev"))

    @property
    def particle(self):
        return self.metadata.get("particle", "muon")
