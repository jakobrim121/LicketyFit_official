"""Historical mean-loss approximation used to find the initial straight track.

The final fit uses ``MaterialCurve`` and the declared WCSim water model. Keeping this inexpensive seed law preserves the
supplied optimizer's starting point. The separate class makes that approximation visible: it is not a second choice of
material for the final likelihood.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np

@dataclass(frozen=True)
class SeedMaterial:
    kinetic_energy_mev: np.ndarray
    visible_range_mm: np.ndarray
    stopping_mev_per_mm: np.ndarray
    clock_range_mm: np.ndarray
    clock_ns: np.ndarray
    angle_energy_mev: np.ndarray
    cone_angle_rad: np.ndarray
    metadata: dict

    @classmethod
    def read(cls, path):
        """Load the compact numeric tables and verify their recorded origin."""
        path = Path(path)
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata.get("schema") not in {"seed_muon_stopping_v2", "seed_particle_stopping_v1"}:
            raise ValueError("Unsupported seed material schema")
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["table_sha256"]:
            raise ValueError("Seed material fingerprint mismatch")
        names = (
            "kinetic_energy_mev", "visible_range_mm", "stopping_mev_per_mm", "clock_range_mm", "clock_ns",
            "angle_energy_mev"
        )
        with np.load(path, allow_pickle=False) as table:
            arrays = [np.ascontiguousarray(table[name], dtype=np.float64) for name in names]
        # The supplied seed generates these angles with the local NumPy math library. Shipping a table evaluated on
        # another platform changes its last bits and can alter optimizer decisions. Retain the formula and its operation
        # order; compute this small table once at construction.
        gamma = 1.0 + arrays[-1] / metadata["particle_mass_mev"]
        beta2 = 1.0 - 1.0 / np.maximum(gamma, 1.0)**2
        beta = np.sqrt(np.clip(beta2, 0.0, None))
        phase_index = metadata["phase_index"]
        angle = np.zeros_like(arrays[-1])
        above = phase_index * beta > 1.0
        angle[above] = np.arccos(np.clip(1.0 / (phase_index * beta[above]), -1.0, 1.0))
        arrays.append(angle)
        if any(a.ndim != 1 or len(a) < 2 or np.any(~np.isfinite(a)) for a in arrays):
            raise ValueError("Invalid seed material arrays")
        energy, distance, stopping, clock_distance, clock, angle_energy, angle = arrays
        if (
            energy.shape != distance.shape or energy.shape != stopping.shape or clock_distance.shape != clock.shape
            or angle_energy.shape != angle.shape
            or any(np.any(np.diff(a) <= 0) for a in (energy, distance, clock_distance, angle_energy))
            or np.any(stopping <= 0) or np.any(np.diff(clock) < 0)
        ):
            raise ValueError("Seed material grids are inconsistent or nonmonotone")
        # Preserve the reference's writable-array Numba signatures. Consumers treat these shared tables as immutable and
        # never edit their contents.
        return cls(*arrays, metadata)

    def energy_to_range_mm(self, energy_mev):
        """Retain the seed's historical positive lower-range clamp."""
        result = np.interp(energy_mev, self.kinetic_energy_mev, self.visible_range_mm)
        return float(result) if np.ndim(result) == 0 else result

    def range_mm_to_energy(self, range_mm):
        result = np.interp(range_mm, self.visible_range_mm, self.kinetic_energy_mev)
        return float(result) if np.ndim(result) == 0 else result

    @property
    def mass_mev(self):
        return self.metadata["particle_mass_mev"]

    @property
    def threshold_mev(self):
        return self.metadata["threshold_mev"]

    @property
    def primary_normalization(self):
        return self.metadata["primary_normalization"]
