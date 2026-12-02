"""One WCSim optical medium for every emitting charged-particle species.

No energy response is inferred here. Rates, group velocities and refractive indices come from the pinned simulation
inputs; Raman shifts follow its 3400 cm^-1 process. Direct removal and first-scatter sources use the same absorption +
Rayleigh + Raman hazard. QE after a Raman shift is evaluated at the outgoing wavelength, as in SensitiveDetector_Only
WCSim.
"""

from dataclasses import dataclass
import numpy as np
from ..physics.cherenkov.primary_spectrum import PrimarySpectrum
from ..physics.rayleigh.molecular_spectrum import SpectralMomentTable, legendre_rule
from .native_spectrum import integration_rule
from ..detectors.quantum_efficiency import QuantumEfficiencyCalibration

@dataclass(frozen=True)
class OpticalProperties:
    phase: np.ndarray
    group: np.ndarray
    absorption: np.ndarray
    rayleigh: np.ndarray
    raman: np.ndarray

    @property
    def removal(self):
        return self.absorption + self.rayleigh + self.raman

class SharedOpticalMedium:
    def __init__(
        self, optical_data, quantum_efficiency, *, wavelength_nodes=None, interval_order=8, raman_enabled=True
    ):
        self.data, self.qe = optical_data, quantum_efficiency
        if not isinstance(raman_enabled, (bool, np.bool_)):
            raise TypeError("Raman activation must be an explicit boolean")
        # Existence of a process implementation does not establish activation. The native control build's jobOptions.mac
        # explicitly disables Raman. True retains the earlier research prototype for paired comparisons; its old setting
        # is not asserted to match production.
        self.raman_enabled = bool(raman_enabled)
        if wavelength_nodes is None:
            knots = quantum_efficiency.wavelength_nm if isinstance(
                quantum_efficiency, QuantumEfficiencyCalibration
            ) else None
            self.wavelength_nm, self.quadrature = integration_rule(
                optical_data, order=interval_order, response_knots=knots
            )
        else:
            # Explicit legacy diagnostic; never mistake high order over one interval for convergence across piecewise
            # material/QE knots.
            x, w = legendre_rule(wavelength_nodes)
            self.wavelength_nm = 480 + 180 * x
            self.quadrature = 180 * w
        self.properties = self.at(self.wavelength_nm)
        self.detection_weight = (self.quadrature * self.qe(self.wavelength_nm) / self.wavelength_nm**2)
        normalizer = self.detection_weight.sum()
        if not np.isfinite(normalizer) or normalizer <= 0.0:
            raise ValueError("Quantum efficiency and optical material spectra need overlapping support")
        self.detection_weight /= normalizer

    def at(self, wavelength_nm):
        wavelength = np.asarray(wavelength_nm)
        data, water = self.data, self.data["water"]
        energy = data["constants"]["hc_standard_eV_nm"] / wavelength
        knots = np.asarray(water["energy_eV"])
        native_wavelength = data["constants"]["hc_standard_eV_nm"] / knots
        # WCSimOpRaman.cc installs this mean-free-path table and lets Geant4 interpolate it in photon energy.
        # Interpolating the coefficient or using a wavelength power law directly would define a different law.
        raman_lengths = 3703.7037 * 1000 * (native_wavelength / 488)**5.3
        group = data["group_velocity_g4_10_7_2"]
        values = OpticalProperties(
            np.interp(energy, knots, water["phase_refractive_index"]),
            data["constants"]["c_mm_per_ns"] / np.interp(energy, group["energy_eV"], group["velocity_mm_per_ns"]),
            1 / np.interp(energy, knots, water["absorption_length_mm"]),
            1 / np.interp(energy, knots, water["rayleigh_length_mm"]),
            (1 / np.interp(energy, knots, raman_lengths) if self.raman_enabled else np.zeros_like(energy, dtype=float))
        )
        if (
            any(np.any(~np.isfinite(a)) for a in values.__dict__.values()) or np.any(values.phase <= 0)
            or np.any(values.group <= 0) or np.any(values.absorption <= 0) or np.any(values.rayleigh <= 0)
            or np.any(values.raman < 0)
        ):
            raise ValueError("Nonphysical common optical properties")
        return values

    def primary_spectrum(self, *, bands=12):
        p = self.properties
        live = self.detection_weight > 0
        if bands is None:
            arrays = (
                p.phase[live], self.detection_weight[live], p.removal[live],
                p.group[live] / self.data["constants"]["c_mm_per_ns"]
            )
        else:
            # Positive band moments are calculated from material tables once. This is numerical integration, with no
            # particle-event inputs.
            edges = np.linspace(self.wavelength_nm[live].min(), self.wavelength_nm[live].max(), bands + 1)
            group = np.clip(np.searchsorted(edges, self.wavelength_nm, side="right") - 1, 0, bands - 1)
            weight = np.bincount(group, weights=self.detection_weight, minlength=bands)
            def average(value):
                return np.bincount(group, weights=self.detection_weight * value, minlength=bands) / weight

            # Preserve the Frank–Tamm integral exactly above threshold.
            phase = 1 / np.sqrt(average(1 / p.phase**2))
            arrays = (phase, weight, average(p.removal), average(p.group) / self.data["constants"]["c_mm_per_ns"])
        arrays = [np.ascontiguousarray(a) for a in arrays]
        for a in arrays:
            a.flags.writeable = False
        return PrimarySpectrum(*arrays)

    def survival(self, distance_mm):
        distance = np.asarray(distance_mm)
        return (np.exp(-distance[..., None] * self.properties.removal) @ self.detection_weight)

    def weights(self, beta, *, detected=True):
        beta = np.atleast_1d(beta)
        p = self.properties
        emission = np.maximum(1 - 1 / np.maximum(beta[:, None]**2 * p.phase**2, 1e-300), 0)
        spectrum = (self.detection_weight if detected else self.quadrature / self.wavelength_nm**2)
        weight = emission * spectrum
        total = weight.sum(1)
        return np.divide(weight, total[:, None], out=np.zeros_like(weight), where=total[:, None] > 0)

    def channels(self, beta):
        """Positive spectral moments of the same first-interaction operator."""
        beta = np.atleast_1d(beta)
        if len(beta) > 1 and np.all(beta == 1.0):
            if not hasattr(self, "_saturated_channels"):
                self._saturated_channels = self.channels(np.array([1.0]))
            return np.broadcast_to(self._saturated_channels, (len(beta), 2, 9)).copy()
        p, wave = self.properties, self.wavelength_nm
        outgoing = 1 / (1 / wave - 3400e-7)
        q = self.at(outgoing)
        ft = np.maximum(1 - 1 / np.maximum(beta[:, None]**2 * p.phase**2, 1e-300), 0)
        raw = ft * self.quadrature / wave**2
        detected = raw * self.qe(wave)
        total_detected = detected.sum(1)
        weights = np.divide(
            detected, total_detected[:, None], out=np.zeros_like(raw), where=total_detected[:, None] > 0
        )
        # Evaluate outgoing QE directly. Dividing by incoming QE incorrectly loses subthreshold-UV photons shifted into
        # the detectable band.
        shifted_weights = np.divide(
            raw * self.qe(outgoing), total_detected[:, None], out=np.zeros_like(raw), where=total_detected[:, None] > 0
        )
        result = np.zeros((len(weights), 2, 9))
        for ch, hazard, out, out_wave in ((0, weights * p.rayleigh, p, wave),
                                          (1, shifted_weights * p.raman, q, outgoing)):
            total = hazard.sum(1)
            # A disabled process carries exactly zero mass. Retain finite propagation coordinates in the rectangular
            # zero-weight channel so downstream code cannot divide by a fabricated zero index.
            norm = np.divide(hazard, total[:, None], out=weights.copy(), where=total[:, None] > 0)
            result[:, ch, 0] = total
            for col, value in ((1, p.removal), (2, out.removal), (3, p.phase), (4, p.group), (5, out.group), (7, wave),
                               (8, out_wave)):
                result[:, ch, col] = norm @ value
            # Both native processes retain fully polarized dipole scattering.
        return result

    def moment_table(self, grid):
        p = self.properties
        weights = self.weights(grid.direct_beta)
        terms = np.exp(-grid.direct_distance_mm[:, None] * p.removal)
        survival = weights @ terms.T
        group = weights @ (terms * p.group).T
        group = np.divide(group, survival, out=np.full_like(group, 1.0), where=survival > 0)
        return SpectralMomentTable(
            grid.beta, self.channels(grid.beta), grid.direct_beta, grid.direct_distance_mm, survival, group
        )
