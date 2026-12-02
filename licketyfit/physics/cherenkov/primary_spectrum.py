"""Wavelength-resolved primary light and its consistent timing sources."""

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PrimarySpectrum:
    phase_index: np.ndarray
    yield_weight: np.ndarray
    attenuation_per_mm: np.ndarray
    time_per_mm: np.ndarray

    @classmethod
    def from_quadrature(
        cls, wavelength_nm, quadrature_weight, detection_efficiency, rayleigh_per_m, raman_per_m, optical_data
    ):
        """Combine the frozen water tables with the detector's spectral QE.

        Cherenkov emission contributes 1/lambda**2. Phase index determines the emission angle; Geant4 group velocity
        determines arrival time. Removal by absorption, Rayleigh scattering and Raman scattering is included once in the
        direct-light attenuation coefficient.
        """
        energy = optical_data["constants"]["hc_standard_eV_nm"] / wavelength_nm
        water = optical_data["water"]
        phase = np.interp(energy, water["energy_eV"], water["phase_refractive_index"])
        weight = quadrature_weight * detection_efficiency / wavelength_nm**2
        weight /= weight.sum()
        scattering = (rayleigh_per_m + raman_per_m) / 1000.0
        absorption_length = np.interp(energy, water["energy_eV"], water["absorption_length_mm"])
        if np.any(absorption_length <= 0) or not np.all(np.isfinite(absorption_length)):
            raise ValueError("Primary absorption lengths must be positive and finite")
        attenuation = scattering + 1 / absorption_length
        group = optical_data["group_velocity_g4_10_7_2"]
        slowness = 1 / np.interp(energy, group["energy_eV"], group["velocity_mm_per_ns"])
        arrays = [np.ascontiguousarray(a) for a in (phase, weight, attenuation, slowness)]
        for array in arrays:
            array.flags.writeable = False
        return cls(*arrays)

def primary_timing_sources(
    spectral_charge, spectral_time, source_indices, active_indices, channel_count, target_charge
):
    """Map primary wavelength sources to the event's timed PMTs.

    A final column normalization matches the total primary charge already used by the charge likelihood. PMTs with no
    primary light have infinite source time and zero source mass; they still receive indirect light.
    """
    if spectral_charge.shape[1] != len(source_indices):
        raise ValueError("Primary spectrum and receiver geometry disagree")
    lookup = np.full(channel_count, -1, dtype=int)
    lookup[source_indices] = np.arange(len(source_indices))
    columns = lookup[active_indices]
    supported = columns >= 0
    charge = np.zeros((len(spectral_charge), len(active_indices)))
    times = np.full_like(charge, np.inf)
    charge[:, supported] = np.maximum(spectral_charge[:, columns[supported]], 0.0)
    times[:, supported] = spectral_time[:, columns[supported]]
    total = charge.sum(axis=0)
    if np.any((target_charge > 1e-10) & (total <= 0)):
        raise ValueError("Positive primary charge has no wavelength sources")
    charge *= np.divide(target_charge, total, out=np.zeros_like(total), where=total > 0)[None, :]
    times = np.where(charge > 0, times, np.inf)
    return charge, times

def shift_spectral_sources(sources, mode, step):
    """Apply one local bend derivative while sharing all unchanged arrays."""
    shifted = dict(sources)
    shifted["mu"] = (np.asarray(sources["mu"]) + step * np.asarray(sources["mu_jacobian"])[:, :, mode])
    shifted["time_ns"] = (np.asarray(sources["time_ns"]) + step * np.asarray(sources["time_jacobian"])[:, :, mode])
    return shifted
