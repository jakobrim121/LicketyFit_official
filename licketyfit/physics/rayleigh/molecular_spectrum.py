"""Detected spectral moments for first-interaction Rayleigh/Raman light.

The finite spectral quadrature, detector QE and water laws are explicit inputs. Rayleigh keeps the incoming wavelength.
Raman averages over the OH-stretch shift distribution and includes the outgoing/incoming QE ratio. Moment parameters use
mm⁻¹ so the geometry can remain in millimetres.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from ...optics.water_dispersion import WaterState, phase_index, group_index
from .molecular_scattering import (
    depolarization, rayleigh_coefficient, raman_coefficient, raman_quadrature, shifted_wavelength, total_coefficient
)

@dataclass(frozen=True)
class SpectralSettings:
    wavelength_nodes: int = 6
    raman_nodes: int = 8
    wavelength_min_nm: float = 300.0
    wavelength_max_nm: float = 660.0
    rayleigh_depolarization: str = "spectral_2026"
    raman_depolarization: str = "constant_0p20"
    rayleigh: bool = True
    raman: bool = True
    water: WaterState = WaterState()

    def validate(self):
        if min(self.wavelength_nodes, self.raman_nodes) < 2:
            raise ValueError("Spectral quadratures require at least two nodes")
        if not 0 < self.wavelength_min_nm < self.wavelength_max_nm:
            raise ValueError("Invalid wavelength interval")
        self.water.validate()

@lru_cache(maxsize=32)
def legendre_rule(nodes):
    position, weight = np.polynomial.legendre.leggauss(int(nodes))
    return np.ascontiguousarray(position), np.ascontiguousarray(weight)

@lru_cache(maxsize=32)
def spectral_arrays(settings, quantum_efficiency):
    """Return wavelength, integration weight, QE and five water properties."""
    settings.validate()
    x, w = legendre_rule(settings.wavelength_nodes)
    half = 0.5 * (settings.wavelength_max_nm - settings.wavelength_min_nm)
    middle = 0.5 * (settings.wavelength_max_nm + settings.wavelength_min_nm)
    wavelength, weight = middle + half * x, half * w
    state = settings.water
    phase = phase_index(wavelength, temperature_K=state.temperature_K, density_kg_m3=state.density_kg_m3)
    group = group_index(wavelength, temperature_K=state.temperature_K, density_kg_m3=state.density_kg_m3)
    qe = quantum_efficiency(wavelength)
    rayleigh = (
        rayleigh_coefficient(wavelength, water_state=state, depolarization_model=settings.rayleigh_depolarization)
        if settings.rayleigh else np.zeros_like(wavelength)
    )
    raman = (raman_coefficient(wavelength) if settings.raman else np.zeros_like(wavelength))
    ratio = depolarization(wavelength, model=settings.rayleigh_depolarization)
    result = tuple(
        np.ascontiguousarray(a, dtype=np.float64)
        for a in (wavelength, weight, qe, phase, group, rayleigh, raman, ratio)
    )
    for array in result:
        array.flags.writeable = False
    return result

def detected_spectrum(beta, settings, quantum_efficiency):
    beta = np.asarray(beta, dtype=np.float64)
    wavelength, quadrature, qe, phase, group, rayleigh, raman, ratio = spectral_arrays(settings, quantum_efficiency)
    emission = np.maximum(1.0 - 1.0 / np.maximum(beta.ravel()[:, None]**2 * phase[None, :]**2, 1e-300), 0.0)
    spectrum = quadrature[None, :] * qe[None, :] * emission / (wavelength[None, :]**2)
    total = np.sum(spectrum, axis=1)
    weight = np.divide(spectrum, total[:, None], out=np.zeros_like(spectrum), where=total[:, None] > 0.0)
    return weight, (wavelength, phase, group, rayleigh, raman, ratio), beta.shape

def channel_parameters(beta, settings, quantum_efficiency):
    """Return the two spectral-moment channels: 0 Rayleigh, 1 Raman."""
    weights, arrays, _ = detected_spectrum(np.asarray([float(beta)]), settings, quantum_efficiency)
    weight = weights[0]
    wavelength, phase, group, rayleigh_m, raman_m, ratio = arrays
    rayleigh, raman = rayleigh_m / 1000.0, raman_m / 1000.0
    total = rayleigh + raman
    result = {}
    hazard = weight * rayleigh
    rate = float(np.sum(hazard))
    if settings.rayleigh and rate > 0.0:
        normalized = hazard / rate
        result[0] = dict(
            hazard_mm_inv=rate, incident_b_mm_inv=float(np.sum(normalized * total)),
            outgoing_b_mm_inv=float(np.sum(normalized * total)), n_phase=float(np.sum(normalized * phase)),
            n_group_in=float(np.sum(normalized * group)), n_group_out=float(np.sum(normalized * group)),
            depolarization=float(np.sum(normalized * ratio)), wavelength_in_nm=float(np.sum(normalized * wavelength)),
            wavelength_out_nm=float(np.sum(normalized * wavelength))
        )
    if settings.raman:
        shift, shift_weight, shift_ratio = raman_quadrature(settings.raman_nodes, settings.raman_depolarization)
        outgoing = shifted_wavelength(wavelength[:, None], shift[None, :])
        incoming_qe, outgoing_qe = quantum_efficiency(wavelength)[:, None], quantum_efficiency(outgoing)
        qe_ratio = np.divide(outgoing_qe, incoming_qe, out=np.zeros_like(outgoing_qe), where=incoming_qe > 0.0)
        branch = weight[:, None] * raman[:, None] * shift_weight[None, :] * qe_ratio
        rate = float(np.sum(branch))
        if rate > 0.0:
            normalized = branch / rate
            group_out = group_index(
                outgoing, temperature_K=settings.water.temperature_K, density_kg_m3=settings.water.density_kg_m3
            )
            coefficient_out = (
                total_coefficient(
                    outgoing, water_state=settings.water,
                    rayleigh_depolarization_model=settings.rayleigh_depolarization, include_rayleigh=settings.rayleigh,
                    include_raman=settings.raman
                ) / 1000.0
            )
            result[1] = dict(
                hazard_mm_inv=rate, incident_b_mm_inv=float(np.sum(normalized * total[:, None])),
                outgoing_b_mm_inv=float(np.sum(normalized * coefficient_out)
                                        ), n_phase=float(np.sum(normalized * phase[:, None])
                                                         ), n_group_in=float(np.sum(normalized * group[:, None])),
                n_group_out=float(np.sum(normalized * group_out)
                                  ), depolarization=float(np.sum(normalized * shift_ratio[None, :])),
                wavelength_in_nm=float(np.sum(normalized * wavelength[:, None])),
                wavelength_out_nm=float(np.sum(normalized * outgoing))
            )
    return result

PARAMETER_NAMES = (
    "hazard_mm_inv", "incident_b_mm_inv", "outgoing_b_mm_inv", "n_phase", "n_group_in", "n_group_out", "depolarization",
    "wavelength_in_nm", "wavelength_out_nm"
)

@dataclass(frozen=True)
class SpectralMomentTable:
    beta: np.ndarray
    parameters: np.ndarray
    direct_beta: np.ndarray
    direct_distance_mm: np.ndarray
    direct_survival: np.ndarray
    direct_group_index: np.ndarray

    @classmethod
    def load(cls, path, settings, *, response_name):
        """Load the supplied deterministic acceleration table for its exact configuration.

        A mismatch is explicit; the caller may use channel_parameters instead. These moments were calculated from the
        analytic laws, not fit to events.
        """
        expected = SpectralSettings()
        if settings != expected or response_name != "r14374_relative_qe":
            raise ValueError("The supplied spectral table does not match this configuration")
        with np.load(path, allow_pickle=False) as data:
            if (
                str(data["spectral_mode"].item()) != "moment"
                or int(data["n_wavelength_nodes"]) != settings.wavelength_nodes
                or int(data["n_raman_shift_nodes"]) != settings.raman_nodes
                or float(data["wavelength_min_nm"]) != settings.wavelength_min_nm
                or float(data["wavelength_max_nm"]) != settings.wavelength_max_nm
                or tuple(data["param_names"].tolist()) != PARAMETER_NAMES
            ):
                raise ValueError("Spectral table metadata mismatch")
            arrays = [
                np.ascontiguousarray(data[key], dtype=np.float64) for key in (
                    "beta_grid", "channel_params", "direct_beta_grid", "direct_path_grid_mm", "direct_survival",
                    "direct_group_index"
                )
            ]
        for array in arrays:
            array.flags.writeable = False
        return cls(*arrays)

    def interpolate_channels(self, beta):
        beta = np.asarray(beta, dtype=np.float64)
        index = np.searchsorted(self.beta, beta, side="right") - 1
        index = np.clip(index, 0, self.beta.size - 2)
        fraction = np.divide(
            beta - self.beta[index], self.beta[index + 1] - self.beta[index], out=np.zeros_like(beta),
            where=self.beta[index + 1] > self.beta[index]
        )
        fraction = np.clip(fraction, 0.0, 1.0)
        lower, upper = self.parameters[index], self.parameters[index + 1]
        parameters = lower + fraction[:, None, None] * (upper - lower)
        return parameters[:, :, 0] > 0.0, parameters
