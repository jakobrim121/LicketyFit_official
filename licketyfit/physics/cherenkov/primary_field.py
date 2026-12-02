"""Compose a curved primary field from path physics and detector receivers."""

from dataclasses import replace
import numpy as np
from .primary_backend import PrimaryGeometry, PrimaryResponse
from ...optics.receiver_support import receiver_mask
from ...trajectory.path_factory import PathFactory

class PrimaryField:
    def __init__(self, backend, spectrum, settings, position, normal, module_type, relative_efficiency):
        self.backend, self.spectrum, self.settings = backend, spectrum, settings
        self.position, self.normal = position, normal
        self.module_type, self.relative_efficiency = module_type, relative_efficiency

    def selected(self, indices):
        """Reuse backend and spectrum with a fixed subset of receiver geometry."""
        return PrimaryField(
            self.backend, self.spectrum, self.settings, np.ascontiguousarray(self.position[indices]),
            np.ascontiguousarray(self.normal[indices]), np.ascontiguousarray(self.module_type[indices]),
            self.relative_efficiency
        )

    def evaluate(self, fixed, path, *, support_only=False):
        """Cull provably empty receivers, then restore the original PMT order.

        The spectrum's widest cone bounds the support test. Removed receivers have exactly zero light under the retained
        eight-sigma approximation. No PMT is removed because of observed charge or simulated truth.
        """
        covariance = PathFactory.covariance_on_path(fixed, path)
        cone_range = np.array([
            1.0 / (np.max(path["beta"]) * np.max(self.spectrum.phase_index)),
            1.0 / (np.min(path["beta"]) * np.min(self.spectrum.phase_index))
        ])
        mask = receiver_mask(
            self.position, path["s"], path["position"], path["tangent"], path["beta"], cone_range, covariance,
            self.settings.aperture_mm, self.settings.chromatic_cosine_variance
        )
        derivative = path.get("position_derivative", np.zeros((len(path["s"]), 3, 0)))
        tangent_derivative = path.get("tangent_derivative_coeff", np.zeros_like(derivative))
        geometry = PrimaryGeometry(
            self.position[mask], self.normal[mask], path["s"], path["position"], path["tangent"], derivative,
            tangent_derivative, path["beta"], path["cos_cherenkov"], path["particle_time_ns"], covariance, fixed["e1"],
            fixed["e2"], self.module_type[mask], self.relative_efficiency, path.get("frame_derivative")
        )
        result = self.backend.evaluate(geometry, replace(self.settings, support_only=support_only), self.spectrum)
        count, modes, wavelengths = (len(mask), derivative.shape[-1], len(self.spectrum.phase_index))
        charge, time, source = (np.zeros(count), np.full(count, np.nan), np.full(count, np.nan))
        gradient, time_gradient = np.zeros((count, modes)), np.zeros((count, modes))
        spectral_charge = np.zeros((wavelengths, count))
        spectral_time, spectral_gradient = np.full_like(spectral_charge, np.inf), np.zeros((wavelengths, count, modes))
        spectral_time_gradient = np.zeros_like(spectral_gradient)
        charge[mask], gradient[mask] = result.charge, result.charge_derivative
        time[mask], time_gradient[mask], source[mask] = (result.time, result.time_derivative, result.emission_distance)
        spectral_charge[:, mask], spectral_time[:, mask] = (result.spectral_charge, result.spectral_time)
        spectral_gradient[:, mask], spectral_time_gradient[:, mask] = (
            result.spectral_charge_derivative, result.spectral_time_derivative
        )
        return PrimaryResponse(
            charge, gradient, time, time_gradient, source, spectral_charge, spectral_time, spectral_gradient,
            spectral_time_gradient
        )
