"""The selected joint secondary-light law, expressed without runtime patches.

This object depends only on physical tables, range and loss coordinate. Observed PMT charges, simulation truth and
fitted calibration data never enter the source statistics. Detector transport is handled separately.
"""

from functools import lru_cache
import numpy as np
from scipy.integrate import cumulative_trapezoid
from ..energy_loss.energy_fluctuations import (DATA, law, collisions, conditional_view, light_moments, palm_weight)
from .native_source import NativeSource
from ..energy_loss.collision_process import using_physics_data
from .collision_backend import CollisionMoments
from .conditional_moments import moments
from .tail_coupling import verified_solve
from .kernel import CovarianceKernel
from . import azimuth

class SourceStatistics:
    def __init__(self, compiler, *, degree=1024, angular_bins=480, data=DATA):
        self.physics_data = data
        # This release ships the native QE source for both detectors. Missing physics assets are errors, rather than a
        # different source law.
        self.collision_moment_backend = CollisionMoments(compiler)
        with using_physics_data(data):
            self.polar = NativeSource(
                data, collision_moments=self.collision_moment_backend, degree=degree, angular_bins=angular_bins
            )
        self.family = dict(np.load(data / "electron_angular_covariance.npz"))
        self.azimuth = dict(np.load(data / "electron_azimuth.npz"))
        self.kernel = CovarianceKernel(compiler)
        self.fast_iwcd = False
        self.physical_grid = None

    @lru_cache(maxsize=32)
    def physical_inputs(self, radius, loss):
        """Shared physical moments for scored closures and their derivatives.

        Returned arrays are internal immutable inputs to the covariance solver.
        """
        distribution = law(float(radius))
        stable, location = conditional_view(distribution, float(loss))
        mean, covariance = moments(stable, location, self.polar.marks, self.family)
        fraction, mass, density = self.polar.covariance_fields(float(radius), float(loss))
        joint = mass[:, None] * density
        joint *= mean[0] / joint.sum()
        diagnostics = distribution["diagnostics"]
        return dict(
            J=joint, s=fraction, mu=self.polar.cosine, C=covariance, visible=float(mean[0]),
            tail=diagnostics["tail_mean_source"], tail_variance=diagnostics["tail_variance_source"],
            zero=light_moments(distribution, float(loss))[2]
        )

    @lru_cache(maxsize=192)
    def parameters(self, range_mm, coordinate):
        """Four positive shape fields and the remaining Gamma amplitude law.

        The Gaussian fields describe correlated birth-position and angular fluctuations. A common positive Gamma
        amplitude represents variance left after those fields. The subthreshold segment receives its own fourth field,
        with exactly zero visible–tail second covariance.
        """
        if self.physical_grid is not None:
            tabulated = self.physical_grid.response(range_mm, coordinate)
            if tabulated is not None:
                zero = light_moments(law(float(range_mm)), coordinate)[2]
                variance = tabulated[0]["residual_amplitude_variance"]
                if zero < 1 and variance > zero / (1 - zero):
                    return tabulated[0]
        p = self.physical_inputs(range_mm, coordinate)
        return verified_solve(
            p["J"], p["s"], p["mu"], p["C"], p["visible"], p["tail"], tail_variance=p["tail_variance"],
            zero_atom=p["zero"], kernel=self.kernel
        )

    @lru_cache(maxsize=192)
    def azimuth_coefficients(self, range_mm, coordinate):
        if self.physical_grid is not None:
            tabulated = self.physical_grid.response(range_mm, coordinate)
            if tabulated is not None and "azimuth_coefficients" in tabulated[0]:
                return tabulated[0]["azimuth_coefficients"]
        distribution = law(float(range_mm))
        stable, location = conditional_view(distribution, coordinate)
        transfer = collisions(distribution["k"])[3]
        mean, variance, _ = light_moments(distribution, coordinate)
        target = azimuth.physical_covariance(
            stable, location, self.azimuth["source_energy"], self.azimuth["source_cross_coefficients"], transfer,
            source_mean_mass=self.azimuth.get("source_mean_mass")
        )
        target /= mean * mean + variance
        _, angular_mean, _ = self.polar.fields(range_mm, coordinate)
        return azimuth.solve(target, angular_mean, self.polar.cosine)[0]

    def amplitude_law(self, range_mm, coordinate, parameters=None):
        """Residual light variance after the four explicit Gaussian fields.

        The absolute source mean remains the physical conditional mean. The Gamma amplitude is measured relative to the
        unconditional source yield. Return scalar moments at this loss coordinate rather than a table of synthetic
        amplitude values. The covariance parameters can come from the physical grid; the conditional mean and zero
        probability use law().
        """
        distribution = law(float(range_mm))
        parameter = (self.parameters(range_mm, coordinate) if parameters is None else parameters)
        mean, _, atom = light_moments(distribution, coordinate)
        return dict(
            mean=mean, variance=mean * mean * parameter["residual_amplitude_variance"], zero_probability=atom,
            reference_mean=distribution["diagnostics"]["mean_source"]
        )

    @lru_cache(maxsize=192)
    def cumulative_light(self, range_mm, coordinate):
        """Palm-conditioned visible light integrated along the muon path."""
        distribution = law(float(range_mm))
        stable, location = conditional_view(distribution, coordinate)
        probability = float(np.interp(location, stable["u"], stable["pdf"]))
        if probability <= 0.0:
            raise ValueError("Unsupported conditional source density")
        tilt = palm_weight(stable, location)
        widths_cm = np.full(len(stable["s"]), range_mm / (len(stable["s"]) - 1) / 10.0)
        widths_cm[[0, -1]] *= 0.5
        density = (np.sum(stable["intensity"] * stable["source_mark"] * tilt, axis=1) / widths_cm)
        cumulative = cumulative_trapezoid(density, stable["s"] / 10.0, initial=0.0)
        mean = light_moments(distribution, coordinate)[0]
        tail = float(stable["diagnostics"]["tail_mean_source"])
        visible, raw = mean - tail, float(cumulative[-1])
        if visible <= 0.0 or raw <= 0.0:
            raise ValueError("Nonpositive conditional light")
        cumulative *= visible / raw
        return stable["s"], cumulative, mean, tail

    def longitudinal_weights(self, range_mm, coordinate, full_cells, cells):
        """Integrate conditional source mass, removing its amplitude mean once.

        The optical table already contains the conditional source intensity. It therefore needs cell-integration weights
        and inverse E[A], not a second rescaling to an unconditional optical yield. Unweighted source mass is used here
        so QE-dependent source brightness is not normalized away. The fitted amplitude law and all source covariance
        targets stay in emitted-light units.
        """
        position, width, kinetic = cells[:3]
        full_position, full_width, full_kinetic = full_cells[:3]
        grid, density = self.polar.conditional_optical_density(range_mm, coordinate)
        current = np.interp(kinetic, grid, density) * width
        full_current = np.interp(full_kinetic, grid, density) * full_width
        path, cumulative, mean, tail = self.cumulative_light(range_mm, coordinate)
        mass = np.interp(position + 5 * width, path, cumulative, left=0.0, right=cumulative[-1]
                         ) - np.interp(position - 5 * width, path, cumulative, left=0.0, right=cumulative[-1])
        tail_proxy = float(full_current[full_position > range_mm].sum())
        if tail > 0 and tail_proxy <= 0:
            raise ValueError("Missing native tail optical support")
        mass += np.where(position > range_mm, current * tail / max(tail_proxy, 1e-300), 0.0)
        if np.any((current <= 0) & (mass > 1e-12)):
            raise ValueError("Native source outside optical support")
        reference = law(float(range_mm))["diagnostics"]["mean_source"]
        weights = np.divide(mass, current, out=np.zeros_like(current), where=current > 0) * (reference / mean)
        if np.any(~np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Invalid native optical source weights")
        return weights
