"""Native conditional electron light, with coherent QE filtering and units.

The source loads scalar/family moments, builds a positive angular measure, then filters the same measure by QE. A
positive tilt preserves its first four physical angular moments. Every step uses collision physics alone.
"""

from functools import lru_cache
import numpy as np
from .interpolation import interpolate, weighted_spectrum
from .quadrature import positive_closure
from .angular_bins import bin_basis
from .positive_rotation import multipliers
from ..energy_loss.energy_fluctuations import (law, collisions, conditional_view, palm_weight, constants)
from .electron_absorption import ElectronAbsorption

class NativeSource:
    def __init__(self, data, *, degree=1024, angular_bins=480, collision_moments):
        self.collision_moments = collision_moments
        self.joint_moments = None
        self._joint_optical_depth = 0
        self._joint_qe_cache = None
        self.joint_source_counters = dict(
            optical_requests=0, joint_calls=0, single_source_calls=0, QE_cache_hits=0, QE_fallbacks=0
        )
        self._load_units(data)
        self._build_angular_table(data, degree, angular_bins)
        self._load_qe_table(data)

    def _load_units(self, data):
        """Retain the declared conversion from spectral yield to track length."""
        self.marks = dict(np.load(data / "electron_source_moments.npz"))
        original = dict(np.load(data / "electron_conditional_angular.npz"))
        self.threshold = float(constants()[0][0])
        self.energy = np.unique(np.r_[original["K_grid"], self.threshold])
        self.cosine = original["u_grid"]
        self.table = np.array([np.interp(self.energy, original["K_grid"], column) for column in original["table"].T]).T
        # The inherited angular rows use equivalent saturated-track cm; scalar/family marks use spectral cm eV. Preserve
        # that declared conversion while replacing the cascade at every physical transfer. No reconstructed residual,
        # energy scale or fitted factor enters.
        if "source_raw_moments" in self.marks:
            old_marks = dict(np.load(data / "electron_source_reference_moments.npz"))
            emitting_rows = (self.energy > 0) & (self.table.sum(1) > 0)
            rate, _, _, transfer = collisions(self.energy[emitting_rows])
            before = np.sum(
                rate * np.interp(transfer, old_marks["kinetic_energy_mev"], old_marks["moments"][:, 0]), axis=1
            )
            after = np.sum(rate * self.electron_moments(transfer)[:, :, 0], axis=1)
            if np.any(before <= 0):
                raise ValueError("Unmatched cascade/angular source support")
            self.cascade_yield_ratio = np.ones_like(self.energy)
            self.cascade_yield_ratio[emitting_rows] = after / before
            self.table *= self.cascade_yield_ratio[:, None]
        else:
            self.cascade_yield_ratio = np.ones_like(self.energy)

    def _build_angular_table(self, data, degree, angular_bins):
        with np.load(data / "native_scalar_coefficients.npz") as asset:
            self.native_energy = np.ascontiguousarray(asset["kinetic_energy_mev"])
            scalar = np.array(asset["moments"], copy=True)
        if not np.array_equal(self.native_energy, self.marks["kinetic_energy_mev"]
                              ) or not np.allclose(scalar[:, 0], self.marks["moments"][:, 0], rtol=1e-10, atol=1e-14):
            raise ValueError("Native angular and fluctuation source assets disagree")
        if degree % 2 or not 4 <= degree < scalar.shape[1] or angular_bins < 240:
            raise ValueError("Unsupported native angular resolution")
        # The angular lattice is an independently checked numerical representation, not bit-identical to the direct
        # native low moments. Restore the latter through a positive tilt, preserving the exact fluctuation targets
        # rather than substituting lattice approximations.
        self.lattice_low_moment_error = float(
            np.max(abs(scalar[:, :5] - self.marks["moments"]) / self.marks["moments"][:, :1])
        )
        if self.lattice_low_moment_error > 1e-5:
            raise ValueError("Angular lattice exceeds its low-moment representation tolerance")
        self.native_low_moments = np.ascontiguousarray(self.marks["moments"].T)
        self.degree = int(degree)
        self.angular_bins = int(angular_bins)
        self.native_scalar = np.ascontiguousarray(scalar[:, :degree + 1].T)
        self.rotation = multipliers(degree)
        self.bin_projection = bin_basis(angular_bins, degree)
        # Keep the inherited, explicitly declared equivalent-track conversion. Native/old source-yield ratios were
        # applied by the parent constructor.
        yield_per_cm = self.table.sum(1) * (self.cosine[1] - self.cosine[0])
        self.cosine = -1 + (np.arange(angular_bins) + 0.5) * 2 / angular_bins
        self.features = np.polynomial.legendre.legvander(self.cosine, 4)[:, 1:]
        self.table = np.zeros((len(self.energy), angular_bins))
        emitting = (yield_per_cm > 0) & (self.energy > 0)
        rate, _, _, T = collisions(self.energy[emitting])
        density, _ = self.native_density(self.energy[emitting], T, rate)
        self.table[emitting] = (density * (yield_per_cm[emitting] / (2 / angular_bins))[:, None])
        self.spectral = self.table.copy()

    def _load_qe_table(self, data):
        with np.load(data / "native_qe_coefficients.npz") as a:
            self.qe_data = {k: np.array(a[k], copy=True) for k in a.files}
        if not np.array_equal(self.qe_data["kinetic_energy_mev"], self.native_energy):
            raise ValueError("Inconsistent native QE source energy grid")
        self.qe_coefficients = np.ascontiguousarray(self.qe_data["coefficients"][:self.degree + 1])
        self.qe_normalization = float(self.qe_data["normalization"])
        self.optical_table = np.zeros_like(self.table)
        self.unweighted_rate = np.zeros(len(self.energy))
        emitting = (self.table.sum(1) > 0) & (self.energy > 0)
        K = self.energy[emitting]
        rate, _, _, T = collisions(K)
        density, mass, tilt = self.native_density(K, T, rate, return_projection=True)
        self.optical_table[emitting] = self.qe_density(K, T, rate, tilt)
        self.unweighted_rate[emitting] = mass
        with np.load(data / "electron_tail_marks.npz") as a:
            self.tail_spectrum = self.source_spectrum(a["transfer"], a["intensity"]).sum(0)

    def _single_density(self, kinetic, transfer, rate, *, return_projection=False):
        moments = self.collision_moments(
            np.ascontiguousarray(kinetic), np.ascontiguousarray(transfer), np.ascontiguousarray(rate),
            self.native_energy, self.native_scalar
        )
        if np.any(moments[:, 0] <= 0) or not np.isfinite(moments).all():
            raise ValueError("Invalid native angular source mass")
        raw = (moments * self.rotation) @ self.bin_projection
        if np.any(raw < 0) or not np.isfinite(raw).all():
            raise ValueError("Native positive angular representation failed")
        physical = self.collision_moments(
            np.ascontiguousarray(kinetic), np.ascontiguousarray(transfer), np.ascontiguousarray(rate),
            self.native_energy, self.native_low_moments
        )
        density, _, _, _ = positive_closure(raw, self.features, physical[:, 1:5] / physical[:, :1])
        if return_projection:
            tilt = np.divide(density * raw.sum(1)[:, None], raw, out=np.zeros_like(raw), where=raw > 0)
            return density, physical[:, 0], tilt
        return density, physical[:, 0]

    def electron_moments(self, transfer):
        if transfer.max() > self.marks["kinetic_energy_mev"][-1]:
            raise ValueError("Electron moment table does not cover the transfer")
        return interpolate(transfer, self.marks["kinetic_energy_mev"], self.marks["moments"][:, :5])

    def native_density(self, kinetic, transfer, rate, *, return_projection=False):
        """Compute QE moments together only when an optical bundle needs them."""
        counters = self.joint_source_counters
        if self.joint_moments is None or not self._joint_optical_depth:
            counters["single_source_calls"] += 1
            return self._single_density(kinetic, transfer, rate, return_projection=return_projection)
        moments, qmoments, physical = self.joint_moments(
            kinetic, transfer, rate, self.native_energy, self.native_scalar, self.qe_coefficients,
            self.native_low_moments
        )
        counters["joint_calls"] += 1
        if np.any(moments[:, 0] <= 0) or not np.isfinite(moments).all():
            raise ValueError("Invalid native angular source mass")
        raw = (moments * self.rotation) @ self.bin_projection
        if np.any(raw < 0) or not np.isfinite(raw).all():
            raise ValueError("Native positive angular representation failed")
        density, _, _, _ = positive_closure(raw, self.features, physical[:, 1:5] / physical[:, :1])
        # Own the keys: a caller may mutate its input arrays after this call.
        keys = tuple(np.array(a, copy=True) for a in (kinetic, transfer, rate))
        self._joint_qe_cache = (keys, qmoments)
        if return_projection:
            tilt = np.divide(density * raw.sum(1)[:, None], raw, out=np.zeros_like(raw), where=raw > 0)
            return density, physical[:, 0], tilt
        return density, physical[:, 0]

    def qe_density(self, kinetic, transfer, rate, tilt):
        cached = self._joint_qe_cache
        if self.joint_moments is not None:
            if cached is not None and all(np.array_equal(a, b) for a, b in zip(cached[0], (kinetic, transfer, rate))):
                self.joint_source_counters["QE_cache_hits"] += 1
                raw = (cached[1] * self.rotation) @ self.bin_projection
                if np.any(raw < 0) or not np.isfinite(raw).all():
                    raise ValueError("Invalid filtered native source")
                return raw * tilt / self.qe_normalization
            self.joint_source_counters["QE_fallbacks"] += 1
        m = self.collision_moments(
            np.ascontiguousarray(kinetic), np.ascontiguousarray(transfer), np.ascontiguousarray(rate),
            self.native_energy, self.qe_coefficients
        )
        raw = (m * self.rotation) @ self.bin_projection
        if np.any(raw < 0) or not np.isfinite(raw).all():
            raise ValueError("Invalid filtered native source")
        return raw * tilt / self.qe_normalization

    def source_spectrum(self, transfer, rate):
        return weighted_spectrum(transfer, rate, self.native_energy, self.qe_data["spectral_mass"])

    def unconditional_optical_table(self):
        return self.energy, self.cosine, self.optical_table

    @lru_cache(maxsize=64)
    def source_bundle(self, range_mm, coordinate):
        distribution = law(float(range_mm))
        kinetic = distribution["k"] + coordinate * distribution["phi"]
        if np.any(np.diff(kinetic) >= 0):
            raise ValueError("Nonmonotone native conditional energy profile")
        stable, location = conditional_view(distribution, coordinate)
        transfer = collisions(stable["k"])[3]
        rate = stable["intensity"] * palm_weight(stable, location)
        density, mass, tilt = self.native_density(stable["k"], transfer, rate, return_projection=True)
        return (distribution, kinetic, stable, location, transfer, rate, density, mass, tilt)

    def covariance_fields(self, range_mm, coordinate):
        distribution, kinetic, stable, location, transfer, rate, density, mass, tilt = (
            self.source_bundle(float(range_mm), float(coordinate))
        )
        return distribution["s"] / distribution["R"], mass, density

    def bundle(self, range_mm, coordinate):
        self.joint_source_counters["optical_requests"] += 1
        self._joint_optical_depth += 1
        try:
            return self._bundle(range_mm, coordinate)
        finally:
            self._joint_optical_depth -= 1

    @lru_cache(maxsize=32)
    def _bundle(self, range_mm, coordinate):
        distribution, kinetic, stable, location, transfer, rate, density, mass, tilt = (
            self.source_bundle(float(range_mm), float(coordinate))
        )
        widths = np.full(len(mass), distribution["R"] / (len(mass) - 1) / 10.0)
        widths[[0, -1]] *= 0.5
        filtered = self.qe_density(stable["k"], transfer, rate, tilt) / widths[:, None]
        grid = np.unique(np.r_[self.energy, kinetic])
        values = interpolate(grid, self.energy, self.optical_table)
        unweighted = np.interp(grid, self.energy, self.unweighted_rate)
        visible = (grid >= kinetic[-1]) & (grid <= kinetic[0])
        values[visible] = interpolate(grid[visible], kinetic[::-1], filtered[::-1])
        unweighted[visible] = np.interp(grid[visible], kinetic[::-1], (mass / widths)[::-1])
        mean = mass @ density
        mean /= mean.sum()
        spectrum = self.source_spectrum(transfer, rate).sum(0) + self.tail_spectrum
        q = spectrum * self.qe_data["qe_average"]
        total = q.sum()
        if total <= 0:
            raise ValueError("No QE-filtered native source")
        survival = self.qe_data["band_transmission"] @ spectrum / total
        survival[0] = 1.0  # Exact normalization of the same positive measure.
        wave_weight = (spectrum[self.qe_data["spectral_band"]] * self.qe_data["spectral_quadrature"] / total)
        absorption = ElectronAbsorption(
            np.ascontiguousarray(np.c_[self.qe_data["absorption_distance_mm"], survival]),
            np.ascontiguousarray(np.c_[wave_weight, self.qe_data["inverse_absorption_mm"]])
        )
        return ((grid, self.cosine, values), mean, (distribution["s"] / distribution["R"], mass, density), unweighted,
                absorption)

    @lru_cache(maxsize=32)
    def fields(self, range_mm, coordinate):
        return self.bundle(float(range_mm), float(coordinate))[:3]

    def conditional_optical_density(self, range_mm, coordinate):
        bundle = self.bundle(float(range_mm), float(coordinate))
        return bundle[0][0], bundle[3]

    def conditional_absorption(self, range_mm, coordinate):
        return self.bundle(float(range_mm), float(coordinate))[4]
