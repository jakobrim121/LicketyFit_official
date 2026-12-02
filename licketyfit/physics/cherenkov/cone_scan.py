"""Locate one straight-track Cherenkov source for each photomultiplier.

The viewing angle increases along a straight track while the Cherenkov angle decreases as the muon slows. Their
difference is therefore monotone. Binary search finds its crossing; interpolation between the bracketing points avoids
steps in the seed likelihood. The final material-consistent Newton correction is separate in ``cone_roots.py``.
"""

from collections import OrderedDict
import math
import numpy as np
from numba import njit
from ...numerics.interpolation import interpolate_scalar
from .cone_roots import refine_cone_roots
from ..energy_loss.energy_fluctuations import energy_profile

@njit(cache=True)
def interpolate_angles(energy, energy_grid, angle_grid):
    """Retain the tabulated-angle interpolation used by the supplied scan."""
    result = np.empty(len(energy), dtype=np.float64)
    for i, value in enumerate(energy):
        if value <= energy_grid[0]:
            result[i] = angle_grid[0]
        elif value >= energy_grid[-1]:
            result[i] = angle_grid[-1]
        else:
            upper = np.searchsorted(energy_grid, value)
            lower = upper - 1
            fraction = (value - energy_grid[lower]) / (energy_grid[upper] - energy_grid[lower])
            result[i] = angle_grid[lower] + fraction * (angle_grid[upper] - angle_grid[lower])
    return result

@njit(cache=True)
def collapse_cones(
    receivers, start, direction, distance_grid, angle_grid, cotangent_grid, first_source, soft_width, mass, phase_index,
    range_grid, energy_grid, initial_range, coordinate_scale
):
    """Return relative light weight, source distance in mm and energy in MeV.

    A missing crossing uses the nearer endpoint and the retained one-sided Gaussian angular tail. Finite-photocathode
    endpoint overlap is applied later by the direct-light calculation, not by this cone search.
    """
    count = len(receivers)
    weights = np.zeros(count, dtype=np.float64)
    distances = np.full(count, first_source, dtype=np.float64)
    energies = np.empty(count, dtype=np.float64)
    last = len(distance_grid) - 1
    for i in range(count):
        dx = receivers[i, 0] - start[0]
        dy = receivers[i, 1] - start[1]
        dz = receivers[i, 2] - start[2]
        squared_distance = dx * dx + dy * dy + dz * dz
        parallel = dx * direction[0] + dy * direction[1] + dz * direction[2]
        perpendicular_squared = squared_distance - parallel * parallel
        if perpendicular_squared < 0.0:
            perpendicular_squared = 0.0
        perpendicular = np.sqrt(perpendicular_squared)
        first_error = (np.arctan2(perpendicular, parallel - distance_grid[0]) - angle_grid[0])
        last_error = (np.arctan2(perpendicular, parallel - distance_grid[last]) - angle_grid[last])
        crossing = last >= 1 and first_error < 0.0 and last_error >= 0.0

        if crossing:
            lower, upper = 0, last
            while upper - lower > 1:
                middle = (lower + upper) // 2
                residual = (parallel - distance_grid[middle]) - perpendicular * cotangent_grid[middle]
                if residual <= 0.0:
                    upper = middle
                else:
                    lower = middle
            left = (parallel - distance_grid[lower]) - perpendicular * cotangent_grid[lower]
            right = (parallel - distance_grid[upper]) - perpendicular * cotangent_grid[upper]
            denominator = left - right
            if denominator > 0.0:
                fraction = left / denominator
                fraction = min(max(fraction, 0.0), 1.0)
                source = distance_grid[lower] + fraction * (distance_grid[upper] - distance_grid[lower])
            else:
                source = distance_grid[lower]
        else:
            if abs(first_error) <= abs(last_error):
                error, endpoint = abs(first_error), 0
            else:
                error, endpoint = abs(last_error), last
            source = distance_grid[endpoint]

        remaining = initial_range - coordinate_scale * (source - first_source)
        if remaining < 0.0:
            remaining = 0.0
        energy = interpolate_scalar(remaining, range_grid, energy_grid)
        distances[i], energies[i] = source, energy
        gamma = 1.0 + energy / mass
        beta_squared = 1.0 - 1.0 / (gamma * gamma)
        if beta_squared < 0.0:
            beta_squared = 0.0
        weight = 0.0
        if beta_squared * phase_index * phase_index > 1.0:
            yield_value = 1.0 - 1.0 / (beta_squared * phase_index * phase_index)
            saturated = 1.0 - 1.0 / (phase_index * phase_index)
            weight = min(max(yield_value / saturated, 0.0), 1.0)
        if not crossing:
            weight = (
                weight * math.exp(-0.5 * (error / soft_width) * (error / soft_width)) if soft_width > 0.0 else 0.0
            )
        weights[i] = weight
    return weights, distances, energies

class ConeScan:
    """Cache only exact scalar-dependent grids, never rounded fit parameters.

    Each instance owns one material/angle table pair. Changing a track vertex or direction reuses the grid; changing its
    range or visible length builds a new one. The bounded cache cannot mix detector events or material laws.
    """
    def __init__(self, material, angle_material=None, *, phase_index=1.344):
        self.material = material
        self.angle_material = angle_material
        self.phase_index = float(phase_index)
        self.grids = OrderedDict()

    def locate(
        self, receivers, start, direction, length_mm, initial_range_mm, *, first_source_mm=0.001, soft_width=0.009,
        coordinate_scale=1.0, loss_coordinate=None
    ):
        """Preserve the scan's normalization and interpolation order."""
        direction = np.asarray(direction, dtype=np.float64)
        direction = direction / np.linalg.norm(direction)
        bound = float(initial_range_mm)
        if self.angle_material is not None:
            bound /= coordinate_scale
        end = max(min(float(length_mm), bound), first_source_mm)
        key = (first_source_mm, end, float(initial_range_mm), float(coordinate_scale), loss_coordinate)
        range_grid, energy_grid = (self.material.visible_range_mm, self.material.kinetic_energy_mev)
        if loss_coordinate is not None:
            distance_grid, kinetic, _, _, _ = energy_profile(float(initial_range_mm), float(loss_coordinate))
            range_grid, energy_grid = ((distance_grid[-1] - distance_grid)[::-1], kinetic[::-1])
        cached = self.grids.pop(key, None)
        if cached is None:
            step = min(2.0, max(0.5, end / 150))
            count = int(np.floor((end - first_source_mm) / step)) + 1
            distance = first_source_mm + step * np.arange(count, dtype=np.float64)
            if distance[-1] < end - 1e-9:
                distance = np.append(distance, end)
            if self.angle_material is None:
                # The final fit uses the physical material curve directly. Keep its separate beta expression and
                # coordinate origin: these were part of the accepted material-consistency change.
                remaining = np.maximum(initial_range_mm - coordinate_scale * distance, 0.0)
                energy = np.interp(remaining, range_grid, energy_grid)
                mass = self.material.mass_mev
                beta = np.sqrt(energy * (energy + 2 * mass)) / (energy + mass)
                cosine = np.minimum(1.0, 1.0 / (self.phase_index * beta))
                angle = np.arccos(cosine)
                cotangent = cosine / np.maximum(np.sqrt(1 - cosine * cosine), 1e-30)
            else:
                remaining = np.maximum(initial_range_mm - coordinate_scale * (distance - first_source_mm), 0.0)
                energy = np.interp(remaining, self.material.visible_range_mm, self.material.kinetic_energy_mev)
                energy = np.maximum(energy, self.material.threshold_mev)
                angle = interpolate_angles(
                    energy, self.angle_material.angle_energy_mev, self.angle_material.cone_angle_rad
                )
                sine, cosine = np.sin(angle), np.cos(angle)
                cotangent = np.where(sine > 1e-12, cosine / np.where(sine > 1e-12, sine, 1.0), 1e30)
            cached = distance, angle, cotangent
            while len(self.grids) >= 256:
                self.grids.popitem(last=False)
        self.grids[key] = cached
        result = collapse_cones(
            np.asarray(receivers, dtype=np.float64), np.asarray(start, dtype=np.float64), direction, *cached,
            float(first_source_mm), float(soft_width), self.material.mass_mev, self.phase_index, range_grid,
            energy_grid, float(initial_range_mm), float(coordinate_scale)
        )
        if self.angle_material is None and loss_coordinate is None:
            result = refine_cone_roots(
                np.asarray(receivers, dtype=np.float64), np.asarray(start, dtype=np.float64), direction, *result,
                float(initial_range_mm), end, float(first_source_mm), self.material.mass_mev, self.phase_index,
                self.material.visible_range_mm, self.material.kinetic_energy_mev, self.material.stopping_mev_per_mm,
                float(coordinate_scale)
            )
        return result
