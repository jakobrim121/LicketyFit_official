"""Positive grouped transport for successive reflections inside the IWCD tank."""

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .module_return import IWCDModuleReturn

class MultipleReturns(IWCDModuleReturn):
    """Keep the fine first bounce, and integrate later encounters over the tank."""
    def __init__(self, optics, **options):
        super().__init__(optics, include_dielectric=True, azimuths=3, **options)
        self.multiple_fine = {}
        self.coarse_returns = None

    def _group(self):
        xyz, inward, area = self.module_geometry
        module_count = len(xyz) // self.module_panels
        size = (module_count, self.module_panels)
        parts = area.reshape(size)
        weights = parts / parts.sum(1)[:, None]
        centre = np.einsum('mp,mpd->md', weights, xyz.reshape(*size, 3))
        axes = -inward[::self.module_panels]
        wall = self.grouped
        points = np.concatenate((wall.position_mm, centre))
        normals = np.concatenate((-wall.outward_normal, axes))
        first = np.concatenate(
            (wall.transfer, np.einsum('nmp,mp->mn', self.photon_transfer.reshape(-1, *size), weights))
        )
        first_moment = np.concatenate((
            wall.transfer * wall.receiver_delay_ns.T,
            np.einsum('nmp,mp->mn', (self.photon_transfer * self.photon_delay).reshape(-1, *size), weights)
        ))
        return points, normals, len(wall.area_mm2), first, first_moment

    def _transition(self, xyz, inward, boundary, group_xyz, group_inward, walls, *, source_slot):
        world = self.optics.profile.reflection_optics
        reflectance = world.spectral_coefficient * self.optics.profile.blacksheet_bsrff / world.reference_bsrff
        group_wall, group_module = group_inward[:walls], group_inward[walls:]
        loss = 1. / world.absorption_length_mm
        slow = self.grouped.group_time_per_mm
        table = self.module_polar
        intercepted = self.module_intercepted
        returned = self.module_projected
        transfer = np.empty((len(xyz), len(group_xyz)))
        delay = np.empty_like(transfer)
        for lo in range(0, len(xyz), 32):
            hi = min(lo + 32, len(xyz))
            rows = slice(lo, hi)
            rays = group_xyz[None] - xyz[rows, None]
            length = np.linalg.norm(rays, axis=2)
            rays /= np.maximum(length, 1.e-9)[..., None]
            leaves = np.einsum('abi,ai->ab', rays, inward[rows])
            out = np.maximum(leaves, 0.) / np.pi
            first_module = np.flatnonzero(np.arange(lo, hi) >= boundary)
            polar = np.zeros_like(leaves)
            if first_module.size:
                axes = self.module_axis[source_slot[rows][first_module]]
                polar[first_module] = np.einsum('abi,ai->ab', rays[first_module], axes)
                out[first_module] = np.interp(polar[first_module], table[0], table[1],
                                              left=0.) * (leaves[first_module] > 0.)
            mu_wall = np.maximum(-np.einsum('abi,bi->ab', rays[:, :walls], group_wall), 0.)
            mu_module = -np.einsum('abi,bi->ab', rays[:, walls:], group_module)
            geometric = out / (length**2 + 60.**2)
            geometric[length < 1.e-7] = 0.
            if first_module.size:
                geometric[first_module, walls + source_slot[rows][first_module]] = 0.
            geometric[:, :walls] *= mu_wall * self.grouped.area_mm2
            module_intercepts = np.interp(mu_module, intercepted[0], intercepted[1], left=0.)
            interception = geometric[:, :walls].sum(1) + np.sum(geometric[:, walls:] * module_intercepts, axis=1)
            geometric /= np.maximum(interception[:, None], 1.)
            geometric *= np.exp(-loss * length)
            geometric[:, walls:] *= np.interp(mu_module, returned[0], returned[1], left=0.)
            wall_src = np.arange(lo, hi) < boundary
            geometric[wall_src] *= reflectance
            delay[rows] = length * slow
            delay[lo + first_module] += self.module_internal_delay
            transfer[rows] = geometric
        return transfer, delay

    def coarse_geometry(self):
        if self.coarse_returns is not None:
            return self.coarse_returns
        points, inward, walls, one, time = self._group()
        module_count = len(points) - walls
        coarse_slots = np.r_[np.full(walls, -1), np.arange(module_count)]
        transition, delay = self._transition(points, inward, walls, points, inward, walls, source_slot=coarse_slots)
        if (transition < 0.).any() or np.max(transition.sum(1)) >= 1.:
            raise ValueError('Non-contractive IWCD successive reflection operator')
        solve = lu_factor(np.eye(len(points)) - transition, check_finite=False)
        collected = lu_solve(solve, one, check_finite=False)
        clock = lu_solve(solve, time + (transition * delay) @ collected, check_finite=False)
        self.coarse_returns = points, inward, walls, collected, clock
        return self.coarse_returns

    def fine_geometry(self, factor):
        if factor in self.multiple_fine:
            return self.multiple_fine[factor]
        base = super().fine_geometry(factor)
        points, inward, walls, collected, clock = self.coarse_geometry()
        module_count = len(points) - walls
        boundary = base['albedo_start']
        fine_slots = np.r_[np.full(boundary, -1), np.repeat(np.arange(module_count), self.module_panels)]
        first_step, first_clock = self._transition(
            base['position'], -base['normal'], boundary, points, inward, walls, source_slot=fine_slots
        )
        returned = first_step @ collected
        return_time = first_step @ clock + (first_step * first_clock) @ collected
        rate = base['source_major'] + returned
        weighted_clock = base['source_major'] * base['delay'].T + return_time
        mean = np.divide(weighted_clock, rate, out=np.zeros_like(rate), where=rate > 0.)
        result = dict(
            base, transfer=np.ascontiguousarray(rate.T), delay=np.ascontiguousarray(mean.T),
            source_major=np.ascontiguousarray(rate)
        )
        late_delay = np.divide(return_time, returned, out=np.zeros_like(return_time), where=returned > 0.)
        result["separate_timing"] = (
            np.ascontiguousarray(np.column_stack((base["transfer"], returned.T))),
            np.ascontiguousarray(np.column_stack((base["delay"], late_delay.T))),
        )
        self.multiple_fine[factor] = result
        return result
