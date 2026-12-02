"""A small primary-light operator for photons returned by IWCD reflectors."""

import json

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import lsq_linear

from ...physics.reflections.curved_reflection import CurvedReflection
from ...optics.native_spectrum import integration_rule, native_relative_qe
from ...physics.reflections.wall_illumination import geometry

RADIUS = 342.
CUT_COSINE = np.sqrt(RADIUS**2 - 254.**2) / RADIUS
F_REF = 1. - 1. / 1.344**2

def module_positions(layout, azimuths):
    membership = np.asarray(layout.module_slot)
    normal = layout.inward_normal[layout.geometry_id % 100 == 0]
    center = (layout.position_mm - 274. * layout.inward_normal).reshape(-1, 19, 3).mean(axis=1)
    slots = np.unique(membership)
    if len(normal) != len(center) or not np.array_equal(membership.reshape(-1, 19)[:, 0], slots):
        raise ValueError('IWCD reflector geometry is not in module order')
    # Two-point Gauss–Radau in the spherical-cap cosine and a uniform azimuth.
    azimuth = 2. * np.pi * (np.arange(azimuths) + .5) / azimuths
    second = (1. + 2. * CUT_COSINE) / 3.
    first_axis = np.cross(np.eye(3)[np.argmin(abs(normal), axis=1)], normal)
    first_axis /= np.linalg.norm(first_axis, axis=1, keepdims=True)
    second_axis = np.cross(normal, first_axis)
    ring = second * normal[:, None, :] + np.sqrt(1. - second**2) * (
        np.cos(azimuth)[None, :, None] * first_axis[:, None, :] +
        np.sin(azimuth)[None, :, None] * second_axis[:, None, :]
    )
    unit = np.concatenate((normal[:, None, :], ring), axis=1).reshape(-1, 3)
    panels = azimuths + 1
    position = np.repeat(center, panels, axis=0) + RADIUS * unit
    area = np.tile([.25] + [.75 / azimuths] * azimuths, len(center)) * (2. * np.pi * RADIUS**2 * (1. - CUT_COSINE))
    return position, unit, area, np.repeat(normal, panels, axis=0), np.repeat(slots, panels)

def interpolation(raw, values, wavelengths):
    return interp1d(raw, values, axis=0, bounds_error=False, fill_value=(values[0], values[-1]))(wavelengths)

def projected_albedo(degrees, expected_area):
    """Project a positive local optical albedo across the measured cap."""
    cos_edge = np.linspace(0., 1., 11)
    z, weight = np.polynomial.legendre.leggauss(32)
    normal_z = CUT_COSINE + (1. - CUT_COSINE) * .5 * (1. + z)
    phi = 2. * np.pi * (np.arange(84) + .5) / 84.
    normal_x = np.sqrt(1. - normal_z**2)[:, None] * np.cos(phi)[None]
    area = RADIUS**2 * np.pi * (1. - CUT_COSINE) * weight[:, None] / len(phi)
    angle = np.deg2rad(degrees)
    incidence = np.maximum(
        np.cos(angle)[:, None, None] * normal_z[None, :, None] + np.sin(angle)[:, None, None] * normal_x[None], 0.
    )
    interpolation = np.maximum(1. - abs(incidence[..., None] - cos_edge) * 10., 0.)
    integrated = np.sum(interpolation * incidence[..., None] * area[None, :, :, None], axis=(1, 2))
    scale = max(expected_area.max(), 1.)
    # A small second-difference term resolves the non-identifiable high-order
    # oscillations introduced by the projection through a curved cap.
    smooth = np.diff(np.eye(len(cos_edge)), n=2, axis=0)
    model = lsq_linear(
        np.vstack((integrated / scale, .35 * smooth)), np.r_[expected_area / scale,
                                                             np.zeros(len(smooth))], bounds=(0., 1.)
    )
    if not model.success:
        raise ValueError('Weakly constrained optical aperture model failed to converge')
    return np.ascontiguousarray(np.vstack((cos_edge, model.x)))

class IWCDModuleReturn(CurvedReflection):
    """Append one physics-derived reflected primary component to the wall path."""
    def __init__(self, optics, *, include_dielectric=False, azimuths=6, material_asset="iwcd_module_reflection.json"):
        super().__init__(optics)
        data = optics.data_directory
        ray = json.loads((data / 'detectors' / material_asset).read_text())
        local = json.loads((data / 'detectors/iwcd_reflector_area.json').read_text())
        water = json.loads((data / 'physics/wcsim_water_optics.json').read_text())
        wavelength, quadrature = integration_rule(water, order=10)
        q = quadrature * native_relative_qe(wavelength) / wavelength**2
        weight = q / q.sum()
        path_area = np.asarray(ray['area_by_outgoing_polar_bin_mm2'], dtype=float)
        outgoing_area = path_area.sum(2) if include_dielectric else path_area[:, :, 0]
        per_angle = np.einsum('w,wia->ia', weight, interpolation(ray['wavelength_nm'], outgoing_area, wavelength))
        incident = np.array(ray['incident_angle_deg'])
        self.module_albedo = projected_albedo(incident, per_angle.sum(1))
        # Use the azimuth-averaged specular exit distribution. This retains
        # its polar dependence and finite component delay.
        cos_in = np.cos(np.deg2rad(incident))[::-1]
        density = np.trapz(per_angle[::-1], cos_in, axis=0)
        edge = np.array(ray['exit_cosine_edges'])
        centers = .5 * (edge[:-1] + edge[1:])
        per_sr = density / (2. * np.pi * np.diff(edge) * density.sum())
        cone_delay = np.asarray(ray['cone_internal_mean_delay_ns'])
        if include_dielectric:
            delay_grid = np.stack((cone_delay, np.zeros_like(cone_delay), ray['dielectric_internal_mean_delay_ns']),
                                  axis=2)
            internal_delay = np.average(delay_grid, weights=path_area.sum(axis=3))
        else:
            internal_delay = np.average(cone_delay, weights=path_area[:, :, 0].sum(axis=2))
        self.module_polar = np.stack((centers, per_sr))
        self.module_projected = np.stack((cos_in, per_angle.sum(1)[::-1]))
        intercepted = interpolation(ray['wavelength_nm'], np.array(ray['module_intercepted_area_mm2']), wavelength)
        self.module_intercepted = np.stack((cos_in, (weight @ intercepted)[::-1]))
        self.module_internal_delay = internal_delay
        qe_rate = q.sum() * 1.e6 * (4. / 3.) / (137.035999139 * .73)
        c = qe_rate * F_REF / (18. * optics.seed_material.primary_normalization * optics.profile.refined_light_scale)
        accept = np.einsum(
            'w,wi->i', weight, interpolation(local['wavelength_nm'], np.array(local['projected_area_mm2']), wavelength)
        )
        angles = np.cos(np.deg2rad(local['angles_deg']))[::-1]
        layout = optics.layout
        pos, normal, area, axis, slot = module_positions(layout, azimuths)
        self.module_geometry = pos, -normal, area
        self.module_panels = azimuths + 1
        self.module_axis = axis[::self.module_panels]
        total = len(layout.position_mm)
        transfer, delay = np.empty((len(pos), total)), np.empty((len(pos), total))
        loss = optics.profile.reflection_optics.absorption_length_mm
        for first in range(0, len(pos), 32):
            span = slice(first, first + 32)
            delta = layout.position_mm[None] - pos[span, None]
            length = np.linalg.norm(delta, axis=2)
            direct = delta / np.maximum(length, 1.e-9)[..., None]
            outward = np.einsum('ijk,ik->ij', direct, axis[span])
            facing = -np.einsum('ijk,jk->ij', direct, layout.inward_normal)
            leaves = np.einsum('ijk,ik->ij', direct, normal[span]) > 0.
            ray_weight = c * np.interp(outward, centers, per_sr,
                                       left=0.) * np.interp(facing, angles, accept[::-1], left=0.)
            ray_weight *= np.exp(-length / loss) / (length**2 + 60.**2)
            ray_weight *= leaves & (facing > 0.) & (slot[span, None] != layout.module_slot[None])
            transfer[span] = ray_weight
            delay[span] = length * self.grouped.group_time_per_mm + internal_delay
        self.photon_transfer, self.photon_delay = np.ascontiguousarray(transfer.T), np.ascontiguousarray(delay.T)
        self.module_fine = {}

    def fine_geometry(self, factor):
        if factor in self.module_fine:
            return self.module_fine[factor]
        base = super().fine_geometry(factor)
        spatial = {
            key: np.ascontiguousarray(np.concatenate((base[key], part)))
            for key, part in zip(('position', 'normal', 'area'), self.module_geometry, strict=True)
        }
        transfer = np.ascontiguousarray(np.concatenate((base['transfer'], self.photon_transfer), axis=1))
        delay = np.ascontiguousarray(np.concatenate((base['delay'], self.photon_delay), axis=1))
        result = dict(
            base, **spatial, transfer=transfer, delay=delay, source_major=np.ascontiguousarray(transfer.T),
            tree=geometry(spatial['position']), albedo_start=len(base['area']), albedo_table=self.module_albedo
        )
        self.module_fine[factor] = result
        return result
