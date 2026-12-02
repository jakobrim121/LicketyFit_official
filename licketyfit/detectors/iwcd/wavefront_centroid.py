"""Effective direct-light receiver from the refracted entrance pupil."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d

from .native_receiver_derivatives import cap_coefficients
from ...optics.native_spectrum import integration_rule, native_relative_qe

@lru_cache(maxsize=1)
def wavefront_coefficients(data_directory=None):
    data = Path(__file__).resolve().parents[2] / 'data' if data_directory is None else Path(data_directory)
    moments = json.loads((data / 'detectors/iwcd_wavefront_centroid.json').read_text())
    optics = json.loads((data / 'physics/wcsim_water_optics.json').read_text())
    wave, weight = integration_rule(optics, order=12)
    weight = weight * native_relative_qe(wave) / wave**2
    energy = optics['constants']['hc_standard_eV_nm'] / wave
    group = optics['group_velocity_g4_10_7_2']
    speed = np.interp(energy, group['energy_eV'], group['velocity_mm_per_ns'])
    grid = np.asarray(moments['area_x_t'])
    interpolated = interp1d(moments['wavelength_nm'], grid, axis=0, bounds_error=False,
                            fill_value=(grid[0], grid[-1]))(wave)
    interpolated[:, :, 2] *= speed[:, None]
    value = np.einsum('i,ijk->jk', weight, interpolated)
    if np.any(value[:, 0] <= 0.):
        raise ValueError('Direct entrance pupil has no positive support')
    angles = np.deg2rad(moments['angle_deg'])
    centre, optical_length = (value[:, 1:] / value[:, :1]).T.copy()
    # The centroid is written as A times the non-unit transverse normal.
    # At normal incidence that vector vanishes and the finite A limit is
    # obtained from the two nearest nonzero angles.
    centre[1:] /= np.sin(angles[1:])
    centre[0] = np.mean(centre[1:3])
    cosine = np.cos(angles)
    cosine[-1] = 0.
    return PchipInterpolator(cosine[::-1], np.stack((centre, optical_length), axis=1)[::-1], extrapolate=False)

def coefficients(cosine, negative, data_directory=None):
    axial, radial, da, dr = cap_coefficients(cosine, negative)
    old_normal, old_ray = axial - cosine * radial, radial
    old_dnormal, old_dray = da - radial - cosine * dr, dr
    live = cosine > 0.
    c = cosine[live]
    optical = wavefront_coefficients(data_directory)
    transverse, length = optical(c).T
    derivative, dlength = optical.derivative()(c).T
    new_normal = transverse
    new_ray = -c * transverse - length
    new_dnormal = derivative
    new_dray = -transverse - c * derivative - dlength
    # In the immediate grazing transition use the cap convention where the
    # existing forward model tapers primary acceptance through zero.
    width = .04
    t = np.minimum(c / width, 1.)
    blend = t * t * (3. - 2. * t)
    drive = (6. * t * (1. - t)) / width
    normal_step = new_normal - old_normal[live]
    ray_step = new_ray - old_ray[live]
    old_normal[live] += blend * normal_step
    old_ray[live] += blend * ray_step
    old_dnormal[live] = (1. - blend) * old_dnormal[live] + blend * new_dnormal + drive * normal_step
    old_dray[live] = (1. - blend) * old_dray[live] + blend * new_dray + drive * ray_step
    return old_normal, old_ray, old_dnormal, old_dray

def positions(fixed, centers, normals, negative, *, data_directory=None):
    beta, distance, direction = fixed['beta'], fixed['s'], fixed['direction']
    difference = centers - fixed['start']
    parallel = difference @ direction
    transverse = np.linalg.norm(difference - parallel[:, None] * direction, axis=1)
    source_coordinate = np.clip(
        parallel - transverse / np.sqrt(max(beta[0]**2 * 1.344**2 - 1., 1.e-12)), 0., distance[-1]
    )
    for _ in range(4):
        speed = np.interp(source_coordinate, distance, beta)
        source_coordinate = np.clip(
            parallel - transverse / np.sqrt(np.maximum(speed * speed * 1.344**2 - 1., 1.e-12)), 0., distance[-1]
        )
    toward = fixed['start'] + source_coordinate[:, None] * direction - centers
    toward /= np.maximum(np.linalg.norm(toward, axis=1), 1.e-12)[:, None]
    cosine = np.clip(np.sum(toward * normals, axis=1), -1., 1.)
    along_normal, along_ray, _, _ = coefficients(cosine, negative, data_directory)
    positions_mm = np.ascontiguousarray(centers + along_normal[:, None] * normals + along_ray[:, None] * toward)
    positions_mm.flags.writeable = False
    return positions_mm
