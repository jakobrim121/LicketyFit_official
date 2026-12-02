"""IWCD prompt receiver throughput, including a specular reflection in its cone."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d

from ..angular_acceptance import acceptance_grid
from ...optics.native_spectrum import integration_rule, native_relative_qe

@lru_cache(maxsize=1)
def response(data_directory=None):
    data = Path(__file__).resolve().parents[2] / 'data' if data_directory is None else Path(data_directory)
    table = json.loads((data / 'detectors/iwcd_reflector_area.json').read_text())
    water = json.loads((data / 'physics/wcsim_water_optics.json').read_text())
    area = np.asarray(table['projected_area_mm2'], dtype=float)
    wavelengths, weights = integration_rule(water, order=12)
    weighted_qe = weights * native_relative_qe(wavelengths) / wavelengths**2
    interpolated = interp1d(table['wavelength_nm'], area, axis=0, bounds_error=False, fill_value=(area[0], area[-1]))
    averaged = (weighted_qe / weighted_qe.sum()) @ interpolated(wavelengths)
    cosine = np.cos(np.deg2rad(table['angles_deg']))
    curve = PchipInterpolator(cosine[::-1], averaged[::-1] / averaged[0], extrapolate=False)
    coefficient = averaged[0] * weighted_qe.sum() * 1.e6 / 137.035999139 * (4. / 3.) / .73
    return curve, coefficient

def packed_acceptance(acceptance, *, normalization=None, intervals=512, data_directory=None):
    """Return a positive through-glass and reflected aperture with its derivative."""
    curve, coefficient = response(data_directory)
    axial = acceptance_grid(acceptance, intervals)[0][-1]
    if normalization is not None:
        primary_coefficient, refined_scale, spectral_mass = normalization
        axial = coefficient * (1. - 1. / 1.344**2) / (18. * primary_coefficient * refined_scale * spectral_mass)
    cosine = np.linspace(0., 1., intervals + 1)
    value, slope = axial * curve(cosine), axial * curve.derivative()(cosine)
    if value.min() < 0. or not (np.isfinite(value).all() and np.isfinite(slope).all()):
        raise ValueError('Invalid IWCD specular receiver efficiency')
    return np.r_[acceptance.array(), intervals, value, slope]
