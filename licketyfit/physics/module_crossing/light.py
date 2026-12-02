"""Finite-cone charge templates for the WCPMTs and the outer vessel shell."""

import math

import numpy as np

from ...detectors.angular_acceptance import WCTE_ACCEPTANCE
from .geometry import GLASS_CUT, GLASS_OUTER_RADIUS, MOUTH_RADIUS

LOCAL_NODES = np.polynomial.legendre.leggauss(10)
SHELL_NODES = np.polynomial.legendre.leggauss(6)

def cone_fraction(polar_cosine, cone_cosine, disk_cosine):
    """Fraction of the Cherenkov azimuth enclosed by a circular angular aperture."""
    denominator = np.sqrt(np.maximum((1 - polar_cosine**2) * (1 - cone_cosine**2), 0))
    numerator = disk_cosine - cone_cosine * polar_cosine
    ratio = np.divide(numerator, denominator, out=np.where(numerator <= 0, -1.0, 1.0), where=denominator > 1e-14)
    return np.arccos(np.clip(ratio, -1.0, 1.0)) / np.pi

def _light(panels, point, ray, direction, beta, mouths, normals, quadrature, acceptance):
    """Integrate the Frank–Tamm yield times the receiver's cone overlap."""
    nodes, weights = quadrature
    total = np.zeros(len(mouths))
    for left, right, index, relative_yield in panels:
        if beta * index <= 1:
            continue
        half = (right - left) / 2
        distance_along_track = (left + right) / 2 + half * nodes
        source = point + distance_along_track[:, None] * ray
        displacement = mouths[None, :, :] - source[:, None, :]
        distance = np.linalg.norm(displacement, axis=2)
        photon = displacement / np.maximum(distance[..., None], 1e-8)
        disk_cosine = distance / np.hypot(distance, MOUTH_RADIUS)
        cone_cosine = 1 / (beta * index)
        overlap = cone_fraction(np.clip(photon @ direction, -1, 1), cone_cosine, disk_cosine)
        overlap *= distance > 1e-8
        if normals is not None:
            cosine = np.clip(-np.sum(photon * normals, axis=2), 0, 1)
            power = cosine**acceptance.exponent
            overlap *= ((acceptance.low + (acceptance.high - acceptance.low) * power /
                         (power + acceptance.half_power)) / acceptance.normalization)
        total += (weights @ overlap) * (relative_yield * half * (1 - cone_cosine**2))
    return total

def charge_modes(module, point, direction, *, entry, kinetic_energy, mass, light_per_mm, acceptance=WCTE_ACCEPTANCE):
    """Return local WCPMT and outer shell light in the water model's raw PE units."""
    ray, stop = module.crossing(point, direction, entry=entry)
    totals = np.zeros((2, len(module.indices)))
    if stop <= 0 or kinetic_energy <= 0:
        return totals
    beta = math.sqrt(kinetic_energy * (kinetic_energy + 2 * mass)) / (kinetic_energy + mass)
    mouths = module.mouths
    for i, normal in enumerate(module.normals):
        panels = module.pmt_panels(point, ray, stop, normal)
        totals[0, i] = _light(panels, point, ray, direction, beta, mouths[i:i + 1], None, LOCAL_NODES, acceptance)[0]
    totals[1] = _light(
        module.shell_panels(point, ray, stop), point, ray, direction, beta, mouths, module.normals, SHELL_NODES,
        acceptance
    )
    # Convert the PMT glass rim aperture and the broad reflector aperture to the water normalization.
    totals[0] *= light_per_mm / (GLASS_OUTER_RADIUS**2 - GLASS_CUT**2)
    totals[1] *= light_per_mm / MOUTH_RADIUS**2
    return totals
