"""Static one-bounce transport from blacksheet patches to detector PMTs.

Fine surface integration retains detector openings. Hypothesis-dependent illumination is evaluated only at grouped patch
centres. The static transfer and propagation delays intentionally retain the supplied float32 storage.
"""

from dataclasses import dataclass
import math
import numpy as np
from ...detectors.reflection_surfaces import fine_surface, group_surface

@dataclass(frozen=True)
class ReflectionOptics:
    """Detected-spectrum approximation derived at a 3 m reflected path.

    These values depend on the chosen detector/QE/material configuration. ``reference_bsrff`` is WCSim's blacksheet
    reflectivity scale factor, not a probability. The spectrum coefficient contains the actual wavelength-integrated
    reflectivity and detection response.
    """

    absorption_length_mm: float
    group_index: float
    spectral_coefficient: float
    reference_bsrff: float

@dataclass(frozen=True)
class ReflectionTransfer:
    position_mm: np.ndarray
    outward_normal: np.ndarray
    area_mm2: np.ndarray
    surface_code: np.ndarray
    transfer: np.ndarray
    distance_moment: np.ndarray
    receiver_transfer: np.ndarray
    receiver_delay_ns: np.ndarray
    minimum_delay_ns: np.ndarray
    maximum_delay_ns: np.ndarray
    group_time_per_mm: float
    fine_patch_count: int
    removed_patch_count: int

    def selected(self, receivers, patches=None):
        """Return compact contiguous operators for this event's timed PMTs."""
        transfer = self.receiver_transfer[receivers]
        delay = self.receiver_delay_ns[receivers]
        if patches is not None:
            transfer, delay = transfer[:, patches], delay[:, patches]
        return np.ascontiguousarray(transfer), np.ascontiguousarray(delay)

def build_transfer(
    prism, openings, position, normal, acceptance, optics, *, blacksheet_bsrff, aperture_mm, tangent_bins=2,
    vertical_bins=3, radial_bins=3
):
    """Integrate the fine reflecting surface, then store grouped transport.

    Transfer has shape (surface group, all PMTs); the timed operator stores its transpose. Mean distances are weighted
    by received reflected light. All returned arrays are immutable because every event reuses them.
    """
    fine_x, fine_n, fine_area, fine_code, removed = fine_surface(prism, openings)
    centres, normals, areas, codes, group = group_surface(
        fine_x, fine_n, fine_area, fine_code, tangent_bins, vertical_bins, radial_bins, prism
    )
    p, pn = np.asarray(position, dtype=np.float64), np.asarray(normal, dtype=np.float64)
    count = len(centres)
    transfer = np.zeros((count, len(p)), dtype=np.float64)
    distance_moment = np.zeros_like(transfer)
    spectral = (optics.spectral_coefficient * float(blacksheet_bsrff) / optics.reference_bsrff)
    aperture = float(aperture_mm)
    pmt_area = math.pi * aperture * aperture

    # Sum each fine patch in its original order. Grouping only compresses the incident source grid, not the receiving
    # geometry or PMT openings.
    reflecting_patches = len(fine_x) if spectral != 0.0 else 0
    for lower in range(0, reflecting_patches, 128):
        upper = min(lower + 128, len(fine_x))
        xyz, outward, patch_area = (fine_x[lower:upper], fine_n[lower:upper], fine_area[lower:upper])
        displacement = p[None, :, :] - xyz[:, None, :]
        distance = np.linalg.norm(displacement, axis=2)
        direction = displacement / np.maximum(distance[:, :, None], 1e-30)
        outgoing_cosine = np.einsum("fmi,fi->fm", direction, -outward)
        facing = -np.einsum("fmi,mi->fm", direction, pn)
        visible = (outgoing_cosine > 0.0) & (facing > 0.0)
        lambert = np.maximum(outgoing_cosine, 0.0) / math.pi
        solid_angle = (2.0 * math.pi * (1.0 - distance / np.sqrt(distance * distance + aperture * aperture)))
        cosine = np.clip(np.asarray(facing, dtype=np.float64), 0.0, 1.0)
        power = cosine**acceptance.exponent
        angular_response = (
            acceptance.low + (acceptance.high - acceptance.low) * (power / (power + acceptance.half_power))
        ) / acceptance.normalization
        probability = (
            lambert * (solid_angle / pmt_area) * angular_response * spectral *
            np.exp(-distance / optics.absorption_length_mm)
        )
        probability[~visible] = 0.0
        for local, index in enumerate(range(lower, upper)):
            g = group[index]
            weighted = patch_area[local] * probability[local]
            transfer[g] += weighted
            distance_moment[g] += weighted * distance[local]
    transfer /= areas[:, None]
    distance_moment /= areas[:, None]
    mean_distance = np.divide(distance_moment, transfer, out=np.zeros_like(distance_moment), where=transfer > 0.0)
    minimum, maximum = np.zeros(count), np.zeros(count)
    for patch in range(count):
        values = mean_distance[patch, transfer[patch] > 0.0]
        if values.size:
            minimum[patch], maximum[patch] = float(np.min(values)), float(np.max(values))
    time_per_mm = optics.group_index / 299.792458
    arrays = [np.ascontiguousarray(a) for a in (centres, normals, areas, codes)]
    arrays += [
        np.ascontiguousarray(a.astype(np.float32)) for a in (
            transfer, distance_moment, transfer.T, time_per_mm * mean_distance.T, time_per_mm * minimum,
            time_per_mm * maximum
        )
    ]
    for array in arrays:
        array.flags.writeable = False
    return ReflectionTransfer(*arrays, time_per_mm, len(fine_x), removed)
