"""Load one explicitly selected detector receiver atlas.

Atlas totals are independent of PMT order, but not of PMT geometry, aperture or angular response. Missing runtime PMTs
are subtracted once at setup. No directory search or environment setting can silently select another detector.

Build receiver moments or subtract known masked PMTs at initialization.

The zeroth, first and second path-length moments expand outgoing attenuation around the atlas reference. The seven
angular entries are the scalar term and the six independent components of the photon-direction tensor.
"""

from dataclasses import dataclass
import hashlib
import numpy as np
from ..detectors.receiver_geometry import match_receivers
from functools import lru_cache
import math
from numba import njit, prange
from ..detectors.angular_acceptance import compiled_acceptance

@njit(cache=True)
def facing_visibility(cosine, width):
    if width <= 0.0:
        return 1.0 if cosine > 0.0 else 0.0
    if cosine <= -width:
        return 0.0
    if cosine >= width:
        return 1.0
    fraction = (cosine + width) / (2.0 * width)
    return 3.0 * fraction * fraction - 2.0 * fraction * fraction * fraction

@lru_cache(maxsize=8)
def make_moment_builder(acceptance):
    response, _, _ = compiled_acceptance(acceptance)

    @njit(cache=True, parallel=True, fastmath=True)
    def build_moments(
        xs, ys, zs, pmt_positions, pmt_normals, aperture_radius_mm, facing_soft_width, reference_attenuation
    ):
        """Build all-PMT receiver moments on a Cartesian grid.

        This is the same analytic finite-aperture/legacy-angular receiver used by the exact molecular-scattering kernel.
        The three moment planes are the zeroth, first and second path-length coefficients of the attenuation expansion
        around ``b_ref``.  It is used both to generate geometry tables and to subtract run-masked PMTs from a stored
        superset table exactly.
        """
        nx = xs.size
        ny = ys.size
        nz = zs.size
        ngrid = nx * ny * nz
        moments = np.zeros((ngrid, 3, 7), dtype=np.float32)
        a2 = aperture_radius_mm * aperture_radius_mm
        yz = ny * nz
        for flat in prange(ngrid):
            ix = flat // yz
            rem = flat - ix * yz
            iy = rem // nz
            iz = rem - iy * nz
            sx = xs[ix]
            sy = ys[iy]
            sz = zs[iz]
            receiver_sum = np.zeros((3, 7), dtype=np.float64)
            for i in range(pmt_positions.shape[0]):
                dx = pmt_positions[i, 0] - sx
                dy = pmt_positions[i, 1] - sy
                dz = pmt_positions[i, 2] - sz
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= 1e-12:
                    continue
                r = math.sqrt(r2)
                invr = 1.0 / r
                kx = dx * invr
                ky = dy * invr
                kz = dz * invr
                facing = -(pmt_normals[i, 0] * kx + pmt_normals[i, 1] * ky + pmt_normals[i, 2] * kz)
                vis = facing_visibility(facing, facing_soft_width)
                if vis <= 0.0:
                    continue
                omega = 2.0 * (1.0 - r / math.sqrt(r2 + a2)) / a2
                base = (omega * response(facing) * vis * math.exp(-reference_attenuation * r))
                if base <= 0.0 or not math.isfinite(base):
                    continue
                q0 = 1.0
                q1 = kx * kx
                q2 = ky * ky
                q3 = kz * kz
                q4 = kx * ky
                q5 = kx * kz
                q6 = ky * kz
                for order in range(3):
                    weight = base
                    if order == 1:
                        weight *= r
                    elif order == 2:
                        weight *= r2
                    receiver_sum[order, 0] += weight * q0
                    receiver_sum[order, 1] += weight * q1
                    receiver_sum[order, 2] += weight * q2
                    receiver_sum[order, 3] += weight * q3
                    receiver_sum[order, 4] += weight * q4
                    receiver_sum[order, 5] += weight * q5
                    receiver_sum[order, 6] += weight * q6
            for order in range(3):
                for component in range(7):
                    moments[flat, order, component] = receiver_sum[order, component]
        return moments.reshape((nx, ny, nz, 3, 7))

    return build_moments

@dataclass(frozen=True)
class ReceiverAtlas:
    x_mm: np.ndarray
    y_mm: np.ndarray
    z_mm: np.ndarray
    moments: np.ndarray
    reference_attenuation_per_mm: float

    def kernel_arguments(self):
        return (self.x_mm, self.y_mm, self.z_mm, self.moments, self.reference_attenuation_per_mm)

    @classmethod
    def load(cls, path, position, normal, *, aperture_mm, facing_width, acceptance):
        """Validate the supplied table before using its charge approximation."""
        def digest(array):
            return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()

        with np.load(path, allow_pickle=False) as data:
            def scalar(name, default=None):
                return data[name].item() if name in data.files else default
            if (
                scalar("table_kind") != "licketyfit_photon_scatter_receiver_moments"
                or scalar("schema_version") not in (1, 2) or scalar("n_pmts") < len(position)
                or not np.isclose(scalar("pmt_aperture_radius_mm"), aperture_mm, rtol=0.0, atol=1e-12)
                or not np.isclose(scalar("pmt_facing_soft_width"), facing_width, rtol=0.0, atol=1e-12)
            ):
                raise ValueError("Receiver atlas detector metadata mismatch")
            # Historical tables use the common three-inch acceptance curve. New geometries may supply a different curve
            # only with a new table.
            from ..detectors.angular_acceptance import IWCD_ACCEPTANCE

            if acceptance != IWCD_ACCEPTANCE:
                raise ValueError("Receiver atlas requires its original angular acceptance")
            exact = (
                scalar("pmt_positions_sha256") == digest(position)
                and scalar("pmt_normals_sha256") == digest(normal)
            )
            missing = np.empty(0, dtype=np.int64)
            if not exact:
                if not {"pmt_positions_mm", "pmt_normals"} <= set(data.files):
                    raise ValueError("This atlas needs explicit stored PMT geometry to verify compatibility")
                stored_position, stored_normal = (data["pmt_positions_mm"], data["pmt_normals"])
                missing = match_receivers(
                    position, normal, stored_position, stored_normal,
                    position_tolerance_mm=float(scalar("geometry_position_atol_mm", 0.1)),
                    normal_tolerance=float(scalar("geometry_normal_atol", 1e-5))
                )
            grids = [np.ascontiguousarray(data[name], dtype=np.float64) for name in ("xs", "ys", "zs")]
            if any(g.ndim != 1 or len(g) < 2 or not np.all(np.diff(g) > 0.0) for g in grids):
                raise ValueError("Receiver atlas grids must increase strictly")
            moments = np.ascontiguousarray(data["moments"], dtype=np.float32)
            if moments.shape != tuple(len(g) for g in grids) + (3, 7):
                raise ValueError("Receiver atlas moment shape mismatch")
            reference = float(scalar("bref"))
            if missing.size:
                builder = make_moment_builder(acceptance)
                subtraction = builder(
                    *grids, np.ascontiguousarray(stored_position[missing]),
                    np.ascontiguousarray(stored_normal[missing]), float(aperture_mm), float(facing_width), reference
                )
                adjusted = np.asarray(moments, dtype=np.float64) - np.asarray(subtraction, dtype=np.float64)
                # Scalar moments are nonnegative; tensor cross terms may have either sign. Preserve the reference's
                # float32 table rounding.
                adjusted[..., :, 0] = np.maximum(adjusted[..., :, 0], 0.0)
                moments = np.ascontiguousarray(adjusted, dtype=np.float32)
        for array in (*grids, moments):
            array.flags.writeable = False
        return cls(*grids, moments, reference)
