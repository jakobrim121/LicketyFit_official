"""Assemble selected-PMT molecular light and the unobserved-PMT atlas total.

Selected PMTs receive an explicit source sum. The remaining atlas total is spread uniformly over unselected PMTs, as in
the supplied fitter. Refinement integrates that total across atlas cells and deposits timing continuously; the initial
straight seed retains its cheaper node-total and hard-bin rules.
"""

from dataclasses import dataclass
import math
import numpy as np
from .molecular_spectrum import legendre_rule
from ...optics.receiver_moments import point_node_total
from ...optics.cell_backend import CellIntegral
from ...optics.receiver_support import fill_inactive

@dataclass(frozen=True)
class MolecularPrediction:
    charge: np.ndarray
    rayleigh_charge: np.ndarray
    raman_charge: np.ndarray
    timing_node_charge: np.ndarray | None
    timing_node_time_ns: np.ndarray | None
    timing_active_indices: np.ndarray | None
    timing_bin_edges_ns: np.ndarray | None

def timing_interval(position, nodes):
    """Bound arrivals using the furthest corner of the PMT bounding box."""
    lower, upper = np.min(position, axis=0), np.max(position, axis=0)
    corners = np.asarray([[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1])
                          for z in (lower[2], upper[2])])
    distance = max(float(np.max(np.linalg.norm(nodes.position_mm - corner[None, :], axis=1))) for corner in corners)
    first = float(np.min(nodes.base_time_ns))
    last = float(np.max(nodes.base_time_ns + nodes.outgoing_group_index * distance / 299.792458))
    return first, max(last, first + 1.0)

class MolecularTransport:
    """Detector receiver state shared by every event and track hypothesis."""
    def __init__(
        self, position, normal, receiver, atlas, *, timing_bins=256, seed_timing_bins=16, water_order=4, compiler=None
    ):
        self.position = np.ascontiguousarray(position, dtype=np.float64)
        self.normal = np.ascontiguousarray(normal, dtype=np.float64)
        self.receiver, self.atlas = receiver, atlas
        self.timing_bins = int(timing_bins)
        self.two_node_timing = False
        self.seed_timing_bins = int(seed_timing_bins)
        self.water_rule = tuple(np.ascontiguousarray(a) for a in legendre_rule(water_order))
        self.sparse_fallbacks = 0
        self.integral = CellIntegral(compiler)

    def predict(self, emission, selected, *, timing=True, refined=True):
        nodes = emission.nodes
        count = len(self.position)
        if len(nodes.position_mm) == 0:
            zero = np.zeros(count)
            return MolecularPrediction(zero, zero.copy(), zero.copy(), None, None, None, None)
        selected = np.ascontiguousarray(selected, dtype=np.int32)
        bins = ((self.timing_bins if refined else self.seed_timing_bins) if timing and len(selected) else 0)
        first, last = timing_interval(self.position, nodes) if bins else (0.0, 0.0)
        depolarization = np.asarray(nodes.depolarization_ratio, dtype=np.float64)
        isotropic = 3.0 * depolarization / (2.0 + depolarization)
        weights = np.asarray(nodes.charge_weight, dtype=np.float64)
        polarized_weight = np.ascontiguousarray(weights * (1.0 - isotropic) * (3.0 / (8.0 * math.pi)))
        isotropic_weight = np.ascontiguousarray(weights * isotropic * (1.0 / (4.0 * math.pi)))

        def receive(indices, time_bins):
            return self.receiver.evaluate(
                self.position, self.normal, indices, nodes, polarized_weight, isotropic_weight, bins=time_bins,
                first_time=first, last_time=last, continuous=refined, two_nodes=self.two_node_timing and refined
            )

        filled = None
        sparse = self.atlas is not None and 0 < len(selected) < count
        if sparse:
            atlas = self.atlas.kernel_arguments()
            if refined:
                total = self.integral(emission.continuous_rays(), *atlas, *self.water_rule)
                if total[3] > 1e-12:
                    raise FloatingPointError("Molecular incident survival integral is inconsistent")
            else:
                total = point_node_total(
                    nodes.position_mm, nodes.polarization, polarized_weight, isotropic_weight,
                    nodes.outgoing_scattering_coefficient_mm_inv, nodes.channel, *atlas
                )
            _, rayleigh, raman, mass, moment = receive(selected, bins)
            filled = fill_inactive(count, selected, rayleigh, raman, total[1], total[2])
            if filled is None and refined:
                # Preserve the supplied fallback if the corrected total cannot contain the explicitly computed selected
                # charge.
                self.sparse_fallbacks += 1
                total = point_node_total(
                    nodes.position_mm, nodes.polarization, polarized_weight, isotropic_weight,
                    nodes.outgoing_scattering_coefficient_mm_inv, nodes.channel, *atlas
                )
                filled = fill_inactive(count, selected, rayleigh, raman, total[1], total[2])
        if filled is None:
            all_indices = np.arange(count, dtype=np.int32)
            charge, rayleigh, raman, mass, moment = receive(all_indices, bins)
            if bins:
                mass, moment = mass[:, selected], moment[:, selected]
        else:
            charge, rayleigh, raman = filled
        if not bins:
            return MolecularPrediction(charge, rayleigh, raman, None, None, None, None)
        times = np.divide(moment, mass, out=np.full_like(moment, np.inf), where=mass > 0.0)
        precision = np.float64 if refined else np.float32
        return MolecularPrediction(
            charge, rayleigh, raman, np.ascontiguousarray(mass, dtype=precision),
            np.ascontiguousarray(times, dtype=precision), selected, np.linspace(first, last, bins + 1)
        )
