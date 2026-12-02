"""Build only the primary optics needed by a rate-response derivative.

Electron light remains in the scored posterior. It is excluded from this primary-only omitted-scattering response, so
these probes need not rebuild its transport or timing.
"""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from licketyfit.physics.cherenkov.seed_primary import prepare_paths
from licketyfit.correlated.operators.selected_correlated_posterior import SharedRatePosterior

def straight_primary(reference, track):
    """The primary portion of ReferenceLightModel.predict, in its original order."""
    receivers, material = reference.receivers, track.material
    position, normal = receivers.position, receivers.normal
    direction = np.asarray(track.direction, dtype=np.float64).copy()
    direction /= np.linalg.norm(direction)
    raw_roots = track.raw_cone_roots(position)
    weights, roots, energy = (np.zeros(len(position)) for _ in range(3))
    selected = np.flatnonzero(raw_roots > -200.0)
    if selected.size:
        weights[selected], roots[selected], energy[selected] = (
            reference.cone_scan.locate(
                position[selected], track.start_mm, direction, track.visible_length_mm, track.energy_range_mm,
                coordinate_scale=track.range_coordinate_scale, loss_coordinate=track.loss_coordinate
            )
        )
    primary, _ = reference.primary(
        position, normal, raw_roots, weights, roots, energy, np.ascontiguousarray(track.start_mm,
                                                                                  dtype=np.float64), direction,
        receivers.module_type, receivers.relative_efficiency, *track.stopping_table, reference.primary_normalization,
        60.0, 0, reference.endpoint_aperture_mm, track.visible_length_mm, track.phase_index, material.mass_mev,
        track.intensity, track.start_time_ns, track.velocity_mm_ns, 299.792458, False, 0.02, True
    )
    beta, distance, _ = prepare_paths(
        position, track.start_mm, direction, raw_roots, weights, roots, energy, track.visible_length_mm,
        material.mass_mev, track.initial_beta
    )
    survival, _ = reference.survival(beta, distance)
    return primary * survival

def primary_model(evaluator, state):
    optics = evaluator.optics
    resolved = evaluator.resolve(state[:7])
    if resolved is None:
        raise ValueError("Invalid primary rate-response hypothesis.")
    track = replace(optics.track(resolved, refined=True), loss_coordinate=float(state[31]))
    fixed = evaluator.paths.fixed_state(track)
    primary = optics.primary(fixed)
    reference_charge = straight_primary(optics.reference[True], track)
    zero = evaluator.paths.path(fixed, np.zeros(2 * evaluator.paths.modes), optics.boundary)
    support = (evaluator.event.charge > 0.0) | (reference_charge > 0.0)
    unknown = ~support
    if np.any(unknown):
        field = primary.selected(unknown).evaluate(fixed, zero, support_only=True)
        support[unknown] = field.charge > 0.0
    indices = optics.neighbors.expand(support)
    return SimpleNamespace(
        track=track, fixed=fixed, paths=evaluator.paths, boundary=optics.boundary, event=evaluator.event,
        primary_indices=indices, primary=primary.selected(indices)
    )

@contextmanager
def installed():
    """Change only derivative-probe construction; scored models stay complete."""
    original = SharedRatePosterior.rate_factors

    def rate_factors(self, state, model=None):
        supported = (self.fitter.profile.name == "WCTE" and type(self.factor_paths).__name__ != "CoupledPaths")
        if model is None and supported:
            model = primary_model(self.base.evaluator, state)
        return original(self, state, model)

    with patch.object(SharedRatePosterior, "rate_factors", rate_factors):
        yield
