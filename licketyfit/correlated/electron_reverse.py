"""Exact electron source pullback without a receiver-by-track tensor."""

import numpy as np
from licketyfit.physics.secondary_electrons.electron_kernel import make_electron_kernel
from licketyfit.detectors.angular_acceptance import IWCD_ACCEPTANCE
from licketyfit.physics.cherenkov.source_normalization import normalize_sources
from licketyfit.inference.bending_derivatives import angular_derivatives
from licketyfit.inference.ray_derivatives import log_jacobian

def electron_score(light, path, gradient, optical):
    model = light.model
    e = model.electrons
    if not light.fields.statistics.fast_iwcd:
        raise ValueError("Weighted source reverse is currently qualified only for IWCD")
    s, d = e.source_geometry(model.track, light.cells, path, derivatives=True)
    r, t, c, a = e.receivers, e.table, e.settings, e.absorption
    args = (
        r.position, r.normal, s.position, s.tangent, s.lower, s.upper, s.time_ns, d.position, d.tangent, d.lower,
        d.upper, s.width_cm, s.energy_mev, t.energy_mev, t.cosine, t.yield_density, c.finite_disk, *c.scalars(),
        c.segment_gate, r.module_type, r.relative_efficiency, c.apply_relative_efficiency, a.table, a.wavelengths
    )
    raw, arrival = e.backend.source_kernels["sources"](*args)
    charge = model.electron_prediction(light.bends, light.path)[0]
    nodes = normalize_sources(raw, charge)
    active = model.active
    start, stop = light.start, light.direct_stop
    if np.max(abs(nodes - light.direct_nodes)) > 1e-8 * max(1.0, float(nodes.max())):
        raise ValueError("Weighted electron derivative center mismatch")
    # Reverse normalize_sources, including the authoritative aggregate's derivative: the reference sums raw source
    # derivatives for IWCD.
    final_score = np.broadcast_to(gradient["raw_charge"] + gradient["delta"], nodes.shape).copy()
    final_score[:, active] += optical["mu"][start:stop] + gradient["totals"][1][None, :]
    node_score = final_score * light.direct_weight
    total = raw.sum(0)
    scale = np.divide(charge, total, out=np.zeros_like(total), where=total > 0.0)
    average = np.divide((node_score * raw).sum(0), total, out=np.zeros_like(total), where=total > 0.0)
    mass_score = scale[None, :] * node_score + (1.0 - scale)[None, :] * average[None, :]
    time_score = np.zeros_like(raw)
    time_score[:, active] = optical["times"][start:stop]
    invalid = (raw <= 0.0) | ~np.isfinite(arrival)
    mass_score[raw <= 0.0] = 0.0
    time_score[invalid] = 0.0
    kernel = make_electron_kernel(IWCD_ACCEPTANCE, "reverse", e.backend.native_sources)
    _, _, local = kernel(*args, mass_score, time_score)
    result = sum(
        np.einsum("si,sik->k", local[:, i], dv) for i, dv in enumerate((d.position, d.tangent, d.lower, d.upper))
    )
    # Source-shape factors depend on local ray angles; reverse six source coordinates first, then the retained path/pose
    # coordinates.
    n = len(s.position)
    identity = np.broadcast_to(np.eye(3), (n, 3, 3))
    zero = np.zeros_like(identity)
    local_geometry = (
        s.position, s.tangent, np.concatenate((identity, zero), axis=2), np.concatenate((zero, identity), axis=2)
    )
    cosine, x, y = light.direct_geometry
    slopes = angular_derivatives(light, light.cells.centre_mm, cosine, x, y)
    angle = log_jacobian(local_geometry, r.position, light.anchor, light.direct_geometry, slopes)
    angle_score = np.einsum("spk,sp->sk", angle, final_score * light.direct_light)
    result += np.einsum("si,sik->k", angle_score[:, :3],
                        d.position) + np.einsum("si,sik->k", angle_score[:, 3:], d.tangent)
    return result, (s.position, s.tangent, d.position, d.tangent)
