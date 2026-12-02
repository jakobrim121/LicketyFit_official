"""Azimuth panels at exact sphere tangencies and spherical-cap rim crossings.

A cone ray is k(phi)=c*d+s*(e1*cos(phi)+e2*sin(phi)). For a cap with centre C, axis a, radius r and cut h, sphere
tangencies satisfy (q.k)^2=|q|^2-r^2. At the rim, ray distance is H/(a.k), H=h-q.a; the sphere equation becomes
C0*(a.k)^2+2H*(q.k)*(a.k)+H^2=0. The tan(phi/2) substitution gives a quartic; all real roots are retained. Extraneous
backwards roots only add harmless panels. No albedo or yield fit.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

TAU = 2 * np.pi

def _trig_roots(offset, cosine, sine, target):
    radius = np.hypot(cosine, sine)
    good = (radius > 1e-15) & (abs(target - offset) <= radius)
    angle = np.arctan2(sine[good], cosine[good])
    delta = np.arccos(np.clip((target[good] - offset[good]) / radius[good], -1, 1))
    return np.r_[(angle + delta) % TAU, (angle - delta) % TAU]

def _quartic_real_roots(coeff):
    scale = np.max(abs(coeff), axis=1)
    valid = scale > 0
    coeff = coeff[valid] / scale[valid, None]
    roots = []
    regular = abs(coeff[:, 4]) > 1e-12
    if np.any(regular):
        c = coeff[regular]
        companion = np.zeros((len(c), 4, 4))
        companion[:, 0, :] = -c[:, 3::-1] / c[:, 4, None]
        companion[:, 1:, :-1] = np.eye(3)
        z = np.linalg.eigvals(companion).reshape(-1)
        real = abs(z.imag) < 1e-8 * (1 + abs(z.real))
        roots.extend(z.real[real].tolist())
    for c in coeff[~regular]:
        z = np.roots(np.trim_zeros(c, "b")[::-1])
        real = abs(z.imag) < 1e-8 * (1 + abs(z.real))
        roots.extend(z.real[real].tolist())
    return np.array(roots)

def boundaries(source, d, e1, e2, c, centres, axes, radius, cut, regular_panels=12):
    st = np.sqrt(max(0.0, 1 - c * c))
    q = source - centres
    C0 = np.einsum("ij,ij->i", q, q) - radius**2
    Q0 = c * (q @ d)
    Qc = st * (q @ e1)
    Qs = st * (q @ e2)
    minimum = Q0 - np.hypot(Qc, Qs)
    # Every forward sphere intersection is contained in this conservative set.
    active = (C0 <= 0) | (minimum <= -np.sqrt(np.maximum(C0, 0)))
    q = q[active]
    C0 = C0[active]
    Q0 = Q0[active]
    Qc = Qc[active]
    Qs = Qs[active]
    axes = axes[active]
    roots = [np.linspace(0, TAU, int(regular_panels) + 1), np.array([np.pi])]
    outside = C0 > 0
    if np.any(outside):
        roots.append(_trig_roots(Q0[outside], Qc[outside], Qs[outside], -np.sqrt(C0[outside])))
    if len(q):
        D0 = c * (axes @ d)
        Dc = st * (axes @ e1)
        Ds = st * (axes @ e2)
        H = cut - np.einsum("ij,ij->i", q, axes)
        U = np.stack([Q0 + Qc, 2 * Qs, Q0 - Qc], 1)
        V = np.stack([D0 + Dc, 2 * Ds, D0 - Dc], 1)
        coeff = np.zeros((len(q), 5))
        for j in range(3):
            for k in range(3):
                coeff[:, j + k] += C0 * V[:, j] * V[:, k] + 2 * H * U[:, j] * V[:, k]
        coeff[:, 0] += H * H
        coeff[:, 2] += 2 * H * H
        coeff[:, 4] += H * H
        roots.append((2 * np.arctan(_quartic_real_roots(coeff))) % TAU)
        if np.any(abs(H) < 1e-8):
            v = abs(H) < 1e-8
            roots.append(_trig_roots(D0[v], Dc[v], Ds[v], np.zeros(sum(v))))
    cuts = np.unique(np.concatenate(roots))
    cuts = cuts[(cuts >= 0) & (cuts <= TAU)]
    cuts = np.r_[cuts[0], cuts[1:][np.diff(cuts) > 1e-12]]
    original_panels = len(cuts) - 1
    # Between this complete set of roots, each near/far cap intersection is either valid everywhere or nowhere. Discard
    # only roots that do not change either intersection's validity; always retain the regular smooth panels.
    if len(q) and len(cuts) > 2:
        mid = 0.5 * (cuts[:-1] + cuts[1:])
        directions = c * d + st * (np.cos(mid)[:, None] * e1 + np.sin(mid)[:, None] * e2)
        B = directions @ q.T
        discriminant = B * B - C0
        root = np.sqrt(np.maximum(discriminant, 0.0))
        qa = np.einsum("ij,ij->i", q, axes)
        ka = directions @ axes.T
        signature = np.zeros(B.shape, dtype=np.uint8)
        for bit, distance in [(1, -B - root), (2, -B + root)]:
            valid = ((discriminant >= 0.0) & (distance > 1e-7) & (qa + distance * ka >= cut - 1e-6))
            signature += np.uint8(bit) * valid
        keep = np.r_[True, np.any(signature[1:] != signature[:-1], axis=1), True]
        cuts = np.unique(np.r_[cuts[keep], np.linspace(0, TAU, int(regular_panels) + 1), np.pi])
    return cuts, dict(candidate_caps=int(sum(active)), panels=len(cuts) - 1, untrimmed_panels=original_panels)

def rule(cuts, order):
    x, w = leggauss(int(order))
    half = 0.5 * np.diff(cuts)
    mid = 0.5 * (cuts[1:] + cuts[:-1])
    return (mid[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()

def angular_arrays(a, order=2, regular_panels=12):
    d = a["direction"]
    e1 = a["e1"]
    e2 = a["e2"]
    rows = []
    counts = []
    details = []
    for it, s in enumerate(a["sn"]):
        source = a["start"] + s * d
        for ch in range(2):
            beta = a["betas"][it]
            c = 1 / (beta * a["n_phase"][it, ch])
            if not a["valid_channel"][it, ch] or c >= 1:
                rows.append((np.zeros(0), np.zeros(0)))
                counts.append(0)
                continue
            cuts, detail = boundaries(
                source, d, e1, e2, c, a["dome_centres"], a["dome_axes"], float(a["dome_radius_mm"]),
                float(a["dome_cap_cut_mm"]), regular_panels
            )
            phis, weights = rule(cuts, order)
            assert abs(weights.sum() - TAU) < 1e-12
            rows.append((phis, weights))
            counts.append(len(phis))
            details.append(dict(track_node=it, channel=ch, **detail))
    width = max(counts)
    phis = np.zeros((len(a["sn"]), 2, width))
    weights = np.zeros_like(phis)
    for j, (p, w) in enumerate(rows):
        phis[j // 2, j % 2, :len(p)] = p
        weights[j // 2, j % 2, :len(w)] = w
    return np.ascontiguousarray(phis), np.ascontiguousarray(weights), details
