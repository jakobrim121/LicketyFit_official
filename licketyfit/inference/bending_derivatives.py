"""Interior coherent-path derivatives of direct and reflected light.

A water-boundary crossing can change source support. Such a state uses full feasible differences instead of these
interior derivatives.
"""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from scipy.special import i0e, i1e
from ..numerics.bessel import ratio as bessel_ratio
from ..physics.cherenkov.source_normalization import normalize_sources
from ..physics.reflections.wall_illumination import refine_path
from ..physics.reflections.wall_illumination_derivative import illuminate_tree_derivative
from .optical_adjoint import direct_rows, contract, feature_jacobian
from ..readout.arrival_moments import mean_derivative

def rays(position, tangent, dposition, dtangent, receivers, anchor):
    ray = receivers[None, :, :] - position[:, None, :]
    distance = np.linalg.norm(ray, axis=2)
    direction = ray / distance[:, :, None]
    dr = -np.einsum("spi,sik->spk", direction, dposition)
    ex = np.cross(tangent, anchor)
    norm = np.linalg.norm(ex, axis=1)
    ex /= norm[:, None]
    dex = np.cross(dtangent.transpose(0, 2, 1), anchor).transpose(0, 2, 1)
    dex = (dex - ex[:, :, None] * np.einsum("si,sik->sk", ex, dex)[:, None, :]) / norm[:, None, None]
    ey = np.cross(tangent, ex)
    dey = (
        np.cross(dtangent.transpose(0, 2, 1), ex[:, None, :]) + np.cross(tangent[:, None, :], dex.transpose(0, 2, 1))
    ).transpose(0, 2, 1)

    def project(frame, dframe):
        value = np.einsum("spi,si->sp", direction, frame)
        shift = np.einsum("sik,si->sk", dposition, frame)
        derivative = (-shift[:, None, :] - value[:, :, None] * dr) / distance[:, :, None]
        derivative += np.einsum("spi,sik->spk", direction, dframe)
        return value, derivative

    cosine, dcos = project(tangent, dtangent)
    dx, ddx = project(ex, dex)
    dy, ddy = project(ey, dey)
    return distance, direction, dr, None, np.clip(cosine, -1, 1), dcos, dx, ddx, dy, ddy

def angular_derivatives(light, distance, cosine, x, y):
    range_mm = light.model.track.energy_range_mm
    coefficients = light.fields.statistics.azimuth_coefficients(range_mm, light.loss)
    polynomial_coefficients = np.polynomial.legendre.legder(np.r_[0.0, coefficients])
    polynomial = np.polynomial.legendre.legval(cosine, polynomial_coefficients)
    slope = np.polynomial.legendre.legval(cosine, np.polynomial.legendre.legder(polynomial_coefficients))
    transverse = np.sqrt(np.maximum(1.0 - cosine * cosine, 1e-30))
    radius = np.linalg.norm(light.azimuth)
    argument = radius * transverse * polynomial
    argument_derivative = radius * (transverse * slope - cosine / transverse * polynomial)
    ratio = (bessel_ratio(argument) if light.fields.statistics.fast_iwcd else i1e(argument) / i0e(argument))
    angle = (light.azimuth[0] * x + light.azimuth[1] * y) * slope - ratio * argument_derivative
    fields = np.asarray(light.fields.statistics.parameters(range_mm, light.loss)["field_coefficients"])
    for k, coordinate in enumerate(light.source_coordinates):
        value = (np.polynomial.legendre.legval(cosine, fields[k, 0]) + distance[:, None] / range_mm * fields[k, 1, 0])
        derivative = np.polynomial.legendre.legval(cosine, np.polynomial.legendre.legder(fields[k, 0]))
        angle += np.where(distance[:, None] <= range_mm, (coordinate - value) * derivative, 0.0)
    return angle, light.azimuth[0] * polynomial, light.azimuth[1] * polynomial

def direct_tangents(light, pose=None):
    """Differentiate direct primary and electron light on the shared path.

    A tangent here means a first-order change, not the track's unit direction. Columns correspond to bend coefficients
    and any requested pose variables. The same source geometry is reused for intensity and arrival-time changes.
    """
    model = light.model
    path = model.path(light.bends, derivatives=True)
    if not NATIVE_INITIALIZER:
        if path.get("clipped", False) or path["s"][-1] < model.fixed["s"][-1] - 1e-7:
            raise ValueError("Boundary-clipped bending derivative")
    if ((path.get("clipped", False) or path["s"][-1] < model.fixed["s"][-1] - 1e-7) if NATIVE_INITIALIZER else
        (getattr(light, "boundary_optical_probes", False))):
        if NATIVE_INITIALIZER:
            raise ValueError("Boundary-clipped bending derivative")
        else:
            from ..physics.secondary_electrons.electron_cells import requires_boundary_difference

            if requires_boundary_difference(path, model.cells, light.cells):
                raise ValueError("Moving electron-cell boundary derivative")
    receiver_derivative = None
    if pose is not None:
        from .pose_derivatives import extend

        path, receiver_derivative = extend(light, *pose, path)
    primary, _, primary_jacobian, _ = model.direct(path)
    spectral = path["primary_spectrum"]
    if receiver_derivative is not None:
        from .pose_derivatives import moving_receivers

        moving_receivers(primary_jacobian, receiver_derivative)
        for key in ("mu_jacobian", "time_jacobian"):
            moving_receivers(spectral[key], receiver_derivative[model.primary_indices])
    lookup = np.full(len(primary), -1, int)
    lookup[model.primary_indices] = np.arange(len(model.primary_indices))
    columns = lookup[model.active]
    missing = columns < 0
    columns = np.maximum(columns, 0)
    # Selected WCTE empty channels may have no primary support. Their primary atoms and derivatives are zero; electrons
    # and reflections still matter.
    spectral_mu = spectral["mu"][:, columns].copy()
    spectral_jacobian = spectral["mu_jacobian"][:, columns].copy()
    spectral_mu[:, missing] = 0.0
    spectral_jacobian[:, missing] = 0.0
    primary_nodes, primary_node_jacobian = normalize_sources(
        spectral_mu, primary[model.active], source_derivative=spectral_jacobian,
        total_derivative=primary_jacobian[model.active]
    )
    primary_time_jacobian = spectral["time_jacobian"][:, columns].copy()
    primary_time_jacobian[primary_nodes <= 0.0] = 0.0
    electrons = model.electrons
    source, geometry_derivative = electrons.source_geometry(model.track, light.cells, path, derivatives=True)
    if not light.fields.statistics.fast_iwcd:
        charge, charge_jacobian = electrons.backend.gradient(
            electrons.receivers, source, geometry_derivative, electrons.table, electrons.settings, electrons.absorption
        )
    raw, raw_times, raw_jacobian, time_jacobian = electrons.backend.gradient(
        electrons.receivers, source, geometry_derivative, electrons.table, electrons.settings, electrons.absorption,
        resolved=True
    )
    if light.fields.statistics.fast_iwcd:
        charge_jacobian = raw_jacobian.sum(0)
    # Use the authoritative aggregate from the value kernel, as in the score.
    charge = model.electron_prediction(light.bends, light.path)[0]
    nodes, node_jacobian = normalize_sources(
        raw, charge, source_derivative=raw_jacobian, total_derivative=charge_jacobian
    )
    current, current_jacobian = normalize_sources(
        raw[:, model.active], charge[model.active], source_derivative=raw_jacobian[:, model.active],
        total_derivative=charge_jacobian[model.active]
    )
    nodes[:, model.active] = current
    node_jacobian[:, model.active] = current_jacobian
    time_jacobian = time_jacobian[:, model.active].copy()
    time_jacobian[(current <= 0.0) | ~np.isfinite(raw_times[:, model.active])] = 0.0
    geometry = (source.position, source.tangent, geometry_derivative.position, geometry_derivative.tangent)
    if light.fields.statistics.fast_iwcd:
        from .ray_derivatives import log_jacobian as angular_jacobian

        cosine, x, y = light.direct_geometry
        slopes = angular_derivatives(light, light.cells.centre_mm, cosine, x, y)
        log_jacobian = angular_jacobian(
            geometry, electrons.receivers.position, light.anchor, light.direct_geometry, slopes
        )
    else:
        _, _, _, _, cosine, dcosine, x, dx, y, dy = rays(*geometry, electrons.receivers.position, light.anchor)
        angle, horizontal, vertical = angular_derivatives(light, light.cells.centre_mm, cosine, x, y)
        log_jacobian = (angle[:, :, None] * dcosine + horizontal[:, :, None] * dx + vertical[:, :, None] * dy)
    electron_jacobian = (
        light.direct_weight[:, :, None] * node_jacobian + light.direct_light[:, :, None] * log_jacobian
    )
    error = max(np.max(abs(primary_nodes - light.mu[:light.start])), np.max(abs(nodes - light.direct_nodes)))
    if error > 1e-8 * max(1.0, float(nodes.max()), float(primary_nodes.max())):
        raise ValueError(f"Optical derivative center mismatch: {error}")
    return dict(
        path=path, geometry=geometry, primary=primary_jacobian, primary_mass=primary_node_jacobian,
        primary_time=primary_time_jacobian, electron=electron_jacobian, electron_time=time_jacobian
    )

def primary_wall_tangents(light, path, gradient, optical, *, navigation, matrix_interpolator=None, wall_kernel=None):
    model = light.model
    _, total, mean_time, _, _, static = light.primary_wall
    score = gradient["raw_charge"].copy()
    score[model.active] += gradient["reflected"][0]
    mass_score = optical["primary_light"] + static["transfer"].T @ score
    time_score = optical["primary_time"]
    transfer = static.get("integrated_transfer", static["transfer"])
    if "integrated_transfer" in static:
        count = len(static["position"])
        # Timing part gradients share the same first illumination node.
        mass_score = mass_score[:count] + mass_score[count:]
        time_score = time_score[:count] + time_score[count:]
        total, mean_time = total[:count], mean_time[:count]
    covariance = model.paths.covariance_on_path(model.fixed, path)
    refined, covariance = refine_path(path, covariance, 2)

    def interpolate(value):
        shape = value.shape[1:]
        flat = value.reshape(len(value), -1)
        if matrix_interpolator is not None:
            return matrix_interpolator(refined["s"], path["s"], flat).reshape((len(refined["s"]), ) + shape)
        return np.stack([np.interp(refined["s"], path["s"], flat[:, k]) for k in range(flat.shape[1])],
                        axis=1).reshape((len(refined["s"]), ) + shape)

    position_jacobian = interpolate(path["position_derivative"])
    raw_tangent = interpolate(path["tangent"])
    tangent_jacobian = interpolate(path["tangent_derivative_coeff"])
    norm = np.linalg.norm(raw_tangent, axis=1)
    tangent_jacobian = (
        tangent_jacobian -
        refined["tangent"][:, :, None] * np.einsum("si,sik->sk", refined["tangent"], tangent_jacobian)[:, None, :]
    ) / norm[:, None, None]
    optics = light.wall.optics
    frame_derivative = path.get("frame_derivative", np.zeros((2, 3, position_jacobian.shape[-1])))
    kernel = illuminate_tree_derivative if wall_kernel is None else wall_kernel
    options = {} if NATIVE_INITIALIZER else dict(
        albedo_start=static.get("albedo_start", -1), albedo_table=static.get("albedo_table"),
        albedo_stride=static.get("albedo_stride", 0)
    )
    mass, _, _, position_score, tangent_score, source_jacobian, _, frame_score = (
        kernel(
            static["position"], static["normal"], static["area"], refined["s"], refined["position"], refined["tangent"],
            refined["cos_cherenkov"], refined["frank_tamm"], refined["particle_time_ns"], covariance, model.fixed["e1"],
            model.fixed["e2"], model.track.intensity * optics.seed_material.primary_normalization, 60.0,
            optics.profile.reflection_optics.absorption_length_mm, light.wall.grouped.group_time_per_mm, True,
            *static["tree"], 12.0, mass_score, time_score, total, mean_time, position_jacobian, tangent_jacobian,
            navigation, False, frame_derivative, **options
        )
    )
    if np.max(abs(mass[0] - total)) > 1e-10 * max(1.0, float(total.max())):
        raise ValueError("Curved wall derivative does not reproduce its forward center")
    value = np.einsum("si,sik->k", position_score,
                      position_jacobian) + np.einsum("si,sik->k", tangent_score, tangent_jacobian)
    value += np.einsum("ai,aik->k", frame_score, frame_derivative)
    charge = None
    if navigation:
        support = np.flatnonzero(np.any(source_jacobian != 0.0, axis=1))
        charge = transfer[:, support] @ source_jacobian[support]
    return value, charge

def electron_wall_tangents(light, geometry, *, charge=True):
    grouped = getattr(light.wall, "electron_grouped", light.wall.grouped)
    if not NATIVE_INITIALIZER:
        rows = getattr(light.wall, "electron_geometry_rows", slice(None))
    distance, direction, dr, ddir, cosine, dcosine, x, dx, y, dy = rays(
        *geometry, ((grouped.position_mm) if NATIVE_INITIALIZER else (grouped.position_mm[rows])), light.anchor
    )
    table = light.model.electrons.table
    energy = light.sources.energy_mev
    kinetic, angle, density_table = table.energy_mev, table.cosine, table.yield_density
    energy_index = np.clip(np.searchsorted(kinetic, energy) - 1, 0, len(kinetic) - 2)
    energy_weight = (np.clip(energy, kinetic[0], kinetic[-1]) - kinetic[energy_index]) / np.diff(kinetic)[energy_index]
    clipped = np.clip(cosine, angle[0], angle[-1])
    angle_index = np.clip(np.searchsorted(angle, clipped) - 1, 0, len(angle) - 2)
    row = energy_index[:, None]
    lower = (1 - energy_weight[:, None]
             ) * density_table[row, angle_index] + energy_weight[:, None] * density_table[row + 1, angle_index]
    upper = (1 - energy_weight[:, None]
             ) * density_table[row, angle_index + 1] + energy_weight[:, None] * density_table[row + 1, angle_index + 1]
    slope = (upper - lower) / np.diff(angle)[angle_index]
    density = lower + (clipped - angle[angle_index]) * slope
    slope[(cosine <= angle[0]) | (cosine >= angle[-1])] = 0.0
    dc, gx, gy = angular_derivatives(light, light.cells.centre_mm, cosine, x, y)
    dc += np.divide(slope, density, out=np.zeros_like(slope), where=density > 0.0)
    incidence = np.einsum(
        "spi,pi->sp", direction, ((grouped.outward_normal) if NATIVE_INITIALIZER else (grouped.outward_normal[rows]))
    )
    incidence_derivative = (
        -np.einsum(
            "sik,pi->spk", geometry[2], ((grouped.outward_normal) if NATIVE_INITIALIZER else
                                         (grouped.outward_normal[rows]))
        ) - incidence[:, :, None] * dr
    ) / distance[:, :, None]
    log_derivative = (dc[:, :, None] * dcosine + gx[:, :, None] * dx + gy[:, :, None] * dy)
    if hasattr(light.wall, "electron_incidence"):
        projection, slope = light.wall.electron_incidence(incidence)
        local = np.divide(slope, projection, out=np.zeros_like(slope), where=projection > 0.0)
        log_derivative += local[:, :, None] * incidence_derivative
    else:
        log_derivative += np.divide(
            incidence_derivative, incidence[:, :, None], out=np.zeros_like(incidence_derivative),
            where=incidence[:, :, None] > 0.0
        )
    if not NATIVE_INITIALIZER:
        expand = getattr(light.wall, "electron_geometry_expand", slice(None))
        log_derivative, distance, dr, incidence, incidence_derivative = (
            value[:, expand] for value in (log_derivative, distance, dr, incidence, incidence_derivative)
        )
        if getattr(light.wall, "albedo_table", None) is not None:
            returned = grouped.surface_code == 3
            factor, slope = light.wall.incidence_response(incidence[:, returned])
            log_slope = np.divide(slope, factor, out=np.zeros_like(slope), where=factor > 0)
            log_derivative[:, returned] += (log_slope[:, :, None] * incidence_derivative[:, returned])
    absorption = light.wall.optics.profile.reflection_optics.absorption_length_mm
    log_derivative += (-2 / distance - 1 / absorption)[:, :, None] * dr
    illumination = light.electron_wall_illumination[:, :, None] * log_derivative
    if NATIVE_INITIALIZER:
        return (illumination, grouped.group_time_per_mm * dr, grouped.transfer.T @ illumination.sum(0))
    else:
        return (
            illumination, grouped.group_time_per_mm * dr, grouped.transfer.T @ illumination.sum(0) if charge else None
        )

if not NATIVE_INITIALIZER:

    def electron_wall_pullback(light, geometry, gradient, optical):
        """Differentiate each source's position/tangent, then apply its track map.

        Six local directions replace the much larger bend/pose tensor. This is the same chain rule in reverse order; no
        wall photons or modes are lost.
        """
        sources = len(geometry[0])
        identity = np.broadcast_to(np.eye(3), (sources, 3, 3))
        zero = np.zeros_like(identity)
        local = (
            geometry[0], geometry[1], np.concatenate((identity, zero), axis=2), np.concatenate((zero, identity), axis=2)
        )
        mass, time, _ = electron_wall_tangents(light, local, charge=False)
        score = gradient["raw_charge"] + gradient["delta"]
        score = score.copy()
        score[light.model.active] += gradient["reflected"][1]
        grouped = getattr(light.wall, "electron_grouped", light.wall.grouped)
        mass_score = optical["electron_light"] + (grouped.transfer @ score)[None, :]
        local_score = np.einsum("spk,sp->sk", mass,
                                mass_score) + np.einsum("spk,sp->sk", time, optical["electron_time"])
        return np.einsum("si,sik->k", local_score[:, :3],
                         geometry[2]) + np.einsum("si,sik->k", local_score[:, 3:], geometry[3])

def derivatives(basis, gradient, optical, amplitude=None, pose=None, allow_partial_pose=False):
    light, active = basis.light, basis.model.active
    fields = direct_tangents(light, pose)
    if NATIVE_INITIALIZER:
        wall_value, wall_charge = primary_wall_tangents(
            light, fields["path"], gradient, optical, navigation=amplitude is not None
        )
        electron_light, electron_time, electron_charge = electron_wall_tangents(light, fields["geometry"])
    else:
        frozen = getattr(light, "frozen_background", False)
        if frozen:
            wall_value = np.zeros(fields["path"]["position_derivative"].shape[-1])
            wall_charge = np.zeros_like(fields["primary"])
            electron_charge = np.zeros_like(wall_charge)
            electron_light = electron_time = None
        else:
            wall_value, wall_charge = primary_wall_tangents(
                light, fields["path"], gradient, optical, navigation=amplitude is not None
            )
            if amplitude is None and getattr(light.event, "fast_wall_pullback", False):
                wall_value += electron_wall_pullback(light, fields["geometry"], gradient, optical)
                electron_charge = np.zeros_like(fields["primary"])
                electron_light = electron_time = None
            else:
                electron_light, electron_time, electron_charge = electron_wall_tangents(light, fields["geometry"])
    rows = direct_rows(light)
    columns = fields["path"]["position_derivative"].shape[-1]
    sparse = light.fields.statistics.fast_iwcd
    source_rows = np.arange(light.direct_stop) if sparse else None
    row_count = light.direct_stop if sparse else len(rows)
    mass = np.zeros((row_count, len(active), columns))
    times = np.zeros_like(mass)
    mass[:light.start] = fields["primary_mass"]
    times[:light.start] = fields["primary_time"]
    mass[light.start:light.direct_stop] = fields["electron"][:, active]
    times[light.start:light.direct_stop] = fields["electron_time"]
    electron = fields["electron"].sum(0) + electron_charge
    molecular_charge = np.zeros_like(fields["primary"])
    molecular_rows, molecular_mass, molecular_time = None, None, None
    if not NATIVE_INITIALIZER:
        pose_error = None
    if ((pose is not None and getattr(light.wall.optics, "complete_molecular_pose", False)) if NATIVE_INITIALIZER else
        (not frozen and pose is not None and getattr(light.wall.optics, "complete_molecular_pose", False))):
        from .molecular_pose_derivatives import derivatives as molecular_pose
        try:
            mq, mm, mt = molecular_pose(light, *pose)
            if (len(rows) - light.direct_stop, len(active)) != mm.shape[:2]:
                raise ValueError("Molecular pose rows disagree with the scored measure")
            molecular_charge[:, -5:] = mq
            if sparse:
                molecular_rows = np.arange(light.direct_stop, len(rows))
                molecular_mass, molecular_time = mm, mt
            else:
                mass[light.direct_stop:, :, -5:] = mm
                times[light.direct_stop:, :, -5:] = mt
        except ValueError as error:
            if NATIVE_INITIALIZER or not allow_partial_pose:
                raise
            # Molecular light is fixed over local bends. A failed pose stencil cannot invalidate their already
            # available derivatives.
            pose_error = str(error)

    molecular_total = np.zeros((len(active), columns))
    if molecular_mass is not None:
        molecular_total[:, -5:] = molecular_mass.sum(0)
    else:
        molecular_total = mass[light.direct_stop:].sum(0)
    tangents = dict(
        mu=mass, times=times, raw_charge=fields['primary'] + electron + molecular_charge, delta=electron,
        reflected=np.stack((np.zeros_like(electron_charge[active]), electron_charge[active])),
        totals=np.stack((fields['primary_mass'].sum(0) + molecular_total, fields['electron'][:, active].sum(0)))
    )
    if NATIVE_INITIALIZER or (not frozen and electron_light is not None):
        tangents.update(electron_light=electron_light, electron_time=electron_time)
    value = contract(tangents, gradient, optical, source_rows=source_rows) + wall_value
    if molecular_mass is not None:
        value[-5:] += np.einsum("ijk,ij->k", molecular_mass, optical["mu"][molecular_rows])
        value[-5:] += np.einsum("ijk,ij->k", molecular_time, optical["times"][molecular_rows])
    jacobian = None
    if amplitude is not None:
        tangents["raw_charge"] += wall_charge
        tangents["reflected"][0] += wall_charge[active]
        jacobian = feature_jacobian(basis, amplitude, tangents, source_rows=source_rows)
        if molecular_mass is not None:
            jacobian[-len(active):, -5:] += mean_derivative(
                basis, amplitude, molecular_mass, molecular_time, np.zeros((len(active), 5)), source_rows=molecular_rows
            )
    if not NATIVE_INITIALIZER:
        if pose_error is not None:
            basis.partial_pose_error = pose_error
            return value[:-5], None if jacobian is None else jacobian[:, :-5]
    return value, jacobian
