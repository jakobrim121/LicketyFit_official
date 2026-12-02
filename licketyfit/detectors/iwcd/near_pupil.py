"""Near-field solid-angle correction referenced to the refracted pupil."""

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .reflector_response import response

class NearPupil:
    """An optical pupil ratio evaluated at one observed-only event anchor."""
    def __init__(self, layout, *, data_directory=None):
        root = Path(__file__).resolve().parents[2] / 'data' if data_directory is None else Path(data_directory)
        data = root / 'detectors/iwcd_near_pupil.jsonl'
        rows = [json.loads(line) for line in data.read_text().splitlines()]
        distance = np.array(sorted({row['distance_mm'] for row in rows}))
        degree = np.array(sorted({row['incidence_deg'] for row in rows}, reverse=True))
        density = np.full((len(distance), len(degree)), np.nan)
        self.resolve_moments = any(isinstance(row['areas'][0], dict) for row in rows)
        moments = np.full((*density.shape, 2), np.nan)
        for row in rows:
            j = int(np.flatnonzero(distance == row['distance_mm'])[0])
            k = int(np.flatnonzero(degree == row['incidence_deg'])[0])
            record = row['areas'][0]
            if record is None:
                continue
            density[j, k] = sum(record['mass'] if self.resolve_moments else record)
            if self.resolve_moments and density[j, k] > 0.:
                moments[j, k] = np.sum(record['theta_time'], axis=0) / density[j, k]
                # Scaling the minute angular offset by distance gives its
                # finite pupil limit and stabilizes long-distance interpolation.
                moments[j, k, 0] *= distance[j]
                moments[j, k, 1] *= 299.792458 / 1.384730463081079
        far = density[-1]
        ratio = density / far[None]
        # The source cannot lie inside the module. Leave the correction at
        # unity when an anchor ray extrapolates into that invalid region.
        ratio[~np.isfinite(ratio)] = 1.
        cosine = np.cos(np.deg2rad(degree))
        grid = np.r_[0., 1. / distance[::-1]], cosine
        self.density_ratio = RegularGridInterpolator(
            grid, np.vstack((np.ones(len(degree)), ratio[::-1])), bounds_error=False, fill_value=None
        )
        if self.resolve_moments:
            for k in range(len(degree)):
                good = np.isfinite(moments[:, k, 0])
                for moment_component in range(2):
                    if np.any(good):
                        moments[:, k, moment_component] = np.interp(
                            1. / distance, (1. / distance[good])[::-1], moments[good, k, moment_component][::-1]
                        )
            if not np.isfinite(moments).all():
                raise ValueError('Missing finite-distance optical moment across an entire incidence angle')
            self.moments = RegularGridInterpolator(
                grid, np.concatenate((moments[-1:], moments[::-1])), bounds_error=False, fill_value=None
            )
        self.ranges = distance[0], cosine[0]
        self.pupil = response(root)[0]
        self.center = layout.position_mm
        self.normal = layout.inward_normal
        self.geometry_codes = np.arange(len(self.center), dtype=np.int64)
        self.active = False
        self.table = None
        self.offset = None

    @contextmanager
    def event_scope(self):
        if self.active:
            raise RuntimeError('Separate workers are required for overlapping near-pupil fits')
        self.active = True
        try:
            yield
        finally:
            self.table = None
            self.offset = None
            self.active = False

    def receiving_correction(self, fixed, effective_receiver):
        if not self.active:
            raise RuntimeError('The near-pupil response requires an observed event scope')
        if self.table is not None:
            return self.table
        direction, beta, distances = fixed['direction'], fixed['beta'], fixed['s']
        difference = self.center - fixed['start']
        parallel = difference @ direction
        lateral = np.linalg.norm(difference - parallel[:, None] * direction, axis=1)
        coordinate = np.clip(parallel - lateral / np.sqrt(max(beta[0]**2 * 1.344**2 - 1., 1.e-12)), 0., distances[-1])
        for _ in range(4):
            speed = np.interp(coordinate, distances, beta)
            coordinate = np.clip(
                parallel - lateral / np.sqrt(np.maximum(speed**2 * 1.344**2 - 1., 1.e-12)), 0., distances[-1]
            )
        source = fixed['start'] + coordinate[:, None] * direction
        full = source - self.center
        physical_range = np.linalg.norm(full, axis=1)
        incoming = np.einsum('ij,ij->i', full, self.normal) / np.maximum(physical_range, 1.e-12)
        self.offset = np.zeros_like(self.center)
        if self.resolve_moments:
            possible = np.flatnonzero((physical_range >= self.ranges[0]) & (incoming >= self.ranges[1]))
            actual = np.column_stack((1. / physical_range[possible], np.clip(incoming[possible], 0., 1.)))
            moment = self.moments(actual)
            axis = full[possible] / physical_range[possible, None]
            transverse = incoming[possible, None] * axis - self.normal[possible]
            transverse /= np.maximum(np.linalg.norm(transverse, axis=1), 1.e-15)[:, None]
            deviation = moment[:, 0] / physical_range[possible]
            direction = -np.sqrt(np.maximum(1. - deviation**2, 0.))[:, None] * axis + deviation[:, None] * transverse
            new_range = physical_range[possible] + moment[:, 1]
            receiver = source[possible] + new_range[:, None] * direction
            facing = -np.einsum('ij,ij->i', direction, self.normal[possible])
            verified = (new_range > 0.) & (facing >= self.ranges[1]) & (self.density_ratio(actual) > 0.)
            rows = possible[verified]
            self.offset[rows] = receiver[verified] - effective_receiver[rows]
            effective_receiver = effective_receiver + self.offset
        effective = source - effective_receiver
        model_range = np.linalg.norm(effective, axis=1)
        angle = np.einsum('ij,ij->i', effective, self.normal) / np.maximum(model_range, 1.e-12)
        selected = (physical_range >= self.ranges[0]) & (incoming >= self.ranges[1]) & (angle >= self.ranges[1])
        a = np.clip(incoming[selected], 0., 1.)
        b = np.clip(angle[selected], 0., 1.)
        reference = self.density_ratio(np.column_stack((1. / physical_range[selected], a)))
        correction = reference * (self.pupil(a) / self.pupil(b))
        correction *= (model_range[selected]**2 + 60.**2) / (physical_range[selected]**2 + 40.**2)
        values = np.ones(len(self.center))
        values[selected] = correction
        if not np.isfinite(values).all() or values.min() < 0.:
            raise ValueError('Invalid finite-distance receiving ratio')
        self.table = np.ascontiguousarray(np.repeat(values[:, None], 2, axis=1))
        return self.table
