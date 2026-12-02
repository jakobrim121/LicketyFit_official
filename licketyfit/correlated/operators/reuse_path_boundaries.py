"""Find a path's water crossing once and reuse it for its two Jacobians.

Ordinary physical paths need one boundary check. A path with unphysical exterior slopes still uses the original
construction, which can discard that exterior suffix before checking the physical slope domain.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from licketyfit.trajectory.curved_path import (PhysicalDomainError, path_from_state, add_coefficient_derivatives)
from licketyfit.trajectory.path_factory import PathFactory

@contextmanager
def installed():
    original = PathFactory.path

    def path(fixed, coefficients, boundary, *, derivatives=False):
        try:
            raw = path_from_state(fixed, coefficients)
        except PhysicalDomainError:
            return original(fixed, coefficients, boundary, derivatives=derivatives)
        visible = boundary.clip(raw, fixed["s"][-1])
        if not derivatives:
            return visible
        raw = add_coefficient_derivatives(raw, fixed, coefficients, visible_end_mm=visible["s"][-1])
        for name in ("position_derivative", "tangent_derivative_coeff"):
            values = raw[name]
            if visible["clipped"]:
                stop, fraction = visible["exit_segment"] + 1, visible["exit_fraction"]
                endpoint = values[stop - 1] + fraction * (values[stop] - values[stop - 1])
                values = (
                    values[:stop] if fraction <= 1e-12 else np.concatenate((values[:stop], endpoint[None]), axis=0)
                )
            visible[name] = np.ascontiguousarray(values)
        return visible

    with patch.object(PathFactory, "path", staticmethod(path)):
        yield
