"""Share interpolation brackets across path coordinates; unchanged grid and slopes."""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from licketyfit.inference.bending_derivatives import primary_wall_tangents as shared_primary_wall_tangents
from licketyfit.physics.secondary_electrons.interpolation import interpolate as interpolate_matrix
from licketyfit.physics.reflections.wall_illumination_derivative import illuminate_tree_derivative

def refine_path(path, cov, subdivisions):
    s = np.asarray(path["s"])
    ss = np.unique(np.r_[*[s[:-1] + np.diff(s) * j / subdivisions for j in range(subdivisions)], s[-1]])

    def interp(x):
        x = np.asarray(x)
        shape = x.shape[1:]
        a = x.reshape(len(x), -1)
        return interpolate_matrix(ss, s, a).reshape((len(ss), ) + shape)

    out = {k: interp(path[k]) for k in ["position", "tangent", "cos_cherenkov", "frank_tamm", "particle_time_ns"]}
    out["tangent"] /= np.linalg.norm(out["tangent"], axis=1)[:, None]
    out["s"] = ss
    return out, interp(cov)

def primary_wall_tangents(light, path, gradient, optical, *, navigation):
    return shared_primary_wall_tangents(
        light, path, gradient, optical, navigation=navigation, matrix_interpolator=interpolate_matrix,
        wall_kernel=illuminate_tree_derivative
    )

@contextmanager
def installed():
    from licketyfit.physics.reflections import curved_reflection, wall_illumination
    from licketyfit.inference import bending_derivatives

    with (
        patch.object(curved_reflection, "refine_path",
                     refine_path), patch.object(wall_illumination, "refine_path", refine_path),
        patch.object(bending_derivatives, "refine_path",
                     refine_path), patch.object(bending_derivatives, "primary_wall_tangents", primary_wall_tangents)
    ):
        yield
