"""Factor each charge Jacobian through independent path coordinates.

Evaluate the identical optical integral, accumulate its local path adjoint, then apply the path-mode Jacobian using a
matrix multiplication.
"""

from contextlib import contextmanager
import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from licketyfit.physics.cherenkov.primary_backend import primary_call

import licketyfit.correlated.operators.selected_correlated_posterior as fast
import licketyfit.correlated.operators.scattering_rate_factors as rate
from licketyfit.optics.receiver_support import receiver_mask
from licketyfit.trajectory.path_factory import PathFactory

def evaluate(field, fixed, path, compiler):
    spectrum, settings = field.spectrum, field.settings
    covariance = PathFactory.covariance_on_path(fixed, path)
    cone = np.array([
        1.0 / (path["beta"].max() * spectrum.phase_index.max()),
        1.0 / (path["beta"].min() * spectrum.phase_index.min())
    ])
    mask = receiver_mask(
        field.position, path["s"], path["position"], path["tangent"], path["beta"], cone, covariance,
        settings.aperture_mm, settings.chromatic_cosine_variance
    )
    modes = path["position_derivative"].shape[-1]
    assert (path.get("frame_derivative") is None), "This adjoint is only for omitted bending modes."
    arrays = [
        field.position[mask], field.normal[mask], path["s"], path["position"], path["tangent"],
        path["position_derivative"], path["tangent_derivative_coeff"], path["beta"], path["cos_cherenkov"],
        path["particle_time_ns"], covariance, fixed["e1"], fixed["e2"],
        path.get("frame_derivative", np.zeros((2, 3, modes)))
    ]
    arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in arrays]
    receivers = int(mask.sum())
    charge, geometric = np.empty(receivers), np.empty((receivers, 6 * len(path["s"])))
    unused = np.empty(1)
    directory = Path(__file__).resolve().parent
    source = directory / "kernels/primary_rate_adjoint.cpp"
    library = compiler.load(source)
    if library is None:
        raise RuntimeError(compiler.status[source.name])
    kernel = library.primary_rate_adjoint
    kernel.argtypes, kernel.restype = field.backend.kernels[True].argtypes, ctypes.c_int
    status = primary_call(
        kernel, (receivers, len(path["s"]), modes), arrays, settings, spectrum, field.module_type[mask],
        field.relative_efficiency, field.backend.acceptance,
        [charge, unused, unused, unused, unused, geometric, unused, unused, unused]
    )
    if status:
        raise RuntimeError(f"Charge-only primary kernel failed: {status}")
    path_jacobian = np.concatenate((path["position_derivative"], path["tangent_derivative_coeff"]),
                                   axis=1).reshape(6 * len(path["s"]), modes)
    derivative = geometric @ path_jacobian
    full, jacobian = np.zeros(len(mask)), np.zeros((len(mask), modes))
    full[mask], jacobian[mask] = charge, derivative
    return SimpleNamespace(charge=full, charge_derivative=jacobian)

@contextmanager
def installed(compiler, *, enabled=True):
    original = rate.direct_factors

    def direct_factors(light, **options):
        field = light.model.primary
        with patch.object(field, "evaluate", lambda fixed, path: evaluate(field, fixed, path, compiler)):
            return original(light, **options)

    if enabled:
        with patch.object(rate, "direct_factors", direct_factors), patch.object(fast, "direct_factors", direct_factors):
            yield
    else:
        yield
