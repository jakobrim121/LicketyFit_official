"""Contract primary-rate derivatives without materializing 56 columns.

For fixed weights, differentiate the primary light along the weighted path perturbation. This retains the original
photon integrals and the complete scored covariance while avoiding an unused dense Jacobian.
"""

import ctypes
from pathlib import Path

import numpy as np
from licketyfit.physics.cherenkov.primary_backend import primary_call

from licketyfit.correlated.operators.primary_rate_model import primary_model
from licketyfit.optics.receiver_support import receiver_mask
from licketyfit.trajectory.path_factory import PathFactory

def kernel_for(compiler, backend):
    here = Path(__file__).resolve().parent
    source = here / "kernels/primary_contract.cpp"
    library = compiler.load(source)
    if library is None:
        raise RuntimeError(compiler.status[source.name])
    kernel = library.primary_contract
    kernel.argtypes = backend.kernels[True].argtypes
    kernel.restype = ctypes.c_int
    return kernel

def contract(model, coefficients, factory, weights, compiler):
    """Return sum_i,j weights[i,j] * primary_rate_jacobian[i,j]."""
    assert model.paths.modes == 12 and factory.modes == 40
    fixed = factory.fixed_state(model.track)
    fixed = dict(fixed, residual_covariance=model.paths.fixed_state(model.track)["residual_covariance"])
    bends = np.zeros((2, 40))
    bends[:, :12] = np.asarray(coefficients).reshape(2, 12)
    path = factory.path(fixed, bends.ravel(), model.boundary, derivatives=True)
    columns = np.r_[np.arange(12, 40), np.arange(52, 80)]
    field = model.primary
    spectrum, settings = field.spectrum, field.settings
    covariance = PathFactory.covariance_on_path(fixed, path)
    cone_range = np.array([
        1.0 / (path["beta"].max() * spectrum.phase_index.max()),
        1.0 / (path["beta"].min() * spectrum.phase_index.min())
    ])
    mask = receiver_mask(
        field.position, path["s"], path["position"], path["tangent"], path["beta"], cone_range, covariance,
        settings.aperture_mm, settings.chromatic_cosine_variance
    )
    selected = weights[model.primary_indices][mask]
    receivers, nodes = len(selected), len(path["s"])
    assert selected.shape == (receivers, 56)
    directions = []
    for key in ("position_derivative", "tangent_derivative_coeff"):
        basis = path[key][..., columns].reshape(nodes * 3, 56)
        directions.append(np.ascontiguousarray((basis @ selected.T).reshape(nodes, 3, receivers)))
    # Omitted bends do not rotate the reference frame. Global-pose finite differences still rebuild the complete frame
    # at each trial hypothesis.
    assert path.get("frame_derivative") is None
    arrays = [
        field.position[mask], field.normal[mask], path["s"], path["position"], path["tangent"], *directions,
        path["beta"], path["cos_cherenkov"], path["particle_time_ns"], covariance, fixed["e1"], fixed["e2"],
        np.zeros((2, 3, 1))
    ]
    arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in arrays]
    charge, derivative, unused = np.empty(receivers), np.empty(receivers), np.empty(1)
    kernel = kernel_for(compiler, field.backend)
    status = primary_call(
        kernel, (receivers, nodes, 1), arrays, settings, spectrum, field.module_type[mask], field.relative_efficiency,
        field.backend.acceptance, [charge, unused, unused, unused, unused, derivative, unused, unused, unused]
    )
    if status:
        raise RuntimeError(f"Primary derivative contraction failed: {status}")
    return float(derivative.sum())

def rate_contract(objective, state, weights, model=None):
    if type(objective.factor_paths).__name__ == "CoupledPaths":
        return float(np.sum(weights * objective.rate_factors(state, model)))
    if model is None:
        model = primary_model(objective.base.evaluator, state)
        if model is None:
            raise ValueError("Invalid covariance derivative probe")
    return contract(model, state[7:31], objective.factor_paths, weights, objective.fitter.optics.compiler)
