"""Low-rank photon-rate responses to the 56 omitted scattering coordinates.

Two forward approximations can be compared without fitting event residuals: differentiate at the central 40-mode path,
or differentiate the optically averaged 12-mode field. The latter approximates the first Gaussian chaos coefficient
E[rate * omitted_coordinate] by Stein's identity.

Only direct photons are differentiated. Return-light fluctuations and higher-order optical responses remain separate
approximation errors.
"""

import numpy as np
from licketyfit.trajectory.path_factory import PathFactory

def direct_factors(light, *, averaged=False, factory=None):
    model = light.model
    retained, total = model.paths.modes, 40
    assert retained == 12
    if factory is None:
        factory = PathFactory(
            modes_per_plane=total, grid_points=model.paths.grid, radiation_length_mm=model.paths.radiation_length,
            mcs_enabled=model.paths.mcs_enabled
        )
    assert factory.modes == total and factory.grid == model.paths.grid
    fixed = factory.fixed_state(model.track)
    if averaged:
        fixed = dict(fixed, residual_covariance=model.paths.fixed_state(model.track)["residual_covariance"])
    coefficients = np.zeros((2, total))
    coefficients[:, :retained] = light.bends.reshape(2, retained)
    path = factory.path(fixed, coefficients.ravel(), model.boundary, derivatives=True)
    columns = np.r_[np.arange(retained, total), np.arange(total + retained, 2 * total)]
    for key in ("position_derivative", "tangent_derivative_coeff"):
        path[key] = np.ascontiguousarray(path[key][..., columns])
    response = model.primary.evaluate(fixed, path)
    mean = np.zeros(len(model.event.charge))
    factors = np.zeros((len(mean), len(columns)))
    mean[model.primary_indices] = response.charge
    factors[model.primary_indices] = response.charge_derivative
    return mean, factors
