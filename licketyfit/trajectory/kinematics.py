"""Energy, Cherenkov cone and particle clock sampled on the scattering grid.

These arrays depend on the material and remaining range, never on the track's position, orientation, detector or
measured light. Cache them by that complete physical state and attach the world frame separately for each hypothesis.
"""

import numpy as np
from ..physics.cherenkov.emission import frank_tamm_weight

def path_kinematics(basis, energy_at_distance, stopping_power, particle_clock, *, mass_mev, phase_index):
    """Build coefficient-independent arrays from explicit physical laws.

    The callbacks use mm, MeV, MeV/mm and ns. ``basis`` contains distance, displacement, slope, curvature and retained
    variance fraction arrays. Stopping power must come from the same material law as energy and clock.
    """
    distance, _, slope, curvature, fraction = basis
    energy = np.asarray(energy_at_distance(distance), dtype=np.float64)
    mass, index = float(mass_mev), float(phase_index)
    gamma = 1.0 + np.maximum(energy, 0.0) / mass
    beta_squared = np.maximum(1.0 - 1.0 / np.maximum(gamma * gamma, 1.0), 0.0)
    beta = np.sqrt(beta_squared)
    cosine = np.ones_like(beta)
    emitting = index * beta > 1.0
    cosine[emitting] = 1.0 / (index * beta[emitting])
    light_weight = np.asarray(frank_tamm_weight(energy, mass, index), dtype=np.float64)
    saturated_weight = max(1.0 - 1.0 / (index * index), 1e-30)
    light_weight = light_weight / saturated_weight
    stopping = stopping_power(energy)
    cosine_derivative = np.zeros_like(energy)
    valid = emitting & (beta > 0.0)
    cosine_derivative[valid] = stopping[valid] / (index * mass * beta[valid]**3 * gamma[valid]**3)
    clock = np.asarray(particle_clock(distance), dtype=np.float64)
    values = dict(
        s=distance, slope=slope, curvature=curvature, basis_explained_fraction=fraction, energy=energy, beta=beta,
        cos_cherenkov=cosine, dcos_ds=cosine_derivative, frank_tamm=light_weight, particle_time_ns=clock
    )
    return {name: np.ascontiguousarray(value) for name, value in values.items()}
