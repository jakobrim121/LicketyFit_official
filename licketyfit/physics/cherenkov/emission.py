"""Local Cherenkov yield factor for a charged particle in a fixed phase index."""

import numpy as np

def frank_tamm_weight(kinetic_energy_mev, mass_mev, phase_index):
    """Return max(1 - 1/(n² beta²), 0), without spectral normalization."""
    energy = np.asarray(kinetic_energy_mev, dtype=np.float64)
    mass, index = float(mass_mev), float(phase_index)
    gamma = 1.0 + energy / max(mass, 1e-30)
    beta_squared = 1.0 - 1.0 / np.maximum(gamma * gamma, 1e-30)
    beta_squared = np.maximum(beta_squared, 0.0)
    denominator = index * index * beta_squared
    weight = np.zeros_like(energy, dtype=np.float64)
    above_threshold = denominator > 1.0
    weight[above_threshold] = 1.0 - 1.0 / denominator[above_threshold]
    return weight
