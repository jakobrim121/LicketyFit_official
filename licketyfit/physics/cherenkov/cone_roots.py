"""Close the Cherenkov cone equation against the selected slowing curve.

A coarse source scan supplies candidate roots. This safeguarded Newton step then enforces the physical cone relation
using the same material table as the track energy and particle clock. It also updates the Frank--Tamm light weight for
the small change in emission energy.
"""

import numpy as np
from numba import njit
from ...numerics.interpolation import interpolate_scalar

@njit(cache=True)
def refine_cone_roots(
    receiver_positions, track_start, direction, light_scale, source_distance, source_energy, initial_range,
    visible_length, first_source, particle_mass, phase_index, range_grid, energy_grid, stopping_grid, coordinate_scale
):
    """Refine candidates in place; preserve the supplied iteration and tolerance.

    Direction must be normalized. Distances are mm, energy MeV, and stopping power MeV/mm. A valid sign-changing bracket
    makes bisection the fallback when a Newton proposal leaves the bracket or is nonfinite.
    """
    if len(source_distance) == 0:
        return light_scale, source_distance, source_energy

    def cone_cotangent(distance):
        energy = interpolate_scalar(max(initial_range - coordinate_scale * distance, 0.0), range_grid, energy_grid)
        gamma = 1 + energy / particle_mass
        beta_squared = max(1 - 1 / (gamma * gamma), 1e-30)
        cosine = min(1.0, 1 / (phase_index * np.sqrt(beta_squared)))
        sine = np.sqrt(max(1 - cosine * cosine, 1e-30))
        return cosine / sine

    left_cotangent = cone_cotangent(first_source)
    right_cotangent = cone_cotangent(visible_length)
    displacement = np.empty(3)
    for index in range(len(source_distance)):
        displacement[0] = receiver_positions[index, 0] - track_start[0]
        displacement[1] = receiver_positions[index, 1] - track_start[1]
        displacement[2] = receiver_positions[index, 2] - track_start[2]
        longitudinal = np.dot(displacement, direction)
        transverse = np.sqrt(max(np.dot(displacement, displacement) - longitudinal * longitudinal, 0.0))
        distance = source_distance[index]
        old_energy = source_energy[index]

        # g(s)=0 means that the receiver lies on the cone emitted at s.
        left_residual = longitudinal - first_source - transverse * left_cotangent
        right_residual = longitudinal - visible_length - transverse * right_cotangent
        if left_residual > 0.0 and right_residual <= 0.0:
            lower, upper = first_source, visible_length
            for iteration in range(40):
                energy = interpolate_scalar(
                    max(initial_range - coordinate_scale * distance, 0.0), range_grid, energy_grid
                )
                gamma = 1 + energy / particle_mass
                beta_squared = max(1 - 1 / (gamma * gamma), 1e-30)
                beta = np.sqrt(beta_squared)
                cosine = min(1.0, 1 / (phase_index * beta))
                sine = np.sqrt(max(1 - cosine * cosine, 1e-30))
                residual = longitudinal - distance - transverse * cosine / sine
                if abs(residual) < 1e-9:
                    break
                if residual > 0:
                    lower = distance
                else:
                    upper = distance
                stopping = (interpolate_scalar(energy, energy_grid, stopping_grid) * coordinate_scale)
                derivative = -1 - transverse * stopping / (phase_index * particle_mass * beta**3 * gamma**3 * sine**3)
                proposal = distance - residual / derivative
                if proposal <= lower or proposal >= upper or not np.isfinite(proposal):
                    proposal = 0.5 * (lower + upper)
                distance = proposal

        new_energy = interpolate_scalar(max(initial_range - coordinate_scale * distance, 0.0), range_grid, energy_grid)
        old_gamma = 1 + old_energy / particle_mass
        new_gamma = 1 + new_energy / particle_mass
        old_yield = max(1 - 1 / (phase_index * phase_index * max(1 - 1 / (old_gamma * old_gamma), 1e-30)), 0.0)
        new_yield = max(1 - 1 / (phase_index * phase_index * max(1 - 1 / (new_gamma * new_gamma), 1e-30)), 0.0)
        light_scale[index] = (light_scale[index] * new_yield / old_yield if old_yield > 0 else 0.0)
        source_distance[index] = distance
        source_energy[index] = new_energy
    return light_scale, source_distance, source_energy
