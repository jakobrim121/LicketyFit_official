"""Joint range-loss and secondary-electron light fluctuations in water.

The muon loses energy through many electron collisions. Large transfers make both a range loss and Cherenkov light;
treating those fluctuations separately would discard their correlation. We retain the selected fitter's compound Poisson
calculation and finite-step electron-light tables.

Units: kinetic energy and transfers in MeV, path/range in mm, collision rate per cm. The coordinate ``u`` is range loss
divided by its standard deviation. Light here is a source yield, before detector efficiency or photon transport.
"""

from functools import lru_cache
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from .collision_process import (
    DATA as DATA,
    ELECTRON_MASS as ELECTRON_MASS,
    MUON_MASS,
    TRANSFER_CUT,
    cascade_mark_arguments,
    cascade_source_table as cascade_source_table,
    collisions,
    constants,
    physics_data,
    quadrature as quadrature,
    tail_bright_birth_intensity,
)
from .loss_density import conditional_density

trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

def law(range_mm, *, grid=257, order=64):
    return _law(physics_data(), range_mm, grid=grid, order=order)

@lru_cache(maxsize=192)
def _law(data, range_mm, *, grid, order):
    """Construct the selected joint law for one exact fitted range.

    ``k + phi*u`` is the fluctuating energy profile along the path. The below-threshold muon segment adds independent
    electron light moments; it does not extend the primary muon's Cherenkov-emitting range.
    """
    energy_grid, range_grid, stopping, _, _, _, tail = constants()
    energy = float(np.interp(range_mm, range_grid, energy_grid))
    distance = float(np.interp(energy, energy_grid, range_grid))
    path = np.linspace(0.0, distance, grid)
    energy = np.interp(distance - path, range_grid, energy_grid)
    hard_rate, hard_loss, light, transfer = collisions(energy, order=order)
    soft_rate, soft_loss, _, _ = collisions(energy, low=0.01, high=TRANSFER_CUT, order=order)
    hard_variance = (hard_rate * hard_loss**2).sum(1) / 10
    soft_variance = (soft_rate * soft_loss**2).sum(1) / 10
    cumulative = cumulative_trapezoid(hard_variance + soft_variance, path, initial=0.0)
    total_variance = float(cumulative[-1])
    sigma_range = np.sqrt(total_variance)
    energy_mode = (np.interp(energy, energy_grid, stopping) * (total_variance - cumulative) / sigma_range)
    widths_cm = np.full(grid, distance / (grid - 1) / 10)
    widths_cm[[0, -1]] *= 0.5
    intensity = hard_rate * widths_cm[:, None]
    soft_fraction = float(trapezoid(soft_variance, path) / total_variance)
    cascade = cascade_mark_arguments(transfer)
    result = conditional_density(hard_loss / sigma_range, light, intensity, soft_fraction, **cascade)
    births, tail_mean, tail_variance, tail_third = tail
    result["mean"] += tail_mean
    result["variance"] += tail_variance
    result["third_central"] += tail_third
    result["zero_birth_conditional_probability"] *= np.exp(-tail_bright_birth_intensity())
    diagnostics = result["diagnostics"]
    visible_mean = float(intensity.ravel() @ light.ravel())
    diagnostics["expected_births"] += births
    diagnostics["mean_source"] += tail_mean
    diagnostics["variance_source"] += tail_variance
    diagnostics.update(
        visible_mean_source=visible_mean, tail_mean_source=tail_mean, tail_variance_source=tail_variance,
        finite_cerenkov_steps=True, radiative_collision_correction=True
    )
    result.update(
        _tail_constants=tail, _tail_bright_intensity=tail_bright_birth_intensity(), s=path, k=energy, phi=energy_mode,
        R=distance, sigma_R=sigma_range, sigma_K=float(energy_mode[0]), soft_variance=soft_fraction,
        hard_jump=hard_loss / sigma_range, source_mark=light, intensity=intensity
    )
    if cascade:
        result["source_raw_mark_moments"] = cascade["raw_mark_moments"]
        result["source_zero_probability"] = cascade["zero_probability"]
        diagnostics["complete_cascade_intrinsic_moments"] = True
    return result

def prior(range_mm, coordinate):
    """Negative log density of u, with the historical constant retained."""
    distribution = law(float(range_mm))
    stable, location = conditional_view(distribution, coordinate)
    if stable is not distribution:
        return -stable["_conditional_tilt"]["log_pdf"] - 0.5 * np.log(2 * np.pi)
    density = np.interp(coordinate, distribution["u"], distribution["pdf"], left=0.0, right=0.0)
    return float(-np.log(max(density, 1e-300) * np.sqrt(2 * np.pi)))

def conditional_view(distribution, coordinate):
    """Recenter a rare loss tail before dividing Fourier moment densities.

    Multiplying the joint law by exp(theta*u) does not change any distribution conditioned on u. It moves an extremely
    unlikely requested u into the numerically resolved center of the Fourier grid. The exact exponential change of
    measure recovers its original log probability.
    """
    if "_conditional_tilt" in distribution:
        return distribution, float(coordinate)
    probability = float(np.interp(coordinate, distribution["u"], distribution["pdf"]))
    if probability >= 1e-7:
        return distribution, float(coordinate)
    cache = distribution.setdefault("_conditional_source_tail_views", {})
    if float(coordinate) in cache:
        return cache[float(coordinate)]
    jump = distribution["hard_jump"].ravel()
    weight = distribution["intensity"].ravel()
    soft = distribution["soft_variance"]
    drift = float(weight @ jump)

    def centered_mean(theta):
        return (float((weight * np.exp(np.minimum(theta * jump, 600.0))) @ jump) - drift + theta * soft - coordinate)

    bounds = (-1000.0, 0.0) if centered_mean(0.0) > 0.0 else (0.0, 100.0)
    theta = brentq(centered_mean, *bounds)
    tilted_weight = weight * np.exp(theta * jump)
    location = coordinate - (float(tilted_weight @ jump) - drift + theta * soft)
    cascade = {}
    if "source_raw_mark_moments" in distribution:
        cascade = dict(
            raw_mark_moments=distribution["source_raw_mark_moments"],
            zero_probability=distribution["source_zero_probability"]
        )
    density = conditional_density(jump, distribution["source_mark"].ravel(), tilted_weight, soft, size=32768, **cascade)
    _, tail_mean, tail_variance, tail_third = distribution["_tail_constants"]
    cumulant = float(weight @ np.expm1(theta * jump) - theta * drift + 0.5 * theta * theta * soft)
    log_pdf = float(np.log(np.interp(location, density["u"], density["pdf"])) + cumulant - theta * coordinate)
    tilted = dict(
        distribution, u=density["u"], pdf=density["pdf"], cdf=density["cdf"],
        intensity=tilted_weight.reshape(distribution["intensity"].shape), mean=density["mean"] + tail_mean,
        variance=density["variance"] + tail_variance, third_central=density["third_central"] + tail_third,
        zero_birth_conditional_probability=density["zero_birth_conditional_probability"] *
        np.exp(-distribution["_tail_bright_intensity"]), _conditional_tilt=dict(
            original_u=float(coordinate), location=float(location), theta=float(theta), log_pdf=log_pdf
        )
    )
    tilted.pop("_conditional_source_tail_views", None)
    cache[float(coordinate)] = tilted, float(location)
    return cache[float(coordinate)]

def legacy_light_moments(distribution, coordinate):
    """Conditional mean, variance and probability of zero electron births."""
    stable, location = conditional_view(distribution, coordinate)
    return [
        float(np.interp(location, stable["u"], stable[key]))
        for key in ("mean", "variance", "zero_birth_conditional_probability")
    ]

def energy_profile(range_mm, coordinate):
    return _energy_profile(physics_data(), range_mm, coordinate)

@lru_cache(maxsize=192)
def _energy_profile(data, range_mm, coordinate):
    """Return distance, kinetic energy and reverse clock for a valid loss mode.

    The endpoint is fixed at Cherenkov threshold. The fitted loss coordinate changes the initial energy and energy along
    the path, not the endpoint. A positive stopping power is required throughout the path.
    """
    distribution = law(float(range_mm))
    distance = distribution["s"]
    kinetic = distribution["k"] + distribution["phi"] * float(coordinate)
    if np.any(np.diff(kinetic) > 1e-7) or np.any(kinetic < constants()[0][0] - 1e-8):
        raise ValueError("Nonmonotone or subthreshold energy profile")
    beta = np.sqrt(kinetic * (kinetic + 2 * MUON_MASS)) / (kinetic + MUON_MASS)
    remaining = (distance[-1] - distance)[::-1]
    clock = cumulative_trapezoid((1 / (beta * 299.792458))[::-1], remaining, initial=0.0)
    stopping = -np.gradient(kinetic, distance, edge_order=2)
    return distance, kinetic, remaining, clock, stopping

def palm_weight(distribution, coordinate):
    """Conditional physical birth weight with the same two-bin FFT deposition."""
    probability = float(np.interp(coordinate, distribution["u"], distribution["pdf"]))
    if probability <= 0:
        raise ValueError("Unsupported source loss coordinate")
    if "source_raw_mark_moments" not in distribution:
        return (
            np.interp(
                coordinate - distribution["hard_jump"], distribution["u"], distribution["pdf"], left=0.0, right=0.0
            ) / probability
        )
    spacing = distribution["u"][1] - distribution["u"][0]
    lower = np.floor(distribution["hard_jump"] / spacing)
    fraction = distribution["hard_jump"] / spacing - lower
    first = np.interp(coordinate - lower * spacing, distribution["u"], distribution["pdf"], left=0.0, right=0.0)
    second = np.interp(coordinate - (lower + 1) * spacing, distribution["u"], distribution["pdf"], left=0.0, right=0.0)
    return ((1 - fraction) * first + fraction * second) / probability

def light_moments(distribution, coordinate):
    if "source_raw_mark_moments" not in distribution:
        return legacy_light_moments(distribution, coordinate)
    stable, location = conditional_view(distribution, coordinate)
    probability = float(np.interp(location, stable["u"], stable["pdf"]))
    if probability <= 0:
        raise ValueError("Unsupported native cascade loss coordinate")

    def mix(value):
        numerator = np.where(stable["pdf"] > 0, stable["pdf"] * value, 0.0)
        return float(np.interp(location, stable["u"], numerator) / probability)

    mean = mix(stable["mean"])
    second = mix(stable["variance"] + stable["mean"]**2)
    variance = second - mean * mean
    atom = mix(stable["zero_birth_conditional_probability"])
    if (not np.isfinite(mean + variance + atom) or variance < -1e-12 * second or not 0 <= atom <= 1 + 1e-12):
        raise ValueError("Inconsistent conditional cascade moments")
    return mean, max(variance, 0.0), min(atom, 1.0)
