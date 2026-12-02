"""Fourier inversion of the compound-Poisson loss/light distribution.

The density and its first three light moments share one Fourier grid. This numerical calculation receives physical
collision arrays only.
"""

import numpy as np

def conditional_density(
    jump, light, intensity, soft_variance, *, size=8192, extent=16.0, raw_mark_moments=None, zero_probability=None
):
    """Fourier inversion of the joint compound-Poisson loss/light law.

    ``jump`` is a range loss in units of its standard deviation. ``intensity`` is the expected number of collisions at
    each quadrature point. Soft collisions add Gaussian variance. Linear deposition onto the Fourier grid adds a known
    variance, which is subtracted before inversion. The four transforms give the density and its first three light
    moments. Optional raw mark moments include intrinsic fluctuations of a complete electron cascade at fixed transfer
    energy. They change the light law, while preserving exactly the compound-Poisson muon-loss density.
    """
    jump, light, weight = jump.ravel(), light.ravel(), intensity.ravel()
    spacing = 2 * extent / size
    lower = np.floor(jump / spacing).astype(int)
    fraction = jump / spacing - lower
    if lower.min() < 0 or lower.max() + 1 >= size // 2:
        raise ValueError("Range-loss jumps exceed the Fourier grid")
    raw = None
    if raw_mark_moments is not None:
        raw = np.asarray(raw_mark_moments, dtype=float).reshape(-1, 3)
        if raw.shape[0] != light.size or np.any(~np.isfinite(raw)) or np.any(raw < 0):
            raise ValueError("Invalid electron cascade mark moments")
        if not np.allclose(raw[:, 0], light, rtol=1e-12, atol=1e-15):
            raise ValueError("Cascade mean and source mean disagree")
        scale = np.maximum(raw[:, 1], light**2)
        if np.any(raw[:, 1] - light**2 < -1e-12 * np.maximum(scale, 1e-30)):
            raise ValueError("Negative intrinsic source variance")
        scale = np.maximum(raw[:, 0] * raw[:, 2], raw[:, 1]**2)
        if np.any(raw[:, 0] * raw[:, 2] - raw[:, 1]**2 < -1e-12 * np.maximum(scale, 1e-30)):
            raise ValueError("Inconsistent nonnegative source moments")
    histograms = []
    for power in range(4):
        weighted_light = weight * (light**power if raw is None or power == 0 else raw[:, power - 1])
        histograms.append(
            np.bincount(lower, weights=weighted_light * (1 - fraction), minlength=size) +
            np.bincount(lower + 1, weights=weighted_light * fraction, minlength=size)
        )
    extra_variance = float(weight @ (spacing**2 * fraction * (1 - fraction)))
    if soft_variance <= extra_variance:
        raise ValueError("Fourier grid deposition exceeds the available soft variance")
    frequency = 2 * np.pi * np.fft.fftfreq(size, d=spacing)
    transforms = [np.fft.fft(histogram) for histogram in histograms]
    characteristic = np.exp(
        transforms[0] - weight.sum() + 1j * frequency * (weight @ jump) - 0.5 *
        (soft_variance - extra_variance) * frequency**2
    )
    first, second, third = transforms[1:]
    fields = [
        characteristic, characteristic * first, characteristic * (first**2 + second),
        characteristic * (first**3 + 3 * first * second + third)
    ]
    fields = [np.fft.fftshift(np.fft.ifft(field).real) / spacing for field in fields]
    coordinate = -extent + spacing * np.arange(size)
    density = fields[0]
    if density.min() < -1e-10:
        raise ValueError("Negative Fourier probability density")
    density = np.maximum(density, 0.0)
    mass = density.sum() * spacing
    density /= mass
    denominator = np.where(density > 1e-15, density, np.nan)
    mean, second_moment, third_moment = [field / denominator for field in fields[1:]]
    variance = second_moment - mean**2
    third_central = third_moment - 3 * mean * second_moment + 2 * mean**3
    if np.min(variance[density > 1e-9]) < -1e-7:
        raise ValueError("Negative conditional light variance")
    zero_birth = (
        np.exp(-weight.sum()) * np.exp(-0.5 * (coordinate + weight @ jump)**2 / soft_variance) /
        np.sqrt(2 * np.pi * soft_variance) / np.maximum(density, 1e-300)
    )
    if zero_probability is not None:
        zero = np.asarray(zero_probability, dtype=float).ravel()
        if (zero.shape != light.shape or np.any(~np.isfinite(zero)) or np.any((zero < 0) | (zero > 1))):
            raise ValueError("Invalid zero-light cascade probability")
        if np.any((zero == 1) & (light > 0)):
            raise ValueError("A surely dark cascade cannot have positive mean light")
        # Zero total light permits any number of independently dark births. Their lost energy still enters u: thinning
        # their LIGHT does not remove their energy-loss jumps. Compensate only their own Fourier deposition variance, as
        # in the main characteristic function.
        if np.any(zero > 0):
            dark_weight = weight * zero
            dark_extra = float(dark_weight @ (spacing**2 * fraction * (1 - fraction)))
            dark_histogram = np.bincount(lower, weights=dark_weight * (1 - fraction), minlength=size
                                         ) + np.bincount(lower + 1, weights=dark_weight * fraction, minlength=size)
            dark_characteristic = np.exp(
                np.fft.fft(dark_histogram) - weight.sum() + 1j * frequency * (weight @ jump) - 0.5 *
                (soft_variance - dark_extra) * frequency**2
            )
            dark_density = (np.fft.fftshift(np.fft.ifft(dark_characteristic).real) / spacing)
            if np.min(dark_density) < -1e-10:
                raise ValueError("Negative zero-light joint density")
            zero_birth = np.maximum(dark_density, 0.0) / np.maximum(density, 1e-300)
    diagnostics = dict(
        mass=float(mass), u_mean=float(density @ coordinate * spacing),
        u_variance=float(density @ (coordinate**2) * spacing), u_third=float(density @ (coordinate**3) * spacing),
        boundary_mass=float(density[abs(coordinate) > extent * 0.9].sum() * spacing
                            ), histogram_extra_u_variance=extra_variance, expected_births=float(weight.sum()),
        mean_source=float(weight @ light), variance_source=float(weight @ (light**2 if raw is None else raw[:, 1])),
        u_source_covariance=float(weight @ (jump * light))
    )
    return dict(
        u=coordinate, pdf=density, cdf=np.cumsum(density) * spacing, mean=mean, variance=variance,
        third_central=third_central, zero_birth_conditional_probability=zero_birth, diagnostics=diagnostics
    )
