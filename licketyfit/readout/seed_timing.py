"""Frozen fractional-count first-photon likelihood for straight-track seeds.

For each PMT, source times are ordered and source amplitudes are normalized. The probability that a source produces the
first photon is the difference between adjacent tail fractions raised to q/output_efficiency. Each source then
contributes a Gaussian transit-time density. The prompt interval normalizes this mixture. An optional occupancy term
gives weakly supported reflection-only predictions less timing weight.

Final curved fitting uses timing_backend.py and an integer-count posterior; this module deliberately preserves the
supplied initialization calculation.
"""

import math
import numpy as np
from numba import njit

from .counts import positive_suffix, effective_count_first_source_weight
from .gaussian_timing import density_shape, interval_probability, zero_support_nll
from .seed_reflections import reflection_time_bounds, sort_sources, compress_reflections

@njit(cache=True, inline="always")
def seed_window_probability(lower, upper):
    # Beyond nine standard deviations the omitted tails are below one ulp.
    if math.isfinite(lower) and math.isfinite(upper) and lower <= -9.0 and upper >= 9.0:
        return 1.0
    return interval_probability(lower, upper)

@njit(cache=True)
def weight_or_rounding_stop(mass, tail, total, count, mixture, acceptance, precision, use_window):
    """Return -1 only if every later contribution is absorbed by rounding.

    The 2**-60 bound leaves a factor of 64 below half an ulp. This shortcut requires a positive mixture and acceptance;
    it never drops a physically necessary tail to manufacture support where none has been calculated.
    """
    if mass <= 0.0 or total <= 0.0:
        return 0.0
    if tail <= 0.0:
        upper_power = (mass / total)**count
    else:
        upper_power = ((mass + tail) / total)**count
    if (
        use_window and 1e-6 <= count <= 1e6 and mixture > 0.0 and acceptance > 0.0 and upper_power > 0.0
        and upper_power < acceptance * 8.673617379884035e-19
        and upper_power * precision * 0.3989422804014327 < mixture * 8.673617379884035e-19
    ):
        return -1.0
    if tail <= 0.0:
        return upper_power
    return upper_power * (-math.expm1(-count * math.log1p(mass / tail)))

@njit(cache=True, fastmath=True, parallel=True)
def seed_timing_nll(
    base_mass, base_time, patch_mass, patch_time, transfer, delay, minimum_delay, maximum_delay, bins, charge,
    observed_time, inverse_sigma, output_efficiency, prompt_lower, prompt_upper, pe_scale, occupancy_mix,
    support_scale_pe
):
    """Evaluate one clock shift, stopping only when later mass rounds away.

    ``seed_time_scan`` instead prepares all weights once for many shifts. Both use the same source sorting and
    reflected-time compression.
    """
    source_count, channel_count = base_mass.shape
    inverse_sqrt_two_pi = 1.0 / math.sqrt(2.0 * math.pi)
    use_window = (math.isfinite(prompt_lower) and math.isfinite(prompt_upper) and (prompt_upper > prompt_lower))
    lower, upper = reflection_time_bounds(patch_mass, patch_time, minimum_delay, maximum_delay, bins)
    if upper < lower:
        return 1e30
    span = upper - lower
    if span < 1e-12:
        span = 1e-12
    inverse_bin_width = float(bins) / span
    sorted_mass = np.empty(source_count, dtype=np.float64)
    sorted_time = np.empty(source_count, dtype=np.float64)
    reflected_mass = np.empty(bins, dtype=np.float64)
    reflected_moment = np.empty(bins, dtype=np.float64)
    nll = 0.0
    used = 0
    for channel in range(channel_count):
        observed_charge = float(charge[channel])
        time = float(observed_time[channel])
        precision = float(inverse_sigma[channel])
        if observed_charge <= 0.0 or not math.isfinite(time) or precision <= 0.0:
            continue
        valid = sort_sources(base_mass, base_time, channel, sorted_mass, sorted_time)
        reflected_total = compress_reflections(
            patch_mass, patch_time, transfer, delay, channel, reflected_mass, reflected_moment, lower, inverse_bin_width
        )
        total = reflected_total
        for source in range(valid):
            total += float(sorted_mass[source])
        if total <= 0.0 or not math.isfinite(total):
            nll += zero_support_nll(total, occupancy_mix, prompt_lower, prompt_upper)
            used += 1
            continue
        effective_count = (observed_charge / output_efficiency if output_efficiency > 0.0 else observed_charge)
        if effective_count < 1e-06:
            effective_count = 1e-06
        base_total = 0.0
        if occupancy_mix:
            for source in range(valid):
                base_total += float(sorted_mass[source])
        base_tail = positive_suffix(sorted_mass, valid)
        reflected_tail = positive_suffix(reflected_mass, bins)
        total = base_tail[0] + reflected_tail[0]
        mixture = 0.0
        acceptance = 0.0
        weight_sum = 0.0
        direct = 0
        reflected = 0
        while direct < valid or reflected < bins:
            while reflected < bins and reflected_mass[reflected] <= 0.0:
                reflected += 1
            if direct >= valid and reflected >= bins:
                break
            take_base = False
            if reflected >= bins:
                take_base = True
            elif direct < valid:
                reflection_time = (reflected_moment[reflected] / reflected_mass[reflected])
                if float(sorted_time[direct]) <= reflection_time:
                    take_base = True
            if take_base:
                node_mass = float(sorted_mass[direct])
                node_time = float(sorted_time[direct])
                direct += 1
            else:
                node_mass = reflected_mass[reflected]
                node_time = reflected_moment[reflected] / node_mass
                reflected += 1
            later_mass = base_tail[direct] + reflected_tail[reflected]
            weight = weight_or_rounding_stop(
                node_mass, later_mass, total, effective_count, mixture, acceptance, precision, use_window
            )
            if weight == -1.0:
                break
            if weight <= 0.0 or not math.isfinite(weight):
                remaining_power = (later_mass / total)**effective_count
                if remaining_power <= 1e-300:
                    break
                continue
            z = (time - node_time) * precision
            gaussian = density_shape(z)
            if gaussian > 0.0:
                mixture += weight * gaussian * precision * inverse_sqrt_two_pi
            if use_window:
                upper_z = (prompt_upper - node_time) * precision
                lower_z = (prompt_lower - node_time) * precision
                probability = seed_window_probability(lower_z, upper_z)
                if probability > 0.0 and math.isfinite(probability):
                    acceptance += weight * probability
            weight_sum += weight
        denominator = acceptance if use_window else weight_sum
        full_density = (0.0 if denominator <= 0.0 or mixture <= 0.0 else mixture / denominator)
        if occupancy_mix:
            base_pe = max(float(pe_scale) * base_total, 0.0)
            reflected_pe = max(float(pe_scale) * reflected_total, 0.0)
            reflection_probability = -math.expm1(-reflected_pe)
            support_scale = max(float(support_scale_pe), 1e-12)
            direct_gate = base_pe / (base_pe + support_scale)
            trust = direct_gate + (1.0 - direct_gate) * reflection_probability
            uniform_density = 1.0 / max(prompt_upper - prompt_lower, 1e-12)
            density = trust * full_density + (1.0 - trust) * uniform_density
        else:
            density = full_density
        nll += -math.log(max(density, 1e-300))
        used += 1
    return nll if used > 0 else 1e30

@njit(cache=True, fastmath=True)
def seed_time_scan(
    base_mass, base_time, patch_mass, patch_time, transfer, delay, minimum_delay, maximum_delay, bins, charge,
    observed_time, inverse_sigma, shifts, output_efficiency, prompt_lower, prompt_upper, pe_scale, occupancy_mix,
    support_scale
):
    """Profile additive event time without rebuilding geometry at every shift."""
    source_count, channel_count = base_mass.shape
    result = np.zeros(shifts.size)
    if shifts.size == 0:
        return result
    inverse_sqrt_two_pi = 1.0 / math.sqrt(2.0 * math.pi)
    use_window = (math.isfinite(prompt_lower) and math.isfinite(prompt_upper) and prompt_upper > prompt_lower)
    lower, upper = reflection_time_bounds(patch_mass, patch_time, minimum_delay, maximum_delay, bins)
    if upper < lower:
        result[:] = 1e30
        return result
    span = upper - lower
    if span < 1e-12:
        span = 1e-12
    inverse_bin_width = float(bins) / span
    sorted_mass, sorted_time = np.empty(source_count), np.empty(source_count)
    reflected_mass, reflected_moment = np.empty(bins), np.empty(bins)
    node_time, node_weight = np.empty(source_count + bins), np.empty(source_count + bins)
    used = 0
    for channel in range(channel_count):
        q, time, precision = (float(charge[channel]), float(observed_time[channel]), float(inverse_sigma[channel]))
        if q <= 0.0 or not math.isfinite(time) or precision <= 0.0:
            continue
        valid = sort_sources(base_mass, base_time, channel, sorted_mass, sorted_time)
        reflected_total = compress_reflections(
            patch_mass, patch_time, transfer, delay, channel, reflected_mass, reflected_moment, lower, inverse_bin_width
        )
        total = reflected_total
        for source in range(valid):
            total += float(sorted_mass[source])
        if total <= 0.0 or not math.isfinite(total):
            penalty = zero_support_nll(total, occupancy_mix, prompt_lower, prompt_upper)
            for index in range(shifts.size):
                result[index] += penalty
            used += 1
            continue
        effective_count = q / output_efficiency if output_efficiency > 0.0 else q
        if effective_count < 1e-6:
            effective_count = 1e-6
        base_total = 0.0
        if occupancy_mix:
            for source in range(valid):
                base_total += float(sorted_mass[source])
        base_tail, reflected_tail = positive_suffix(sorted_mass, valid), positive_suffix(reflected_mass, bins)
        total = base_tail[0] + reflected_tail[0]
        direct, reflected, nodes = 0, 0, 0
        while direct < valid or reflected < bins:
            while reflected < bins and reflected_mass[reflected] <= 0.0:
                reflected += 1
            if direct >= valid and reflected >= bins:
                break
            take_direct = False
            if reflected >= bins:
                take_direct = True
            elif direct < valid:
                reflection_time = (reflected_moment[reflected] / reflected_mass[reflected])
                if float(sorted_time[direct]) <= reflection_time:
                    take_direct = True
            if take_direct:
                mass, arrival = float(sorted_mass[direct]), float(sorted_time[direct])
                direct += 1
            else:
                mass = reflected_mass[reflected]
                arrival = reflected_moment[reflected] / mass
                reflected += 1
            later_mass = base_tail[direct] + reflected_tail[reflected]
            weight = effective_count_first_source_weight(mass, later_mass, total, effective_count)
            if weight <= 0.0 or not math.isfinite(weight):
                remaining_power = (later_mass / total)**effective_count
                if remaining_power <= 1e-300:
                    break
                continue
            node_time[nodes], node_weight[nodes] = arrival, weight
            nodes += 1
        trust, uniform_density = 1.0, 0.0
        if occupancy_mix:
            base_pe, reflected_pe = max(float(pe_scale) * base_total, 0.0), max(float(pe_scale) * reflected_total, 0.0)
            reflection_probability = -math.expm1(-reflected_pe)
            scale = max(float(support_scale), 1e-12)
            direct_gate = base_pe / (base_pe + scale)
            trust = direct_gate + (1.0 - direct_gate) * reflection_probability
            uniform_density = 1.0 / max(prompt_upper - prompt_lower, 1e-12)
        for index in range(shifts.size):
            shift = float(shifts[index])
            shifted_time, shifted_lower, shifted_upper = (time - shift, prompt_lower - shift, prompt_upper - shift)
            mixture, acceptance, weight_sum = 0.0, 0.0, 0.0
            for source in range(nodes):
                weight, arrival = node_weight[source], node_time[source]
                gaussian = density_shape((shifted_time - arrival) * precision)
                if gaussian > 0.0:
                    mixture += weight * gaussian * precision * inverse_sqrt_two_pi
                if use_window:
                    high_z, low_z = (shifted_upper - arrival) * precision, (shifted_lower - arrival) * precision
                    probability = seed_window_probability(low_z, high_z)
                    if probability > 0.0 and math.isfinite(probability):
                        acceptance += weight * probability
                weight_sum += weight
            if use_window:
                full_density = (0.0 if acceptance <= 0.0 or mixture <= 0.0 else mixture / acceptance)
            else:
                full_density = (0.0 if weight_sum <= 0.0 or mixture <= 0.0 else mixture / weight_sum)
            density = (trust * full_density + (1.0 - trust) * uniform_density if occupancy_mix else full_density)
            result[index] += -math.log(max(density, 1e-300))
        used += 1
    if used == 0:
        result[:] = 1e30
    return result
