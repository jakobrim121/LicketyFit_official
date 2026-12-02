// Eight simultaneous bend derivatives of the count-conditioned timing law.
// SIMD lanes are coefficients, not sources: source sorting, posterior sums
// and likelihood sums retain their scalar order. Flags request the original
// local finite-difference fallback at source crossings and numerical floors.
#include <cstdint>
#include <immintrin.h>
#include "count_math.hpp"

using EightDoubles = double __attribute__((vector_size(64)));
static inline EightDoubles broadcast(double value) { return _mm512_set1_pd(value); }

static inline double density_shape(double z, const double *grid, int size) {
    const double absolute = std::abs(z);
    if (absolute >= 8.) return absolute >= 38.5 ? 0. : std::exp(-.5 * absolute * absolute);
    const double coordinate = absolute * ((size - 1) / 8.);
    const int index = int(coordinate);
    const double fraction = coordinate - index;
    return grid[index] + fraction * (grid[index + 1] - grid[index]);
}

extern "C" int count_derivative(int base_count, int channels, int reflection_count, int modes, int count_cap,
                                int grid_size, const double *base_mass, const double *base_time,
                                const double *mass_derivative, const double *time_derivative,
                                const double *reflected_mass, const double *reflected_time_moment,
                                const double *reflected_total, const double *charge, const double *observed_time,
                                const double *inverse_sigmas, const double *response, const int64_t *charge_bounds,
                                const double *gaussian_grid, double lower, double upper, double pe_scale,
                                double support_scale, double time_shift, double virtual_step, int occupancy_mixture,
                                double *terms, double *gradients, int64_t *flags) {
    if (modes != 8 || base_count < 0 || channels < 0 || reflection_count < 0 || count_cap < 1 || grid_size < 2)
        return 1;
    std::vector<double> mass(base_count), time(base_count), base_tail(base_count + 1);
    std::vector<double> reflection_tail(reflection_count + 1), probability, probability_derivative, pgf_derivative;
    std::vector<int> source_index(base_count);
    std::vector<EightDoubles> tail_derivative(base_count + 1);
    const EightDoubles zero = broadcast(0.);
    const double normalizer = 1. / std::sqrt(2. * M_PI);
    lower -= time_shift;
    upper -= time_shift;
    for (int channel = 0; channel < channels; ++channel) {
        terms[channel] = 0.;
        flags[channel] = 0;
        for (int mode = 0; mode < 8; ++mode) gradients[8 * channel + mode] = 0.;
        const double inverse_sigma = inverse_sigmas[channel];
        const double observation = observed_time[channel] - time_shift;
        if (charge[channel] <= 0. || !std::isfinite(observation) || inverse_sigma <= 0.) continue;
        int count = 0;
        int64_t flag = 1;
        // Stable insertion sort preserves the base-source order at tied times.
        for (int source = 0; source < base_count; ++source) {
            const int64_t input = int64_t(source) * channels + channel;
            const double intensity = base_mass[input], arrival = base_time[input];
            if (intensity <= 0. || !std::isfinite(intensity) || !std::isfinite(arrival)) {
                for (int mode = 0; mode < 8; ++mode)
                    if (mass_derivative[input * 8 + mode] != 0.) flag = 3;
                continue;
            }
            int position = count;
            while (position > 0 && arrival < time[position - 1]) {
                mass[position] = mass[position - 1];
                time[position] = time[position - 1];
                source_index[position] = source_index[position - 1];
                --position;
            }
            mass[position] = intensity;
            time[position] = arrival;
            source_index[position] = source;
            ++count;
        }
        base_tail[count] = 0.;
        for (int source = count - 1; source >= 0; --source) base_tail[source] = base_tail[source + 1] + mass[source];
        const double *reflection = reflected_mass + int64_t(channel) * reflection_count;
        const double *moment = reflected_time_moment + int64_t(channel) * reflection_count;
        reflection_tail[reflection_count] = 0.;
        for (int source = reflection_count - 1; source >= 0; --source) {
            reflection_tail[source] = reflection_tail[source + 1];
            if (std::isfinite(reflection[source]) && reflection[source] > 0.)
                reflection_tail[source] += reflection[source];
        }
        const double total = base_tail[0] + reflection_tail[0];
#ifdef LF_FUSED_COUNT_DERIVATIVES
        if (total <= 0. || !std::isfinite(total))
            return 2; // Preserve the released whole-batch strict arithmetic fallback.
#else
        if (total <= 0. || !std::isfinite(total)) {
            // Continuous zero-light limit: the charge likelihood still penalizes the observed hit. Timing supplies
            // only the uniform density when zero light and a finite prompt window support that mixture.
            terms[channel] =
                total == 0. && occupancy_mixture && std::isfinite(lower) && std::isfinite(upper) && upper > lower
                    ? std::log(upper - lower)
                    : -std::log(1e-300);
            flags[channel] = 4;
            continue;
        }
#endif
        tail_derivative[count] = zero;
        for (int source = count - 1; source >= 0; --source) {
            EightDoubles derivative =
                _mm512_loadu_pd(mass_derivative + (int64_t(source_index[source]) * channels + channel) * 8);
            tail_derivative[source] = derivative + tail_derivative[source + 1];
        }
        const double mean_pe = std::max(pe_scale * total, 1e-300);
        count_posterior(mean_pe, response + int64_t(channel) * (count_cap + 1), count_cap, int(charge_bounds[channel]),
                        probability);
        if (probability.size() < 2) return 2;
        double mean_count = 0.;
        for (int count = 0; count < int(probability.size()); ++count) mean_count += count * probability[count];
        probability_derivative.resize(probability.size());
        pgf_derivative.resize(probability.size() - 1);
        for (int count = 0; count < int(probability.size()); ++count)
            probability_derivative[count] = probability[count] * (count - mean_count) / mean_pe;
        for (int count = 0; count < int(pgf_derivative.size()); ++count)
            pgf_derivative[count] = (count + 1) * probability[count + 1];

        const bool has_window = std::isfinite(lower) && std::isfinite(upper) && upper > lower;
        int base_index = 0, reflection_index = 0;
        double density = 0., acceptance = 0., weight_sum = 0., previous_arrival = -INFINITY;
        EightDoubles density_derivative = zero, acceptance_derivative = zero;
        EightDoubles weight_sum_derivative = zero, previous_time_derivative = zero;
        while (base_index < count || reflection_index < reflection_count) {
            while (reflection_index < reflection_count && reflection[reflection_index] <= 0.) ++reflection_index;
            if (base_index >= count && reflection_index >= reflection_count) break;
            bool take_base = reflection_index >= reflection_count;
            if (!take_base && base_index < count)
                take_base = time[base_index] <= moment[reflection_index] / reflection[reflection_index];
            int index = -1;
            double intensity, arrival;
            if (take_base) {
                index = source_index[base_index];
                intensity = mass[base_index];
                arrival = time[base_index];
                ++base_index;
            } else {
                intensity = reflection[reflection_index];
                arrival = moment[reflection_index] / intensity;
                ++reflection_index;
            }
            const double tail = base_tail[base_index] + reflection_tail[reflection_index];
            const double fraction = intensity / total, lower_fraction = tail / total,
                         upper_fraction = lower_fraction + fraction;
            // Differentiate the divided-Horner probability-generating function.
            double value = probability.back(), difference = 0.;
            double mean_value = probability_derivative.back(), mean_difference = 0.;
            for (int count = int(probability.size()) - 2; count >= 0; --count) {
                difference = upper_fraction * difference + value;
                value = lower_fraction * value + probability[count];
                mean_difference = upper_fraction * mean_difference + mean_value;
                mean_value = lower_fraction * mean_value + probability_derivative[count];
            }
            double slope_value = pgf_derivative.back(), slope_difference = 0.;
            for (int count = int(pgf_derivative.size()) - 2; count >= 0; --count) {
                slope_difference = upper_fraction * slope_difference + slope_value;
                slope_value = lower_fraction * slope_value + pgf_derivative[count];
            }
            const double weight = fraction * difference;
            const double derivative_fraction = slope_value + fraction * slope_difference;
            const double derivative_lower = fraction * slope_difference, derivative_mean = fraction * mean_difference;
            EightDoubles dt = zero, dm = zero;
            if (index >= 0) {
                const int64_t offset = (int64_t(index) * channels + channel) * 8;
                dt = _mm512_loadu_pd(time_derivative + offset);
                dm = _mm512_loadu_pd(mass_derivative + offset);
            }
            const EightDoubles change = dt - previous_time_derivative;
            previous_time_derivative = dt;
            if (_mm512_cmp_pd_mask(change, zero, _CMP_NEQ_UQ) &
                _mm512_cmp_pd_mask(broadcast(arrival - previous_arrival),
                                   broadcast(virtual_step) * _mm512_abs_pd(change), _CMP_LE_OQ))
                flag = 2;
            previous_arrival = arrival;
            if (weight <= 0. || !std::isfinite(weight)) continue;
            const double z = (observation - arrival) * inverse_sigma, absolute_z = std::abs(z);
            const double pdf = (density_shape(z, gaussian_grid, grid_size) * inverse_sigma) * normalizer;
            double slope;
            if (absolute_z >= 8.)
                slope = absolute_z >= 38.5 ? 0. : -z * std::exp(-.5 * absolute_z * absolute_z);
            else {
                const double factor = (grid_size - 1) / 8.;
                const int index = int(absolute_z * factor);
                slope = factor * (gaussian_grid[index + 1] - gaussian_grid[index]);
                if (z < 0.) slope = -slope;
            }
            const double pdf_time_derivative = ((-slope * inverse_sigma) * inverse_sigma) * normalizer;
            double source_acceptance = 0., acceptance_time_derivative = 0.;
            if (has_window) {
                const double lower_z = (lower - arrival) * inverse_sigma, upper_z = (upper - arrival) * inverse_sigma;
                source_acceptance = normal_interval(lower_z, upper_z);
                acceptance_time_derivative = (inverse_sigma * normalizer) *
                                             (std::exp(-.5 * lower_z * lower_z) - std::exp(-.5 * upper_z * upper_z));
            }
            density += weight * pdf;
            if (has_window) acceptance += weight * source_acceptance;
            weight_sum += weight;
            const EightDoubles total_derivative = tail_derivative[0];
            const EightDoubles fraction_derivative = (dm - broadcast(fraction) * total_derivative) / broadcast(total);
            const EightDoubles lower_derivative =
                (tail_derivative[base_index] - broadcast(lower_fraction) * total_derivative) / broadcast(total);
            const EightDoubles weight_derivative = (broadcast(derivative_fraction) * fraction_derivative +
                                                    broadcast(derivative_lower) * lower_derivative) +
                                                   (broadcast(derivative_mean * pe_scale) * total_derivative);
            density_derivative += weight_derivative * broadcast(pdf) + broadcast(weight * pdf_time_derivative) * dt;
            if (has_window)
                acceptance_derivative += weight_derivative * broadcast(source_acceptance) +
                                         broadcast(weight * acceptance_time_derivative) * dt;
            weight_sum_derivative += weight_derivative;
        }
        const double denominator = has_window ? acceptance : weight_sum;
        const double conditional_density = denominator > 0. ? density / denominator : 0.;
        EightDoubles conditional_derivative = zero;
        if (denominator > 0.)
            conditional_derivative =
                (density_derivative -
                 broadcast(conditional_density) * (has_window ? acceptance_derivative : weight_sum_derivative)) /
                broadcast(denominator);
        else
            flag = 4;
        double result = conditional_density;
        if (occupancy_mixture) {
            const double base_pe = std::max(pe_scale * base_tail[0], 0.);
            const double reflected_pe = std::max(pe_scale * reflected_total[channel], 0.),
                         support = std::max(support_scale, 1e-12);
            const double gate = base_pe / (base_pe + support), reflected_probability = -std::expm1(-reflected_pe);
            const double trust = gate + (1. - gate) * reflected_probability,
                         uniform = 1. / std::max(upper - lower, 1e-12);
            result = trust * conditional_density + (1. - trust) * uniform;
            const EightDoubles trust_derivative =
                (broadcast((support / ((base_pe + support) * (base_pe + support))) * pe_scale) * tail_derivative[0]) *
                broadcast(1. - reflected_probability);
            conditional_derivative =
                broadcast(trust) * conditional_derivative + broadcast(conditional_density - uniform) * trust_derivative;
        }
        if (result <= 1e-300 || !std::isfinite(result))
            flag = 4;
        else {
            const EightDoubles gradient = -conditional_derivative / broadcast(result);
            _mm512_storeu_pd(gradients + 8 * channel, gradient);
        }
        terms[channel] = -std::log(std::max(result, 1e-300));
        flags[channel] = flag;
    }
    return 0;
}
