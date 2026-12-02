// Integer-count first-arrival timing. The eight SIMD lanes are optical
// sources in one PMT; accumulation over sources and PMTs stays scalar.
// The Python interface and model guide are in response/timing_backend.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <immintrin.h>

using EightDoubles = double __attribute__((vector_size(64)));
using EightIntegers = int __attribute__((vector_size(32)));
static inline EightDoubles broadcast(double x) { return _mm512_set1_pd(x); }

#include "count_math.hpp"

extern "C" int count_timing(int variations, int base_count, int channels, int reflection_count, int count_cap,
                            const double *base_mass, const double *base_time, const double *reflected_mass,
                            const double *reflected_time_moment, const double *reflected_total, const double *charge,
                            const double *times, const double *inverse_sigmas, const double *pe_scales,
                            const double *time_shifts, const double *response, const int64_t *charge_bounds,
                            double prompt_lower, double prompt_upper, double support_scale, int occupancy_mixture,
                            const double *gaussian_grid, int grid_size, double *output) {
    if (variations < 0 || base_count < 0 || channels < 0 || reflection_count < 0 || count_cap < 1 || grid_size < 2)
        return 1;
    std::vector<double> mass(base_count), sorted_times(base_count), base_tail(base_count + 1);
    std::vector<double> reflection_tail(reflection_count + 1), posterior;
    std::vector<double> reflection_times(reflection_count), densities(base_count + reflection_count),
        acceptance_values(base_count + reflection_count);
    std::vector<double> source_mass(base_count + reflection_count), arrival(base_count + reflection_count);
    std::vector<double> later_mass(base_count + reflection_count), weights(base_count + reflection_count);

    for (int variation = 0; variation < variations; ++variation) {
        output[variation] = 0.0;
        const double lower = prompt_lower - time_shifts[variation];
        const double upper = prompt_upper - time_shifts[variation];
        const bool has_window = std::isfinite(lower) && std::isfinite(upper) && upper > lower;
        for (int channel = 0; channel < channels; ++channel) {
            const double inverse_sigma = inverse_sigmas[channel];
            const double observed_time = times[channel] - time_shifts[variation];
            if (charge[channel] <= 0 || !std::isfinite(observed_time) || inverse_sigma <= 0) continue;

            int valid_count = 0;
            for (int source = 0; source < base_count; ++source) {
                const int64_t index = (int64_t(variation) * base_count + source) * channels + channel;
                const double intensity = base_mass[index], time = base_time[index];
                if (intensity <= 0 || !std::isfinite(intensity) || !std::isfinite(time)) continue;
                int position = valid_count;
                while (position > 0 && time < sorted_times[position - 1]) {
                    mass[position] = mass[position - 1];
                    sorted_times[position] = sorted_times[position - 1];
                    --position;
                }
                mass[position] = intensity;
                sorted_times[position] = time;
                ++valid_count;
            }
            base_tail[valid_count] = 0.0;
            for (int source = valid_count - 1; source >= 0; --source)
                base_tail[source] = base_tail[source + 1] + mass[source];
            reflection_tail[reflection_count] = 0.0;
            const double *channel_reflection = reflected_mass + int64_t(channel) * reflection_count;
            const double *channel_moment = reflected_time_moment + int64_t(channel) * reflection_count;
            for (int source = reflection_count - 1; source >= 0; --source) {
                reflection_tail[source] = reflection_tail[source + 1];
                if (std::isfinite(channel_reflection[source]) && channel_reflection[source] > 0)
                    reflection_tail[source] += channel_reflection[source];
            }
            const double total = base_tail[0] + reflection_tail[0];
            if (total <= 0 || !std::isfinite(total)) {
                output[variation] +=
                    total == 0.0 && occupancy_mixture && has_window ? std::log(upper - lower) : -std::log(1e-300);
                continue;
            }
            for (int source = 0; source < reflection_count; ++source)
                reflection_times[source] = channel_moment[source] / channel_reflection[source];
            count_posterior(std::max(pe_scales[variation] * total, 1e-300),
                            response + int64_t(channel) * (count_cap + 1), count_cap, int(charge_bounds[channel]),
                            posterior);

            // Merge the two sorted measures. At tied times, base sources stay
            // first, matching the scalar implementation exactly.
            int base_index = 0, reflection_index = 0, source_count = 0;
            while (base_index < valid_count || reflection_index < reflection_count) {
                while (reflection_index < reflection_count && channel_reflection[reflection_index] <= 0)
                    ++reflection_index;
                if (base_index >= valid_count && reflection_index >= reflection_count) break;
                bool take_base = reflection_index >= reflection_count;
                if (!take_base && base_index < valid_count)
                    take_base = sorted_times[base_index] <= reflection_times[reflection_index];
                if (take_base) {
                    source_mass[source_count] = mass[base_index];
                    arrival[source_count] = sorted_times[base_index];
                    ++base_index;
                } else {
                    source_mass[source_count] = channel_reflection[reflection_index];
                    arrival[source_count] = reflection_times[reflection_index];
                    ++reflection_index;
                }
                later_mass[source_count] = base_tail[base_index] + reflection_tail[reflection_index];
                ++source_count;
            }

            // Evaluate G(hi)-G(lo) by coupled Horner recurrences in eight lanes.
            for (int first = 0; first < source_count; first += 8) {
                const int width = std::min(8, source_count - first);
                EightDoubles fraction = {}, lower_fraction = {}, upper_fraction = {};
                for (int lane = 0; lane < width; ++lane) {
                    fraction[lane] = source_mass[first + lane] / total;
                    lower_fraction[lane] = later_mass[first + lane] / total;
                    upper_fraction[lane] = lower_fraction[lane] + fraction[lane];
                }
                EightDoubles value = broadcast(posterior.back()), difference = {};
                for (int count = int(posterior.size()) - 2; count >= 0; --count) {
                    difference = upper_fraction * difference + value;
                    value = lower_fraction * value + broadcast(posterior[count]);
                }
                const EightDoubles weight = fraction * difference;
                for (int lane = 0; lane < width; ++lane) weights[first + lane] = weight[lane];
            }

            // Vectorize lookup interpolation; evaluate rare Gaussian tails
            // with scalar libm, then retain scalar source-order accumulation.
            for (int first = 0; first < source_count; first += 8) {
                const int width = std::min(8, source_count - first);
                EightDoubles absolute_z = {};
                for (int lane = 0; lane < width; ++lane)
                    absolute_z[lane] = std::abs((observed_time - arrival[first + lane]) * inverse_sigma);
                const EightDoubles coordinate = absolute_z * ((grid_size - 1) / 8.0);
                const EightDoubles safe =
                    _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(coordinate, broadcast(0.0), _CMP_GE_OQ),
                                        _mm512_min_pd(coordinate, broadcast(grid_size - 2)));
                const EightIntegers indices = __builtin_convertvector(safe, EightIntegers);
                const EightDoubles fraction = coordinate - __builtin_convertvector(indices, EightDoubles);
                const EightDoubles left = _mm512_i32gather_pd((__m256i)indices, gaussian_grid, 8);
                const EightDoubles right = _mm512_i32gather_pd((__m256i)(indices + 1), gaussian_grid, 8);
                EightDoubles density = left + fraction * (right - left);
                for (int lane = 0; lane < width; ++lane) {
                    if (absolute_z[lane] >= 8.0)
                        density[lane] =
                            absolute_z[lane] >= 38.5 ? 0.0 : std::exp(-.5 * absolute_z[lane] * absolute_z[lane]);
                    densities[first + lane] = density[lane];
                }
#ifdef LF_FAST_TIMING
                if (has_window) {
                    EightDoubles lo = {}, hi = {};
                    for (int lane = 0; lane < width; ++lane) {
                        lo[lane] = (lower - arrival[first + lane]) * inverse_sigma;
                        hi[lane] = (upper - arrival[first + lane]) * inverse_sigma;
                    }
                    EightDoubles probability = normal_intervals(lo, hi);
                    for (int lane = 0; lane < width; ++lane) acceptance_values[first + lane] = probability[lane];
                }
#endif
            }
            double density = 0.0, acceptance = 0.0, weight_sum = 0.0;
            for (int source = 0; source < source_count; ++source) {
                const double weight = weights[source];
                if (weight <= 0 || !std::isfinite(weight)) continue;
                density += weight * densities[source] * inverse_sigma / std::sqrt(2 * M_PI);
                if (has_window)
#ifdef LF_FAST_TIMING
                    acceptance += weight * acceptance_values[source];
#else
                    acceptance += weight * normal_interval((lower - arrival[source]) * inverse_sigma,
                                                           (upper - arrival[source]) * inverse_sigma);
#endif
                weight_sum += weight;
            }
            const double denominator = has_window ? acceptance : weight_sum;
            density = denominator > 0 ? density / denominator : 0.0;
            if (occupancy_mixture) {
                const double base_pe = std::max(pe_scales[variation] * base_tail[0], 0.0);
                const double reflection_pe = std::max(pe_scales[variation] * reflected_total[channel], 0.0);
                const double gate = base_pe / (base_pe + std::max(support_scale, 1e-12));
                const double trust = gate + (1.0 - gate) * (-std::expm1(-reflection_pe));
                density = trust * density + (1.0 - trust) / std::max(upper - lower, 1e-12);
            }
            output[variation] += -std::log(std::max(density, 1e-300));
        }
    }
    return 0;
}
