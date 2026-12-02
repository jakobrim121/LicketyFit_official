// Pool adjacent photons whose timing acceptance has rounded to a constant.
// The reverse bounds the sum of discarded timing scores by 1e-12 per call.
// The cumulative photon probabilities then telescope.
// Evaluate independent amplitude nodes together. SIMD is across nodes;
// photon counts and source atoms keep their original summation order.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

template <int fixed_nodes>
static int tables_impl(int channels, int atoms, int node_count, int width, int response_width, const int64_t *offsets,
                       const double *packed, const double *response, const double *observed, const double *windows,
                       const double *base, const int64_t *index, const double *edge, const double *amplitude,
                       double *totals, double *output) {
    const int nodes = fixed_nodes ? fixed_nodes : node_count;
    auto buffer = [&]() {
        if constexpr (fixed_nodes)
            return std::array<double, fixed_nodes>{};
        else
            return std::vector<double>(nodes);
    };
    auto a = buffer(), b = buffer(), pa = buffer(), pb = buffer(), total = buffer();
    auto mass = [&](int atom, int k) { return packed[atom] + amplitude[k] * packed[atoms + atom]; };
    auto tail = [&](int atom, int k) { return packed[2 * atoms + atom] + amplitude[k] * packed[3 * atoms + atom]; };
    for (int channel = 0; channel < channels; ++channel) {
        int begin = offsets[channel], end = offsets[channel + 1];
        double *row = output + int64_t(channel) * width * nodes;
        if (observed[channel] <= 0.) std::fill(row, row + nodes, 1.);
        if (begin == end) continue;
        for (int k = 0; k < nodes; ++k) {
            total[k] = mass(begin, k) + tail(begin, k);
            totals[int64_t(channel) * nodes + k] = total[k];
            if (total[k] <= 0.) return 1;
        }
        if (observed[channel] > 0.) {
            for (int atom = begin; atom < end;) {
                double accept = packed[5 * atoms + atom];
                if (accept <= 0.) {
                    ++atom;
                    continue;
                }
                int last = atom;
                if (accept == 1.)
                    while (last + 1 < end && packed[5 * atoms + last + 1] == 1.) ++last;
                for (int k = 0; k < nodes; ++k) {
                    a[k] = (tail(atom, k) + mass(atom, k)) / total[k];
                    b[k] = tail(last, k) / total[k];
                    pa[k] = pb[k] = 1.;
                }
                for (int count = 1; count < width; ++count) {
#pragma omp simd
                    for (int k = 0; k < nodes; ++k) {
                        pa[k] *= a[k];
                        pb[k] *= b[k];
                        row[count * nodes + k] += std::max(pa[k] - pb[k], 0.) * accept;
                    }
                }
                atom = last + 1;
            }
            for (int count = 0; count < width; ++count) {
                double factor = response[int64_t(channel) * response_width + count];
#pragma omp simd
                for (int k = 0; k < nodes; ++k) row[count * nodes + k] *= factor;
            }
        } else {
            // Adjacent atoms with the same clamped timing gate telescope.
            for (int atom = begin; atom < end;) {
                int region = index[2 * atoms + atom];
                int following = region ? index[atoms + atom] : atom + 1;
                for (int k = 0; k < nodes; ++k) {
                    double later = tail(following - 1, k);
                    double combined = mass(atom, k) + tail(atom, k) - later;
                    a[k] = (later + combined) / total[k];
                    b[k] = later / total[k];
                    pa[k] = pb[k] = 1.;
                }
                for (int count = 1; count < std::min(25, width); ++count) {
                    double accept = region == 2 ? edge[count] : (region ? 0. : windows[index[atom] * 24 + count - 1]);
                    double outside = std::max(1. - accept, 0.);
#pragma omp simd
                    for (int k = 0; k < nodes; ++k) {
                        pa[k] *= a[k];
                        pb[k] *= b[k];
                        row[count * nodes + k] += std::max(pa[k] - pb[k], 0.) * outside;
                    }
                }
                atom = following;
            }
            for (int atom = begin; atom < end;) {
                double outside = std::max(1. - base[atom], 0.);
                if (outside <= 0.) {
                    ++atom;
                    continue;
                }
                int last = atom;
                if (outside == 1.)
                    while (last + 1 < end && base[last + 1] == 0.) ++last;
                for (int k = 0; k < nodes; ++k) {
                    a[k] = (tail(atom, k) + mass(atom, k)) / total[k];
                    b[k] = tail(last, k) / total[k];
                    pa[k] = std::pow(a[k], 24);
                    pb[k] = std::pow(b[k], 24);
                }
                for (int count = 25; count < width; ++count) {
#pragma omp simd
                    for (int k = 0; k < nodes; ++k) {
                        pa[k] *= a[k];
                        pb[k] *= b[k];
                        row[count * nodes + k] += std::max(pa[k] - pb[k], 0.) * outside;
                    }
                }
                atom = last + 1;
            }
        }
    }
    return 0;
}

extern "C" int charge_tables(int channels, int atoms, int nodes, int width, int response_width, const int64_t *offsets,
                             const double *packed, const double *response, const double *observed,
                             const double *windows, const double *base, const int64_t *index, const double *edge,
                             const double *amplitude, double *totals, double *output) {
#ifdef LF_DYNAMIC_COUNT_TABLES
    return tables_impl<0>(channels, atoms, nodes, width, response_width, offsets, packed, response, observed, windows,
                          base, index, edge, amplitude, totals, output);
#else
    switch (nodes) {
    case 4:
        return tables_impl<4>(channels, atoms, nodes, width, response_width, offsets, packed, response, observed,
                              windows, base, index, edge, amplitude, totals, output);
    case 6:
        return tables_impl<6>(channels, atoms, nodes, width, response_width, offsets, packed, response, observed,
                              windows, base, index, edge, amplitude, totals, output);
    case 8:
        return tables_impl<8>(channels, atoms, nodes, width, response_width, offsets, packed, response, observed,
                              windows, base, index, edge, amplitude, totals, output);
    default:
        return tables_impl<0>(channels, atoms, nodes, width, response_width, offsets, packed, response, observed,
                              windows, base, index, edge, amplitude, totals, output);
    }
#endif
}
