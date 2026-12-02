#pragma once
// First-arrival probability from the photon-count generating function (PGF):
// G(s) = sum_n P(n | observed charge) s^n. For an atom of mass m and later
// mass r in total mass M, its first-photon weight is G((r+m)/M) - G(r/M).
// The recurrences below avoid subtracting two nearly equal powers.
//
// Shared buffer convention (all arrays contiguous, row-major):
//   na = active PMT count, np = all PMT count, nv = amplitude node count;
//   cap = largest tabulated photon count, stride = number of packed atoms.
//   offsets[i:i+2] bounds the chronological atom list for PMT i.
//   packed rows: fixed mass, electron mass, later fixed mass, later electron
//                mass, observed-time density, prompt-window probability,
//                approximation-error bound, arrival time [ns], source identity.
//   totals rows: all fixed mass, all electron mass, direct fixed mass,
//                direct electron mass, observed-hit flag.
// A photon atom is one quadrature point, not an individually simulated photon.
// Its physical mass is fixed + amplitude * electron. The eight SIMD lanes
// below hold independent atoms; each PMT's final sum retains scalar order.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <immintrin.h>
using V = double __attribute__((vector_size(64)));
static inline V broadcast(double x) { return _mm512_set1_pd(x); }

#include "count_math.hpp"

static inline double exp_lut(double z, const double *lut, int n) {
    double az = std::abs(z);
    if (az >= 8.) return az >= 38.5 ? 0. : std::exp(-.5 * az * az);
    double x = az * ((n - 1) / 8.);
    int i = int(x);
    double f = x - i;
    return lut[i] + f * (lut[i + 1] - lut[i]);
}
static inline double legacy_weight(double mass, double tail, double total, double count) {
    if (mass <= 0 || total <= 0) return 0.;
    if (tail <= 0) return std::pow(mass / total, count);
    return std::pow((mass + tail) / total, count) * (-std::expm1(-count * std::log1p(mass / tail)));
}
