// Integrate the receiver atlas along each incident photon ray.
// Eight SIMD lanes are the eight corners of a trilinear cell. We keep ray,
// quadrature and corner summations in the supplied fast fitter's order.
#include <algorithm>
#include <cmath>
#include <vector>
#include <immintrin.h>

using Corners = double __attribute__((vector_size(64)));
static inline Corners broadcast(double value) { return _mm512_set1_pd(value); }

static int cell_index(double coordinate, const double *grid, int size) {
    if (coordinate <= grid[0]) return 0;
    if (coordinate >= grid[size - 1]) return size - 2;
    int lower = 0, upper = size;
    while (lower < upper) {
        int middle = (lower + upper) / 2;
        if (grid[middle] < coordinate)
            lower = middle + 1;
        else
            upper = middle;
    }
    return lower - 1;
}

template <typename Moment>
static int integrate(int ray_count, int nx, int ny, int nz, int quadrature_count, const double *source,
                     const double *direction, const double *polarization, const double *extent,
                     const double *polarized_weight, const double *isotropic_weight, const double *incident_attenuation,
                     const double *outgoing_attenuation, const long long *channel, const double *xs, const double *ys,
                     const double *zs, const Moment *moments, double reference_attenuation, const double *nodes,
                     const double *weights, double *output) {
    double total = 0., rayleigh = 0., raman = 0., mass_error = 0.;
    long long segments = 0;
    std::vector<double> edges(nx + ny + nz + 2);
    for (int ray = 0; ray < ray_count; ++ray) {
        if (extent[ray] <= 0. || !std::isfinite(extent[ray])) return 2;
        edges[0] = 0.;
        edges[1] = extent[ray];
        int edge_count = 2;
        // Split where the ray crosses an atlas plane. Inside each resulting
        // interval the eight trilinear interpolation weights are polynomials.
        for (int axis = 0; axis < 3; ++axis) {
            const double *grid = axis == 0 ? xs : axis == 1 ? ys : zs;
            int size = axis == 0 ? nx : axis == 1 ? ny : nz;
            if (std::abs(direction[3 * ray + axis]) > 1e-14) {
                for (int plane = 0; plane < size; ++plane) {
                    double distance = (grid[plane] - source[3 * ray + axis]) / direction[3 * ray + axis];
                    if (distance > 0. && distance < extent[ray]) edges[edge_count++] = distance;
                }
            }
        }
        std::sort(edges.begin(), edges.begin() + edge_count);
        segments += edge_count - 1;
        double mass = 0., ray_charge = 0.;
        double ex = polarization[3 * ray], ey = polarization[3 * ray + 1], ez = polarization[3 * ray + 2];
        double wa = polarized_weight[ray], wb = isotropic_weight[ray];
        double projection[7] = {wa + wb,
                                (-wa * ex) * ex,
                                (-wa * ey) * ey,
                                (-wa * ez) * ez,
                                ((-2. * wa) * ex) * ey,
                                ((-2. * wa) * ex) * ez,
                                ((-2. * wa) * ey) * ez};
        double delta = outgoing_attenuation[ray] - reference_attenuation;
        double second_order = (.5 * delta) * delta;
        for (int cell = 0; cell < edge_count - 1; ++cell) {
            double half = .5 * (edges[cell + 1] - edges[cell]), middle = .5 * (edges[cell + 1] + edges[cell]);
            int ix = cell_index(source[3 * ray] + middle * direction[3 * ray], xs, nx);
            int iy = cell_index(source[3 * ray + 1] + middle * direction[3 * ray + 1], ys, ny);
            int iz = cell_index(source[3 * ray + 2] + middle * direction[3 * ray + 2], zs, nz);
            long long offsets[8];
            int corner_index = 0;
            for (int ax = 0; ax < 2; ++ax)
                for (int ay = 0; ay < 2; ++ay)
                    for (int az = 0; az < 2; ++az)
                        offsets[corner_index++] = (((long long)(ix + ax) * ny + iy + ay) * nz + iz + az) * 21;
            Corners corner = broadcast(0.);
            // At each corner contract the scalar/tensor response with the
            // polarization, including the second-order attenuation correction.
            for (int component = 0; component < 7; ++component) {
                Corners m0, m1, m2;
                for (int c = 0; c < 8; ++c) {
                    m0[c] = double(moments[offsets[c] + component]);
                    m1[c] = double(moments[offsets[c] + 7 + component]);
                    m2[c] = double(moments[offsets[c] + 14 + component]);
                }
                corner +=
                    broadcast(projection[component]) * ((m0 - broadcast(delta) * m1) + broadcast(second_order) * m2);
            }
            if (_mm512_cmp_pd_mask(corner, broadcast(0.), _CMP_LT_OQ)) return 3;
            Corners measure = broadcast(0.);
            for (int q = 0; q < quadrature_count; ++q) {
                double distance = middle + half * nodes[q];
                double tx = std::min(1., std::max(0., (source[3 * ray] + distance * direction[3 * ray] - xs[ix]) /
                                                          (xs[ix + 1] - xs[ix])));
                double ty =
                    std::min(1., std::max(0., (source[3 * ray + 1] + distance * direction[3 * ray + 1] - ys[iy]) /
                                                  (ys[iy + 1] - ys[iy])));
                double tz =
                    std::min(1., std::max(0., (source[3 * ray + 2] + distance * direction[3 * ray + 2] - zs[iz]) /
                                                  (zs[iz + 1] - zs[iz])));
                double survival_measure = (half * weights[q]) * std::exp(-incident_attenuation[ray] * distance);
                mass += survival_measure;
                Corners wx = {1. - tx, 1. - tx, 1. - tx, 1. - tx, tx, tx, tx, tx};
                Corners wy = {1. - ty, 1. - ty, ty, ty, 1. - ty, 1. - ty, ty, ty};
                Corners wz = {1. - tz, tz, 1. - tz, tz, 1. - tz, tz, 1. - tz, tz};
                measure += broadcast(survival_measure) * ((wx * wy) * wz);
            }
            Corners contributions = measure * corner;
            double cell_charge = 0.;
            for (int c = 0; c < 8; ++c) cell_charge += contributions[c];
            if (cell_charge < 0. || !std::isfinite(cell_charge)) return 2;
            ray_charge += cell_charge;
        }
        double expected = incident_attenuation[ray] > 0.
                              ? -std::expm1(-incident_attenuation[ray] * extent[ray]) / incident_attenuation[ray]
                              : extent[ray];
        mass_error = std::max(mass_error, std::abs(mass - expected) / expected);
        total += ray_charge;
        if (channel[ray] == 0)
            rayleigh += ray_charge;
        else
            raman += ray_charge;
    }
    output[0] = total;
    output[1] = rayleigh;
    output[2] = raman;
    output[3] = mass_error;
    output[4] = double(segments);
    output[5] = 0.;
    return 0;
}

extern "C" int receiver_cells(int ray_count, int nx, int ny, int nz, int quadrature_count, int dtype_bytes,
                              const double *source, const double *direction, const double *polarization,
                              const double *extent, const double *polarized_weight, const double *isotropic_weight,
                              const double *incident_attenuation, const double *outgoing_attenuation,
                              const long long *channel, const double *xs, const double *ys, const double *zs,
                              const void *moments, double reference_attenuation, const double *nodes,
                              const double *weights, double *output) {
    if (nx < 2 || ny < 2 || nz < 2 || ray_count < 0 || quadrature_count < 1) return 1;
    if (dtype_bytes == 4)
        return integrate(ray_count, nx, ny, nz, quadrature_count, source, direction, polarization, extent,
                         polarized_weight, isotropic_weight, incident_attenuation, outgoing_attenuation, channel, xs,
                         ys, zs, (const float *)moments, reference_attenuation, nodes, weights, output);
    if (dtype_bytes == 8)
        return integrate(ray_count, nx, ny, nz, quadrature_count, source, direction, polarization, extent,
                         polarized_weight, isotropic_weight, incident_attenuation, outgoing_attenuation, channel, xs,
                         ys, zs, (const double *)moments, reference_attenuation, nodes, weights, output);
    return 1;
}
