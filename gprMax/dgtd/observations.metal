// Diagnostics read resident state. Only interpolated samples, element scores
// and reduced energy terms need to cross the queue boundary.
#include <metal_stdlib>
using namespace metal;

kernel void snapshot(device const float *state, device const int *cells,
                     device const float *weights, device const int *components,
                     device float *values, constant int &points, constant int &stride,
                     uint i [[thread_position_in_grid]])
{
    int p = i % points, k = cells[p];
    if (k < 0) {
        values[i] = as_type<float>(0x7fc00000u);
        return;
    }
    int component = components[i / points];
    // Planar modes store three active fields. Inactive components vanish
    // inside the mesh, while all components are undefined outside it.
    if (component < 0) {
        values[i] = 0;
        return;
    }
    float value = 0;
    for (int j = 0; j < np; ++j)
        value += weights[p * np + j] * state[(k * np + j) * stride + component];
    values[i] = value;
}

// Evaluate one quadratic form per cell component, then return one partial
// sum per SIMD group for the final device reduction.
kernel void field_energy(device const int *lookup, device const float *mass,
                         device const float *weights, device float *partial,
                         constant int &components,
                         device const float *state, uint i [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint width [[threads_per_simdgroup]])
{
    int k = i / components;
    device const float *u = state + k * np * components + i % components;
    device const float *m = mass + ulong(lookup[k]) * np * np;
    float value = 0;
    for (int a = 0; a < np; ++a) {
        float product = 0;
        for (int b = 0; b < np; ++b) product += m[a * np + b] * u[components * b];
        value += product * u[components * a];
    }
    float energy = simd_sum(weights[i] * value);
    if (lane == 0) partial[i / width] = energy;
}

// Pilots always use P1. On curved elements integrate the quadratic indicator
// using the physical mass matrix, including off-diagonal terms.
inline float weighted_norm(float4 g, device const float4 *mass)
{
    return dot(g, float4(dot(g, mass[0]), dot(g, mass[1]), dot(g, mass[2]), dot(g, mass[3])));
}

kernel void pilot_indicator(device const int2 *elements, device const float *inverse,
                            device const float *gradient, device const float4 *mass,
                            device float *sums, constant float &z0, constant int &divergence,
                            device const float *fields, uint i [[thread_position_in_grid]])
{
    int2 item = elements[i];
    device const float *cell = fields + 24 * item.x;
    float indicator = 0;
    float4 trace(0);
    for (int c = divergence ? 3 : 0; c < 6; ++c) {
        float3 difference = float3(cell[6+c], cell[12+c], cell[18+c]) - cell[c];
        if (c >= 3) difference *= z0;
        for (int axis = 0; axis < 3; ++axis) {
            if (divergence && axis != c - 3) continue;
            if (item.y < 0) {
                int start = i * 9 + 3 * axis;
                float g = dot(difference, float3(inverse[start], inverse[start+1], inverse[start+2]));
                if (divergence) trace.x += g;
                else indicator += g * g;
            } else {
                device const float *d = gradient + (3 * item.y + axis) * 12;
                float4 g;
                for (int r = 0; r < 4; ++r)
                    g[r] = dot(difference, float3(d[3*r], d[3*r+1], d[3*r+2]));
                if (divergence) trace += g;
                else indicator += weighted_norm(g, mass + 4 * item.y);
            }
        }
    }
    if (divergence)
        indicator = item.y < 0 ? trace.x * trace.x : weighted_norm(trace, mass + 4 * item.y);
    sums[i] += indicator;
}

// A P1 triangle stores three active components at each of its three vertices.
// The in-plane pair begins at 0 for TE and at 1 for TM.
kernel void planar_pilot_indicator(device const packed_float3 *fields,
                                   device const float4 *transform,
                                   device const packed_float3 *scale,
                                   device float *scores, constant int &axis,
                                   uint k [[thread_position_in_grid]])
{
    float3 origin = fields[3*k], weight = scale[k];
    float3 a = (float3(fields[3*k+1]) - origin) * weight;
    float3 b = (float3(fields[3*k+2]) - origin) * weight;
    float4 jac = transform[k];
    float3 dx = jac.x * a + jac.y * b;
    float3 dy = jac.z * a + jac.w * b;
    float value = axis < 0 ? sqrt(dot(dx, dx) + dot(dy, dy)) : abs(dx[axis] + dy[axis+1]);
    // Nonnegative IEEE floats sort by their unsigned bits. This also keeps
    // any nonfinite sample visible to the host's pilot validation.
    scores[k] = as_type<float>(max(as_type<uint>(scores[k]), as_type<uint>(value)));
}

// Scatter the nodal DFT onto the surface quadrature rule. Each output has
// four triples: real and imaginary parts of J = n x H and M = -n x E.
kernel void love_currents(device const float2 *spectrum, device const int *rows,
                          device const float *basis, device const packed_float3 *normals,
                          device packed_float3 *result, constant int &points,
                          constant int &width, constant int &offset, constant int &nodes,
                          uint i [[thread_position_in_grid]])
{
    int q = offset + i % points;
    ulong first = ulong(i / points) * width + rows[q] * nodes * 4;
    float2 v[4] = {};
    for (int j = 0; j < nodes; ++j) {
        float w = basis[q * nodes + j];
        for (int c = 0; c < 4; ++c) v[c] += w * spectrum[first + 4 * j + c];
    }
    float3 n = normals[q];
    int axis = n.x != 0 ? 0 : (n.y != 0 ? 1 : 2);
    for (int c = 0; c < 2; ++c) {
        float3 re(0), im(0);
        for (int j = 0; j < 2; ++j) {
            re[(axis + j + 1) % 3] = v[2*c+j].x;
            im[(axis + j + 1) % 3] = v[2*c+j].y;
        }
        result[4*i+2*c] = packed_float3(re);
        result[4*i+2*c+1] = packed_float3(im);
    }
}

// One SIMD group integrates a tile of a ray. Keeping the four partial
// current transforms in registers avoids an angles-by-surface phase matrix.
kernel void radiation_integral(device const packed_float3 *currents, device const float4 *xyz_area,
                               device const float *wavenumbers, device const packed_float3 *rays,
                               device packed_float3 *partial, constant float &impedance,
                               constant int &points, constant int &directions,
                               constant int &tiles, constant int &size, constant int &first,
                               uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                               uint width [[threads_per_simdgroup]])
{
    uint group = i / width;
    uint ray = first + group / tiles;
    uint frequency = ray / directions;
    float k = wavenumbers[frequency];
    float3 d = rays[ray % directions];
    uint start = (group % tiles) * size;
    uint stop = min(start + size, uint(points));
    float3 jr(0), ji(0), mr(0), mi(0);
    for (uint q = start + lane; q < stop; q += width) {
        float4 sample = xyz_area[q];
        float cosine;
        float sine = sincos(k * dot(sample.xyz, d), cosine);
        cosine *= sample.w;
        sine *= sample.w;
        ulong row = 4 * (ulong(frequency) * points + q);
        float3 j0 = currents[row], j1 = currents[row + 1];
        float3 m0 = currents[row + 2], m1 = currents[row + 3];
        jr += cosine * j0 - sine * j1;
        ji += sine * j0 + cosine * j1;
        mr += cosine * m0 - sine * m1;
        mi += sine * m0 + cosine * m1;
    }
    jr = simd_sum(jr);
    ji = simd_sum(ji);
    mr = simd_sum(mr);
    mi = simd_sum(mi);
    if (lane == 0) {
        // exp(+i omega t) convention. The -ik/(4 pi) factor swaps real and imaginary.
        float scale = k / (4 * M_PI_F);
        partial[2 * group] = packed_float3(scale * (impedance * (ji - d * dot(d, ji)) - cross(d, mi)));
        partial[2 * group + 1] = packed_float3(-scale * (impedance * (jr - d * dot(d, jr)) - cross(d, mr)));
    }
}
