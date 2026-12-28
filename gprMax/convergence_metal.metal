// Check the live Yee grids and frequency-domain NTFF observations.
// A float4 holds three sums of squares scaled by a common magnitude w.
// Carrying the scale prevents small residuals from vanishing when squared.
#include <metal_stdlib>
using namespace metal;

inline float square(float x) { return x * x; }

inline float4 combine(float4 a, float4 b)
{
    float scale = max(a.w, b.w);
    if (scale == 0) return float4(0);
    return float4(a.xyz * square(a.w / scale) + b.xyz * square(b.w / scale), scale);
}

inline float4 reduce_norm(float4 value)
{
    float scale = simd_max(value.w);
    float factor = scale > 0 ? value.w / scale : 0;
    return float4(simd_sum(value.xyz * square(factor)), scale);
}

struct Region {
    ulong count, start, strides[3], id_start;
    uint ny, nz, kind, first, blocks;
    float impedance, threshold;
};

// kind: 0 flat/strided, 1 material table, 2 sparse boundary,
// 3 split field with explicit weights, 4 incident-line threshold.
kernel void integrate(constant Region &r, device const float *field,
                      device const uint *ids, device const float *weights,
                      device const ulong *offsets, device float4 *partials,
                      uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint width [[threads_per_simdgroup]])
{
    float4 sum(0);
    for (ulong i = tid; i < r.count; i += ulong(r.blocks) * width) {
        ulong j = i;
        if (r.nz) {
            ulong row = i / r.nz;
            j = r.start + (row / r.ny) * r.strides[0] + (row % r.ny) * r.strides[1]
                        + (i % r.nz) * r.strides[2];
        } else if (r.kind == 2) {
            j = offsets[i];
        }
        float v = abs(field[j]);
        if (!isfinite(v)) {
            sum = float4(NAN, 0, 0, 1);
            break;
        }
        if (r.kind == 4) {
            if (v * r.impedance > r.threshold) sum = float4(1, 0, 0, 1);
        } else {
            float weight = r.kind == 1 ? weights[ids[r.id_start + j]] :
                           r.kind == 0 ? 1 : weights[i];
            sum = combine(sum, float4(weight, 0, 0, v));
        }
    }
    sum = reduce_norm(sum);
    if (lane == 0) partials[r.first + tid / width] = sum;
}

// Each component contributes one contiguous range of blocks per frequency.
// A zero sign denotes an incident reference with only an inside DFT.
kernel void surface_norms(constant uint4 &params, constant int &sign,
                          device const float *ir, device const float *ii,
                          device const float *orr, device const float *oi,
                          device const float *weights, device float2 *previous,
                          device float4 *partials,
                          uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                          uint width [[threads_per_simdgroup]])
{
    uint blocks = params.x, count = params.y, first = params.z, components = params.w;
    uint bin = tid / (width * blocks);
    float4 sum(0);
    for (ulong p = tid % (width * blocks); p < count; p += blocks * width) {
        ulong i = ulong(bin) * count + p;
        float2 value(ir[i], ii[i]);
        if (sign) value = (float2(orr[i], oi[i]) + sign * value) * weights[p];
        float2 old = previous[i];
        previous[i] = value;
        if (!all(isfinite(value))) {
            sum = float4(NAN, 0, 0, 1);
            break;
        }
        float2 peak = max(abs(value), abs(old));
        float scale = max(peak.x, peak.y);
        if (scale == 0) continue;
        float2 d = (value - old) / scale;
        value /= scale;
        old /= scale;
        sum = combine(sum, float4(dot(value, value), dot(old, old), dot(d, d), scale));
    }
    sum = reduce_norm(sum);
    if (lane == 0) partials[first + bin * components * blocks + tid / width % blocks] = sum;
}

// Reduce to one scalar per field region, one activity flag per wall
// history and one (current, previous, change) triplet per spectrum.
kernel void finish(constant uint &wall_start, constant float &tolerance,
                   device const uint *starts, device const float4 *partials,
                   device float4 *peaks, device float4 *result,
                   uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                   uint width [[threads_per_simdgroup]])
{
    uint group = tid / width;
    float4 sum(0);
    for (uint j = starts[group] + lane; j < starts[group + 1]; j += width)
        sum = combine(sum, partials[j]);
    sum = reduce_norm(sum);
    if (lane) return;
    if (group >= wall_start && isfinite(sum.x)) {
        float4 peak = peaks[group - wall_start];
        float scale = max(sum.w, peak.w);
        float old = scale > 0 ? peak.x * square(peak.w / scale) : 0;
        float now = scale > 0 ? sum.x * square(sum.w / scale) : 0;
        if (now > old) peaks[group - wall_start] = sum;
        sum = float4(float(now > tolerance * max(now, old)), 0, 0, 1);
    }
    result[group] = sum;
}
