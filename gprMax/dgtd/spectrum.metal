// Preserve the compensation term under floating-point optimisation.
// The host compiles this library without fast-math reassociation.
#include <metal_stdlib>
using namespace metal;

// One SIMD group per (frequency, time tile, channel). Reuse the same local
// phase for every tile. Its absolute phase is restored in the final reduction.
kernel void trace_dft(device const float *history, device const float2 *phases,
                      device float2 *partial, constant int &channels, constant int &start,
                      constant int &count, constant int &size, constant int &tiles,
                      device const float *drive, constant float &divisor,
                      uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint width [[threads_per_simdgroup]])
{
    uint row = i / width, channel = row % channels;
    uint tile = (row / channels) % tiles, bin = row / (channels * tiles);
    uint n = min(uint(size), uint(count) - tile * size);
    float2 sum(0), correction(0);
    for (uint j = lane; j < n; j += width) {
        ulong t = ulong(start) + tile * size + j;
        float v = history[t * channels + channel];
        if (divisor != 0) {
            float d = drive[t - start];
            v = isnan(d) ? 0 : (d - v) / divisor;
        }
        float2 increment = v * phases[bin * size + j] - correction;
        float2 next = sum + increment;
        correction = (next - sum) - increment;
        sum = next;
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[row] = sum;
}

kernel void surface_dft(device const int *ids, device float2 *total, device float2 *error,
                        constant int &width, device const float *fields, constant int &first,
                        constant int &count, constant float2 *weights, uint i [[thread_position_in_grid]])
{
    float sample = fields[ids[i]];
    for (int bin = 0; bin < count; ++bin) {
        ulong j = ulong(first + bin) * width + i;
        float2 increment = sample * weights[bin] - error[j];
        float2 previous = total[j], sum = previous + increment;
        error[j] = (sum - previous) - increment;
        total[j] = sum;
    }
}

// One thread accumulates one tangential current at a paired face node.
kernel void upwind_dft(device const int4 *ids, device const int *codes,
                       device const float2 *penalty, constant int &stride,
                       device float2 *total, device float2 *error,
                       constant int &width, device const float *fields, constant int &first,
                       constant int &count, constant float2 *weights, uint i [[thread_position_in_grid]])
{
    int4 q = ids[i];
    int code = codes[i];
    float mean = (code > 0 ? 0.5f : -0.5f) * (fields[q.x] + fields[q.y]);
    float jump = fields[q.z] - fields[q.w];
    for (int bin = 0; bin < count; ++bin) {
        ulong j = ulong(first + bin) * width + i;
        float2 value = float2(mean, 0) + penalty[(first + bin) * stride + abs(code) - 1] * jump;
        float2 c = weights[bin];
        float2 increment = value.x * c + value.y * float2(-c.y, c.x) - error[j];
        float2 previous = total[j], sum = previous + increment;
        error[j] = (sum - previous) - increment;
        total[j] = sum;
    }
}

// One group per final (frequency, channel), restoring the absolute phase
// without a large per-sample phase table or a host readback of tile sums.
kernel void finish_trace(device const float2 *partial, device const float2 *origins,
                         device float2 *result, constant int &channels,
                         constant int &tiles, uint i [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]])
{
    uint row = i / width;
    float2 sum(0), error(0);
    for (uint j = lane; j < uint(tiles); j += width) {
        uint q = (row / channels) * tiles + j;
        float2 p = origins[q], v = partial[q * channels + row % channels];
        float2 add = p.x * v + p.y * float2(-v.y, v.x) - error;
        float2 next = sum + add;
        error = (next - sum) - add;
        sum = next;
    }
    sum = simd_sum(sum);
    if (!lane) result[row] = sum;
}

// Sum consecutive tiles with one SIMD group per requested component.
kernel void finish_tiles(device const float *partial, device float *result,
                         constant int &tiles, constant int &channels,
                         uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint width [[threads_per_simdgroup]])
{
    uint row = i / width;
    float sum = 0, error = 0;
    for (uint j = lane; j < uint(tiles); j += width) {
        float add = partial[((row / channels) * tiles + j) * channels + row % channels] - error;
        float next = sum + add;
        error = (next - sum) - add;
        sum = next;
    }
    sum = simd_sum(sum);
    if (!lane) result[row] = sum;
}

kernel void current_norms(device const float *now, device const float *old,
                          device const float4 *geometry, device packed_float3 *stats,
                          constant int &points, uint i [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]])
{
    uint row = i / width;
    float3 sum(0), error(0);
    for (uint p = lane; p < uint(points); p += width) {
        uint base = ((row / 2) * points + p) * 12 + (row % 2) * 6;
        float3 value(0);
        // Scale SI time integrals before squaring to avoid flushing weak
        // changes to zero at the end of a transient.
        for (int c = 0; c < 6; ++c) {
            float x = now[base + c] * 0x1p24f, y = old[base + c] * 0x1p24f;
            float3 v(x, y, x - y);
            value += v * v;
        }
        float3 add = geometry[p].w * value - error;
        float3 next = sum + add;
        error = (next - sum) - add;
        sum = next;
    }
    sum = simd_sum(sum);
    if (!lane) stats[row] = packed_float3(sum);
}

kernel void check_finite(device const float *values, device atomic_uint *invalid,
                         uint i [[thread_position_in_grid]])
{
    if ((as_type<uint>(values[i]) & 0x7f800000u) == 0x7f800000u)
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
}

kernel void copy_spectrum(device const float *values, device float *previous,
                          uint i [[thread_position_in_grid]])
{
    previous[i] = values[i];
}
