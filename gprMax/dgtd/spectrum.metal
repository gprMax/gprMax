// Preserve the compensation term under floating-point optimisation.
// The host compiles this library without fast-math reassociation.
#include <metal_stdlib>
using namespace metal;

// One SIMD group per (frequency, time tile, channel). Reuse the same local
// phase for every tile. Its absolute phase is restored in the host reduction.
kernel void trace_dft(device const float *history, device const float2 *phases,
                      device float2 *partial, constant int &channels, constant int &start,
                      constant int &count, constant int &size, constant int &tiles,
                      uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint width [[threads_per_simdgroup]])
{
    uint row = i / width, channel = row % channels;
    uint tile = (row / channels) % tiles, bin = row / (channels * tiles);
    uint n = min(uint(size), uint(count) - tile * size);
    float2 sum(0), correction(0);
    for (uint j = lane; j < n; j += width) {
        ulong t = ulong(start) + tile * size + j;
        float2 increment = history[t * channels + channel] * phases[bin * size + j] - correction;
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
