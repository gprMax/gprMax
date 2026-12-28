// Huygens surface transfer. Commands run on the serial Yee queue.
// Offsets into the two grids are 64 bit, including leading slice offsets.
#include <metal_stdlib>
using namespace metal;

kernel void gather_taps(constant long *offsets, constant float4 &weights,
                        device const float *field, device float *coarse,
                        uint i [[thread_position_in_grid]]) {
    long step = (i / offsets[6]) * offsets[4] + (i % offsets[6]) * offsets[5];
    float v = 0;
    for (int j = 0; j < 4; ++j)
        v += weights[j] * field[offsets[j] + step];
    coarse[i] = v;
}

// Both bilinear interpolation (two samples) and FITPACK splines (a full
// axis) are separable. The host maps each target coordinate once.
kernel void resample_axis(constant uint4 &shape, device const uint *first,
                          device const float *weights, device const float *source,
                          device float *target, uint i [[thread_position_in_grid]]) {
    uint width = shape.x, taps = shape.y, step = shape.z, rows = shape.w;
    uint index = rows ? i / width : i % width;
    ulong start = (rows ? i % width : (i / width) * step) + ulong(first[index]) * (rows ? step : 1);
    float v = 0;
    for (uint j = 0; j < taps; ++j)
        v += weights[ulong(index) * taps + j] * source[start + j * (rows ? step : 1)];
    target[i] = v;
}

// Inner corrections blend consecutive coarse levels at the fine-grid time.
// Outer corrections sample the fine fields directly at the shared time.
kernel void correct_face(device const ulong2 *map, device const float *gain,
                         device float *field, device const float *previous,
                         device const float *current, constant float2 &blend,
                         uint i [[thread_position_in_grid]]) {
    ulong2 address = map[i];
    field[address.x] += gain[i] * (blend.x * previous[address.y] + blend.y * current[address.y]);
}
