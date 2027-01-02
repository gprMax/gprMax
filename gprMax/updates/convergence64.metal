// Hybrid Yee convergence on full binary64 values in shared storage.
#include "soft64.h"

struct Region64 {
    ulong count, start, strides[3], id_start;
    uint ny, nz, kind, first, blocks;
    ulong impedance, threshold;
};

inline ulong norm_sum64(ulong value, uint width)
{
    for (uint step = width / 2; step; step >>= 1) {
        uint2 other = simd_shuffle_down(as_type<uint2>(value), ushort(step));
        value = add64(value, as_type<ulong>(other));
    }
    return value;
}

// Match the native Metal region types and strided Yee indexing.
kernel void integrate64(constant Region64 &r, device const ulong *field,
                        device const uint *ids, device const ulong *weights,
                        device const ulong *offsets, device ulong *partials,
                        uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint width [[threads_per_simdgroup]])
{
    ulong sum = 0;
    for (ulong i = tid; i < r.count; i += ulong(r.blocks) * width) {
        ulong j = i;
        if (r.nz) {
            ulong row = i / r.nz;
            j = r.start + (row / r.ny) * r.strides[0] + (row % r.ny) * r.strides[1]
                        + (i % r.nz) * r.strides[2];
        } else if (r.kind == 2) {
            j = offsets[i];
        }
        ulong v = field[j] & ~sign64;
        if (v >= inf64) {
            sum = nan64;
            break;
        }
        if (r.kind == 4) {
            // Positive IEEE encodings are ordered by magnitude.
            if (mul64(v, r.impedance) > r.threshold) sum = 0x3ff0000000000000ul;
        } else {
            ulong term = mul64(v, v);
            if (r.kind) term = mul64(term, weights[r.kind == 1 ? ids[r.id_start + j] : i]);
            sum = add64(sum, term);
        }
    }
    sum = norm_sum64(sum, width);
    if (!lane) partials[r.first + tid / width] = sum;
}

kernel void finish64(constant uint &wall_start, constant ulong &tolerance,
                     device const uint *starts, device const ulong *partials,
                     device ulong *peaks, device ulong *result,
                     uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                     uint width [[threads_per_simdgroup]])
{
    uint group = tid / width;
    ulong sum = 0;
    for (uint j = starts[group] + lane; j < starts[group + 1]; j += width)
        sum = add64(sum, partials[j]);
    sum = norm_sum64(sum, width);
    if (lane) return;
    if (group >= wall_start && sum < inf64) {
        ulong peak = max(sum, peaks[group - wall_start]);
        peaks[group - wall_start] = peak;
        sum = sum > mul64(tolerance, peak) ? 0x3ff0000000000000ul : 0;
    }
    result[group] = sum;
}
