// Complex aperture kernels. Each value is (Re high, Im high, Re low, Im low).
// Fast math must be off so the rounding errors in TwoSum and fma survive.
#include <metal_stdlib>
using namespace metal;

using Z = float4;

inline Z two_sum(float2 a, float2 b) {
    float2 s = a + b;
    float2 v = s - a;
    return Z(s, (a - (s - v)) + (b - v));
}

inline Z add(Z a, Z b) {
    Z h = two_sum(a.xy, b.xy);
    return two_sum(h.xy, h.zw + (a.zw + b.zw));
}

inline Z scale(Z a, float2 b) {
    float2 h = a.xy * b.x;
    float2 e = fma(a.xy, b.x, -h) + (a.zw * b.x + a.xy * b.y);
    return two_sum(h, e);
}

inline Z mul(Z a, Z b) {
    Z rotated = Z(-a.y, a.x, -a.w, a.z);
    return add(scale(a, b.xz), scale(rotated, b.yw));
}

inline Z conjugate(Z a) {
    return Z(a.x, -a.y, a.z, -a.w);
}

// The hardware simd_sum would round off the low parts independently.
inline Z reduce_sum(Z a, uint width) {
    for (uint i = width / 2; i; i >>= 1)
        a = add(a, simd_shuffle_xor(a, i));
    return a;
}

kernel void port_overlap(device const Z *a, device const Z *b, device Z *out,
                         constant uint &n, constant uint &cols,
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint width [[threads_per_simdgroup]]) {
    Z v(0);
    for (ulong i = lane; i < n; i += width)
        v = add(v, mul(conjugate(a[ulong(row / cols) * n + i]), b[ulong(row % cols) * n + i]));
    v = reduce_sum(v, width);
    if (!lane) out[row] = v;
}

// One SIMD group per right-hand side. Rows of L, followed by reversed
// rows of U, store off-diagonal entries only. Pr b is zero on static rows.
kernel void port_solve(device const uint *ptr, device const uint *idx, device const Z *values,
                       device const uint *rows, device const uint *cols, device const Z *inverse,
                       device const Z *loads, device Z *scratch, device Z *fields,
                       constant uint &n, constant uint &transverse, constant uint &first,
                       uint column [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint width [[threads_per_simdgroup]]) {
    device Z *work = scratch + ulong(column) * n;
    device const Z *b = loads + ulong(first + column) * transverse;
    for (uint r = 0; r < 2 * n; ++r) {
        uint i = r < n ? r : 2 * n - 1 - r;
        Z v(0);
        for (uint j = ptr[r] + lane; j < ptr[r + 1]; j += width)
            v = add(v, mul(values[j], work[idx[j]]));
        v = reduce_sum(v, width);
        if (!lane) {
            if (r < n) {
                Z rhs = rows[i] < transverse ? b[rows[i]] : Z(0);
                work[i] = add(rhs, -v);
            } else {
                work[i] = mul(add(work[i], -v), inverse[i]);
            }
        }
        simdgroup_barrier(mem_flags::mem_device);
    }
    for (uint i = lane; i < n; i += width)
        fields[ulong(column) * n + i] = work[cols[i]];
}

kernel void port_rows(device const uint *ptr, device const uint *idx, device const Z *values,
                      device const Z *x, device Z *out, uint i [[thread_position_in_grid]]) {
    Z v(0);
    for (uint j = ptr[i]; j < ptr[i + 1]; ++j)
        v = add(v, mul(values[j], x[idx[j]]));
    out[i] = v;
}

// Run twice per column to reorthogonalise against the current basis.
kernel void port_project(device const Z *q, device const Z *w, device Z *h, device Z *correction,
                         constant uint &n, constant uint &column, constant uint &capacity,
                         uint j [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint width [[threads_per_simdgroup]]) {
    Z v(0);
    for (uint i = lane; i < n; i += width)
        v = add(v, mul(conjugate(q[ulong(j) * n + i]), w[i]));
    v = reduce_sum(v, width);
    if (!lane) {
        correction[j] = v;
        ulong dst = ulong(column) * capacity + j;
        h[dst] = add(h[dst], v);
    }
}

kernel void port_combine(device const Z *q, device const Z *weights, device Z *out,
                         constant uint &n, constant uint &k, constant uint &subtract,
                         uint i [[thread_position_in_grid]]) {
    Z v(0);
    for (uint j = 0; j < k; ++j)
        v = add(v, mul(q[ulong(j) * n + i % n], weights[(i / n) * k + j]));
    out[i] = subtract ? add(out[i], -v) : v;
}

kernel void port_normalize(device Z *q, device const Z *w, device Z *projection, device uint *rank,
                           constant uint &n, constant uint &column, constant uint &capacity,
                           uint lane [[thread_index_in_simdgroup]],
                           uint width [[threads_per_simdgroup]]) {
    device Z *h = projection + ulong(column) * capacity;
    uint k = *rank;
    Z v(0);
    for (uint i = lane; i < n; i += width)
        v = add(v, mul(conjugate(w[i]), w[i]));
    v = reduce_sum(v, width);
    float norm2 = 0;
    for (uint i = lane; i < k; i += width)
        norm2 += dot(h[i].xy, h[i].xy);
    float total = simd_sum(norm2) + v.x;
    // Two 24-bit parts give about 47 bits. Deflate at 32 times their
    // roundoff, scaled by the pre-projection norm of the column.
    if (k < capacity && v.x > 0x1p-84f * total) {
        float l = sqrt(v.x);
        Z length = two_sum(float2(l, 0), float2((fma(-l, l, v.x) + v.z) / (2 * l), 0));
        float inv = 1 / length.x;
        Z reciprocal = two_sum(float2(inv, 0),
                               float2((fma(-inv, length.x, 1.0f) - inv * length.z) * inv, 0));
        if (!lane) {
            h[k] = length;
            *rank = k + 1;
        }
        for (uint i = lane; i < n; i += width)
            q[ulong(k) * n + i] = scale(w[i], reciprocal.xz);
    }
}
