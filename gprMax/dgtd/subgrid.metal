// Single-precision centered DGTD subgrids. np and nf are the number of
// volume and face nodes at the mesh's fixed polynomial degree.
#include <metal_stdlib>
using namespace metal;

// A positive tier selects Faraday's electric columns. Tier zero is Ampere,
// which reads all magnetic samples. Masking the two sides independently
// avoids keeping a zero-padded field copy for every time tier.
kernel void faces(device const int2 *elem, device const int *nodes,
                  device const int *plus, device const packed_float4 *geometry,
                  device const float *medium, device const packed_float3 *fields,
                  device const packed_float3 *trace, device packed_float3 *flux,
                  device const int *strides, constant int &tier,
                  uint gid [[thread_position_in_grid]])
{
    int2 cell = elem[gid / (4 * nf)];
    int k = cell.x, j = gid % (4 * nf), id = k * 4 * nf + j;
    int other = plus[id], source = tier ? 0 : 1;
    float3 jump(0);
    if (!tier || strides[k] == tier)
        jump = fields[2 * (k * np + nodes[j]) + source];
    if (other >= 0) {
        int neighbor = other / np;
        if (!tier || strides[neighbor] == tier)
            jump -= float3(fields[2 * other + source]);
        float z = medium[5 * k + 4], zr = medium[5 * neighbor + 4];
        jump *= (tier ? z : -zr) / (z + zr);
    } else if (other == -2) {
        jump = tier ? float3(0) : -jump;  // PMC
    } else if (!tier) {
        jump = float3(0);  // PEC and Yee take the interior H trace.
    } else if (other <= -3 && tier == 1) {
        jump -= float3(trace[-3 - other]);  // Yee E belongs to the fine clock.
    }
    // A mapped lift already includes the integrated normal and area.
    if (cell.y < 0) {
        float4 plane = geometry[id / nf];
        jump = plane.w * cross(plane.xyz, jump);
    }
    flux[id] = packed_float3(jump);
}

// One output triple per node. Tetrahedra touching an active element can
// receive a lift even when their own volume derivative is zero.
kernel void volume(device const int2 *elem, device const float *diff,
                   device const float *lift, device const packed_float3 *inverse,
                   device const packed_float3 *gradient, device const packed_float3 *mapped_lift,
                   device const float *medium, device const packed_float3 *fields,
                   device const packed_float3 *flux, device packed_float3 *rhs,
                   device const int *strides, constant int &tier,
                   uint gid [[thread_position_in_grid]])
{
    int2 cell = elem[gid / np];
    int k = cell.x, r = cell.y, i = gid % np, magnetic = tier != 0;
    int start = 2 * k * np + 1 - magnetic;
    bool active = !tier || strides[k] == tier;
    float3 rate(0);
    if (r < 0) {
        if (active) {
            float3 dr = inverse[3 * k], ds = inverse[3 * k + 1], dt = inverse[3 * k + 2];
            for (int j = 0; j < np; ++j) {
                int col = j * np + i;
                float3 grad = dr * diff[col] + ds * diff[col + np * np] + dt * diff[col + 2 * np * np];
                rate += cross(grad, float3(fields[start + 2 * j]));
            }
            if (magnetic) rate = -rate;
        }
        for (int f = 0; f < 4; ++f)
            for (int j = 0; j < nf; ++j)
                rate += lift[(f * nf + j) * np + i] * float3(flux[(4 * k + f) * nf + j]);
    } else {
        if (active) {
            for (int j = 0; j < np; ++j) {
                float3 grad = gradient[(r * np + j) * np + i];
                rate += cross(grad, float3(fields[start + 2 * j]));
            }
            if (magnetic) rate = -rate;
        }
        for (int j = 0; j < 4 * nf; ++j) {
            float3 normal = mapped_lift[(4 * nf * r + j) * np + i];
            rate += cross(normal, float3(flux[4 * nf * k + j]));
        }
    }
    int out = 2 * (k * np + i) + magnetic;
    rate *= medium[5 * k + magnetic];
    if (active) rate -= medium[5 * k + 2 + magnetic] * float3(fields[out]);
    rhs[out] = packed_float3(rate);
}

kernel void verlet_indexed(device const int *group, device packed_float3 *state,
                           device const packed_float3 *rhs, constant int &offset, constant float &step,
                           uint gid [[thread_position_in_grid]])
{
    int j = 2 * (group[gid / np] * np + gid % np) + offset / 3;
    state[j] = packed_float3(float3(state[j]) + step * float3(rhs[j]));
}

kernel void verlet_stage(device float *state, device const float *rhs, constant int &volume_size,
                         constant int &magnetic, constant float &step,
                         uint gid [[thread_position_in_grid]])
{
    // The tail contains shared Yee electric edges only.
    if (magnetic == (int(gid) < volume_size && gid % 6 >= 3))
        state[gid] += step * rhs[gid];
}

// Each material component has independent polarization pairs. Use both old
// values for the midpoint solve before committing either history increment.
kernel void bulk_verlet(constant int &n, constant int &poles, device const int *ids,
                        device const float *k, device const float *state, device float *rhs,
                        device float *aux, constant float &dt, uint gid [[thread_position_in_grid]])
{
    int j = ids[gid];
    float field = state[j];
    float rate = k[0] * rhs[j] + k[1] * field;
    for (int m = 0; m < poles; ++m) {
        int l = 2 * m * n + gid;
        device const float *c = k + 3 + 6 * m;
        rate -= c[0] * field + c[1] * aux[l] + c[2] * aux[l + n];
    }
    rhs[j] = rate * k[2];
    float midpoint = field + 0.5f * dt * rhs[j];
    for (int m = 0; m < poles; ++m) {
        int l = 2 * m * n + gid;
        device const float *c = k + 3 + 6 * m;
        float p = aux[l], u = aux[l + n];
        aux[l] += dt * (c[0] * midpoint + c[1] * p + c[2] * u);
        aux[l + n] += dt * (c[3] * midpoint + c[4] * p + c[5] * u);
    }
}

kernel void csr(device const int *indptr, device const int *indices, device const float *data,
                device const float *src, device float *dst, device const float *bias,
                constant int &use_bias, uint gid [[thread_position_in_grid]])
{
    float sum = 0.0f;
    for (int j = indptr[gid]; j < indptr[gid + 1]; ++j)
        sum += data[j] * src[indices[j]];
    dst[gid] = use_bias ? bias[gid] + sum : sum;
}

// Adjacent lanes read neighbouring entries in each 32-row slice.
kernel void sliced(device const packed_int3 *rows, device const int *indices,
                   device const float *data, device const float *src, device float *dst,
                   uint gid [[thread_position_in_grid]])
{
    int3 row = rows[gid];
    float sum = 0.0f;
    for (int j = row.y; j < row.z; j += 32)
        sum += data[j] * src[indices[j]];
    dst[row.x] = sum;
}

// The sorted columns of a planar row can cross 65536 only once. The
// fourth row entry gives the first slot whose index needs its high bit.
inline float planar_term(device const ushort *indices, device const float *data,
                         device const float *src, int j, int split)
{
    int column = int(indices[j]) + (j >= split ? 65536 : 0);
    return data[j] * src[column];
}

kernel void planar_sliced(device const int4 *rows, device const ushort *indices,
                          device const float *data, device const float *src,
                          device float *dst, uint gid [[thread_position_in_grid]])
{
    int4 row = rows[gid];
    int j = row.y;
    // Independent sums allow several indirect source loads in flight.
    float4 s(0);
    for (; j <= row.z - 128; j += 128) {
        s.x += planar_term(indices, data, src, j, row.w);
        s.y += planar_term(indices, data, src, j + 32, row.w);
        s.z += planar_term(indices, data, src, j + 64, row.w);
        s.w += planar_term(indices, data, src, j + 96, row.w);
    }
    for (; j < row.z; j += 32)
        s.x += planar_term(indices, data, src, j, row.w);
    dst[row.x] = (s.x + s.y) + (s.z + s.w);
}

// On a nonmatching interface, many tetrahedra may return current to a
// single Yee edge. Share those long rows across a SIMD group.
kernel void csr_long(device const int *indptr, device const int *indices, device const float *data,
                     device const float *src, device float *dst, device const float *bias,
                     constant int &use_bias, uint gid [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]])
{
    uint row = gid / width;
    float sum = 0.0f;
    for (uint j = indptr[row] + lane; j < uint(indptr[row + 1]); j += width)
        sum += data[j] * src[indices[j]];
    sum = simd_sum(sum);
    if (lane == 0) dst[row] = use_bias ? bias[row] + sum : sum;
}

kernel void add_edge_impulse(device float *edges, device const float *impulse,
                             uint gid [[thread_position_in_grid]])
{
    edges[gid] += impulse[gid];
}

kernel void yee_transfer(constant ulong &size, device const ulong *ids,
                         device float *x, device float *y, device float *z,
                         device float *values, constant int &store,
                         uint gid [[thread_position_in_grid]])
{
    // Component-major indices can exceed 32 bits. Two comparisons avoid
    // 64-bit division in the gather and scatter paths.
    ulong offset = ids[gid];
    device float *field = x;
    if (offset >= 2 * size) {
        offset -= 2 * size;
        field = z;
    } else if (offset >= size) {
        offset -= size;
        field = y;
    }
    if (store) field[offset] = values[gid];
    else values[gid] = field[offset];
}

kernel void native_port_record(device const float *values, device float *history,
                               constant ulong &offset, uint gid [[thread_position_in_grid]])
{
    history[offset + gid] = values[gid];
}

// The centered planar operator reads only the opposite field. Update the
// selected rows in place without materializing a full-size rate vector.
kernel void planar_shear(device const packed_int3 *rows, device const int *indices,
                         device const float *weights, device const float2 *loss,
                         device float *state, constant float &dt,
                         uint i [[thread_position_in_grid]])
{
    int3 row = rows[i];
    float rate = 0.0f;
    for (int j = row.y; j < row.z; j += 32)
        rate += weights[j] * state[indices[j]];
    float field = state[row.x];
    float2 k = loss[i];
    state[row.x] = field + dt * ((rate + k.x * field) * k.y);
}
