// DGTD absorbing layers and implicit impedance walls. The host supplies
// np, the number of volume nodes in a tetrahedron of the chosen degree.
#include <metal_stdlib>
using namespace metal;

// The receiving node is the contiguous index of each uploaded matrix.
inline float pml_product(device const float *matrix, int node, threadgroup const float *v)
{
    float sum = 0.0f;
    for (int j = 0; j < np; ++j) sum += matrix[j * np + node] * v[j];
    return sum;
}

// One group per active cell. Each thread owns the v,w history pair of one
// field component at one node. Only v couples different nodes of the cell.
kernel void native_pml(constant int &nodes, device const int *cells, device const int *start_nodes,
                       device const float2 *loss, device const int *offsets,
                       device const float *matrices, device const float *state,
                       device float *rhs, device float *q, device float *past, device float *older,
                       constant int &ab, constant float &a, constant float &b, constant float &dt,
                       uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]])
{
    threadgroup float v[6 * np];
    int k = cells[group], component = lane / np, node = lane % np, axis = component % 3;
    int width = 6 * nodes, index = node * 6 + component;
    int j = 6 * start_nodes[k] + index;
    int p = 2 * width * k + index, w = p + width;
    float2 initial(q[p], q[w]), mean = initial;
    if (ab) {
        mean = (23 * initial - 16 * float2(past[p], past[w]) + 5 * float2(older[p], older[w])) / 12;
    }
    v[lane] = mean.x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // v' = r - (D_j+D_k)v - w, w' = D_jk v. Preserve the separate
    // constitutive loss when replacing the unstretched curl r in the RHS.
    device const int *d = offsets + 6 * k;
    threadgroup const float *values = v + np * component;
    float gamma = loss[k][component / 3] * state[j];
    float2 rate(rhs[j] + gamma - mean.y, 0.0f);
    float axial = 0.0f;
    for (int c = 0; c < 3; ++c) {
        if (d[c] < 0) continue;
        float term = pml_product(matrices + d[c], node, values);
        if (c == axis) axial = term;
        else rate.x -= term;
    }
    if (d[axis + 3] >= 0)
        rate.y = pml_product(matrices + d[axis + 3], node, values);
    rhs[j] = rate.x + axial - gamma;
    if (ab) {
        older[p] = past[p];
        older[w] = past[w];
        past[p] = initial.x;
        past[w] = initial.y;
        q[p] = initial.x + dt * rate.x;
        q[w] = initial.y + dt * rate.y;
    } else if (dt != 0.0f) {
        // For RK, past is the residual. A zero-duration observation must
        // leave both the residual and the endpoint untouched.
        float2 residual = a * float2(past[p], past[w]) + dt * rate;
        past[p] = residual.x;
        past[w] = residual.y;
        q[p] = initial.x + b * residual.x;
        q[w] = initial.y + b * residual.y;
    }
}

// Modal-port backing has only one stretch direction. Staging all 3*np
// midpoint inputs lets each thread overwrite its own rate after the barrier.
kernel void native_verlet_pml(constant int &axis, device const int *elements,
                              device const float2 *loss, device const float *damping,
                              device const float *state, device float *rhs, device float *q,
                              constant int &magnetic, device const float *transverse,
                              constant float &half_step, constant float &step,
                              uint k [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]])
{
    threadgroup float input[3 * np];
    int c = lane / np, node = lane % np, component = 3 * magnetic + c;
    int j = 6 * (np * elements[k] + node) + component;
    int p = np * (6 * k + component) + node;
    float r = rhs[j] + loss[k][magnetic] * state[j];
    input[lane] = q[p] + half_step * r;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *matrix = (c == axis ? damping : transverse) + np * np * k;
    float y = pml_product(matrix, node, input + np * c);
    rhs[j] += c == axis ? y : -y;
    if (step != 0.0f) q[p] += step * (c == axis ? r : r - y);
}

// Restore the field after the upwind midpoint prediction, undoing the
// predictor's extra Ohmic loss before the local material solve.
kernel void verlet_backing(device const int *elements, device const float2 *loss,
                           device packed_float3 *state, device packed_float3 *rhs,
                           device packed_float3 *saved, constant int &magnetic,
                           constant float &step, uint gid [[thread_position_in_grid]])
{
    int k = gid / np, j = 2 * (np * elements[k] + gid % np) + magnetic;
    float3 field = state[j];
    if (step != 0.0f) {
        saved[gid] = packed_float3(field);
        state[j] = packed_float3(field + step * float3(rhs[j]));
    } else {
        rhs[j] = packed_float3(float3(rhs[j]) + loss[k][magnetic] * (field - float3(saved[gid])));
        state[j] = saved[gid];
    }
}

// One independent tangential component per row. Include L*x/Z0 in the
// trial current and commit F*x + G*q only after the implicit wall solve.
kernel void verlet_wall(device const packed_int3 *rows, device const float *maps,
                        device float *current, device float *state, device float *scratch,
                        constant int &commit, uint gid [[thread_position_in_grid]])
{
    int3 row = rows[gid];
    device const float *law = maps + row.y;
    int n = int(law[0]);
    device float *history = state + row.z;
    if (!commit) {
        float value = current[row.x];
        for (int i = 0; i < n; ++i) value += law[1 + i] * history[i];
        current[row.x] = value;
        return;
    }
    device const float *g = law + 1 + n, *f = g + n;
    for (int i = 0; i < n; ++i) {
        float value = g[i] * current[row.x];
        for (int j = 0; j < n; ++j) value += f[i * n + j] * history[j];
        scratch[row.z + i] = value;
    }
    for (int i = 0; i < n; ++i) history[i] = scratch[row.z + i];
}

// The condensed wall system produces one increment per distinct H component.
kernel void add_indexed(device const int *indices, device const float *values,
                        device float *dst, uint gid [[thread_position_in_grid]])
{
    dst[indices[gid]] += values[gid];
}
