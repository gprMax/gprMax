// Five-stage Carpenter–Kennedy RK and multirate third-order Adams–Bashforth.
// The RK residual and the two AB histories live on the same device as the fields.
#include <metal_stdlib>
using namespace metal;

// A peer requests each trace component once. Scatter writes only ghost rows.
kernel void mpi_gather(device const int *ids, device const float *fields, device float *send,
                       uint i [[thread_position_in_grid]])
{
    send[i] = fields[ids[i]];
}

kernel void mpi_scatter(device const int *ids, device const float *received, device float *fields,
                        uint i [[thread_position_in_grid]])
{
    fields[ids[i]] = received[i];
}

kernel void rk_stage(device float *state, device float *residual, device const float *rhs,
                     constant float &a, constant float &b, constant float &dt,
                     uint i [[thread_position_in_grid]])
{
    float r = fma(a, residual[i], dt * rhs[i]);
    residual[i] = r;
    state[i] = fma(b, r, state[i]);
}

// Integrate the quadratic through the three donor samples over one receiver
// interval. The ratio-one case also applies to all local material histories.
inline float ab_predict(float u, float previous, float older, int ratio, int phase)
{
    if (ratio == 1)
        return (23 * u - 16 * previous + 5 * older) * (1.0f / 12);
    float t = (phase + 0.5f) / ratio;
    float t2 = (phase * (phase + 1) + 1.0f / 3) / (ratio * ratio);
    return u + t * (u - previous) + 0.5f * (t2 + t) * (u - 2 * previous + older);
}

// RK startup shares the AB operator. The first stage already computes
// exactly the rate needed for each tier's next history entry.
kernel void planar_start(device const int *ids, device float *state, device const float *rhs,
                         device float *previous, device float *older, device float *residual,
                         constant int &save, constant float &a, constant float &b,
                         constant float &dt, uint i [[thread_position_in_grid]])
{
    if (save) {
        older[i] = previous[i];
        previous[i] = rhs[i];
    }
    float r = fma(a, residual[i], dt * rhs[i]);
    residual[i] = r;
    state[ids[i]] = fma(b, r, state[ids[i]]);
}

kernel void planar_ab(device const int *ids, device float *state, device const float *rhs,
                      device float *previous, device float *older, constant int &stride,
                      constant int &phase, constant float &dt, uint i [[thread_position_in_grid]])
{
    state[ids[i]] += dt * ab_predict(rhs[i], previous[i], older[i], stride, phase);
    if (phase == stride - 1) {
        older[i] = previous[i];
        previous[i] = rhs[i];
    }
}

kernel void ab_mean(device const int *ids, device const float *state,
                    device const float *past1, device const float *past2, device float *mean,
                    constant int &ratio, constant int &phase, uint i [[thread_position_in_grid]])
{
    int j = ids[i];
    mean[j] = ab_predict(state[j], past1[j], past2[j], ratio, phase);
}

kernel void ab_advance(device const int *ids, device float *state, device float *past1,
                       device float *past2, device const float *rhs, constant float &dt,
                       uint i [[thread_position_in_grid]])
{
    int j = ids[i];
    past2[j] = past1[j];
    past1[j] = state[j];
    // RK startup saves each tier at the beginning of its own interval.
    if (dt != 0) state[j] = fma(dt, rhs[j], state[j]);
}

// Complete elements always advance at their own rate. Resolve the index once
// per vector, leaving only the shared inter-tier traces on the scalar path.
inline int ab_vector(device const int *elements, int width, uint i)
{
    return width * elements[i / width] + i % width;
}

kernel void tier_mean(device const int *elements, constant int &width,
                      device const packed_float3 *state,
                      device const packed_float3 *past1, device const packed_float3 *past2,
                      device packed_float3 *mean, uint i [[thread_position_in_grid]])
{
    int j = ab_vector(elements, width, i);
    float3 u = state[j], v = past1[j], w = past2[j];
    mean[j] = packed_float3((23 * u - 16 * v + 5 * w) * (1.0f / 12));
}

kernel void tier_step(device const int *elements, constant int &width,
                      device packed_float3 *state,
                      device packed_float3 *past1, device packed_float3 *past2,
                      device const packed_float3 *rhs, constant float &dt,
                      uint i [[thread_position_in_grid]])
{
    int j = ab_vector(elements, width, i);
    float3 u = state[j];
    past2[j] = past1[j];
    past1[j] = packed_float3(u);
    if (dt != 0) state[j] = packed_float3(fma(float3(dt), float3(rhs[j]), u));
}

// An expanded cell has np nodes and either three (planar) or six fields.
// One group per cell ensures all reads of the unprojected RHS finish
// before the first write. A mapped mass gives each cell its own R.
kernel void hp_project(constant int &n, constant int &m, constant int &width,
                       constant int &mapped, device const int *cells,
                       device const float *up, device const float *down, device float *rhs,
                       uint lane [[thread_index_in_threadgroup]],
                       uint group [[threadgroup_position_in_grid]])
{
    threadgroup float reduced[6 * np];
    int component = lane % width, node = lane / width;
    int base = cells[group] * n * width;
    if (node < m) {
        device const float *row = down + (mapped * group * m + node) * n;
        float v = 0;
        for (int j = 0; j < n; ++j) v += row[j] * rhs[base + j * width + component];
        reduced[lane] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = 0;
    for (int j = 0; j < m; ++j) value += up[node * m + j] * reduced[j * width + component];
    rhs[base + lane] = value;
}

// Curved cells and common-grid observers keep expanded fields. Store RK
// residuals and AB endpoint histories in the native space of each cell.
// rules = (packed node offset, node count, start of B, start of R).
kernel void hp_update(constant int &n, device const int4 *rules, device const float *table,
                      device float *state, device const int *cells, device const float *rhs,
                      device float *first, device float *second, constant int &ab,
                      constant float &a, constant float &b, constant float &dt,
                      uint lane [[thread_index_in_threadgroup]],
                      uint group [[threadgroup_position_in_grid]])
{
    int cell = ab ? cells[group] : int(group);
    int4 rule = rules[cell];
    int node = lane / 6, component = lane % 6;
    int base = cell * n * 6, i = rule.x * 6 + lane;
    if (rule.y == n) {
        int j = base + lane;
        if (ab) {
            second[i] = first[i];
            first[i] = state[j];
            if (dt != 0) state[j] += dt * rhs[j];
        } else {
            first[i] = a * first[i] + dt * rhs[j];
            state[j] += b * first[i];
        }
        return;
    }
    threadgroup float delta[6 * np];
    if (node < rule.y) {
        device const float *row = table + rule.w + node * n;
        float rate = 0, value = 0;
        for (int j = 0; j < n; ++j) {
            int p = base + 6 * j + component;
            if (dt != 0) rate += row[j] * rhs[p];
            if (ab) value += row[j] * state[p];
        }
        if (ab) {
            second[i] = first[i];
            first[i] = value;
            delta[lane] = dt * rate;
        } else {
            first[i] = a * first[i] + dt * rate;
            delta[lane] = b * first[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (dt == 0) return;  // RK startup only saves the AB endpoints.
    device const float *row = table + rule.z + node * rule.y;
    float change = 0;
    for (int j = 0; j < rule.y; ++j) change += row[j] * delta[6 * j + component];
    state[base + lane] += change;
}

// Expand only the requested donor trace or whole cells on the due tier.
kernel void hp_predict(constant int &n, device const int4 *rules, device const float *table,
                       device const float *state, device const float *first,
                       device const float *second, device float *mean, device const int *ids,
                       constant int &cells, constant int &ratio, constant int &phase,
                       uint t [[thread_position_in_grid]])
{
    int width = 6 * n;
    int i = cells ? ids[t / width] * width + t % width : ids[t];
    int4 rule = rules[i / width];
    int base = 6 * rule.x;
    float u = 0, v = 0;
    if (rule.y == n) {
        int j = base + i % width;
        u = first[j];
        v = second[j];
    } else {
        device const float *row = table + rule.z + (i % width / 6) * rule.y;
        for (int j = 0; j < rule.y; ++j) {
            int k = base + 6 * j + i % 6;
            u += row[j] * first[k];
            v += row[j] * second[k];
        }
    }
    mean[i] = ab_predict(state[i], u, v, ratio, phase);
}

kernel void ab_register(device const int *ids, device float *mean, device float *saved,
                        constant int &ratio, constant int &phase, uint i [[thread_position_in_grid]])
{
    int j = ids[i];
    if (phase == ratio) mean[j] = saved[i] / ratio;
    else if (phase == 0) saved[i] = mean[j];
    else saved[i] += mean[j];
}

kernel void verlet_restrict(constant int &width, device const int *elements, device const float *state,
                            device float *restricted, uint i [[thread_position_in_grid]])
{
    int j = elements[i / width] * width + i % width;
    restricted[j] = state[j];
}

// Each pole contributes a pair of real histories (polarization and its
// scaled derivative). Read both components before advancing either of them.
inline float2 pole_rate(device const float *c, float e, float p, float u)
{
    return float2(c[0] * e + c[1] * p + c[2] * u,
                  c[3] * e + c[4] * p + c[5] * u);
}

kernel void bulk_rk(constant int &n, constant int &poles, device const int *ids,
                    device const float *k, device const float *state, device float *rhs,
                    device float *aux, device float *res, constant float &a,
                    constant float &b, constant float &dt, uint i [[thread_position_in_grid]])
{
    int j = ids[i];
    float e = state[j], rate = k[0] * rhs[j] + k[1] * e;
    for (int m = 0; m < poles; ++m) {
        int l = 2 * m * n + i;
        float2 delta = pole_rate(k + 2 + 6 * m, e, aux[l], aux[l + n]);
        rate -= delta.x;
        float2 r = a * float2(res[l], res[l + n]) + dt * delta;
        res[l] = r.x;
        res[l + n] = r.y;
        aux[l] += b * r.x;
        aux[l + n] += b * r.y;
    }
    rhs[j] = rate;
}

kernel void bulk_ab(constant int &n, constant int &poles, device const int *ids,
                    device const float *k, device const float *mean, device float *rhs,
                    device float *aux, device float *past1, device float *past2,
                    constant float &dt, uint i [[thread_position_in_grid]])
{
    int j = ids[i];
    float e = mean[j], rate = k[0] * rhs[j] + k[1] * e;
    for (int m = 0; m < poles; ++m) {
        int l = 2 * m * n + i, h = l + n;
        float p = ab_predict(aux[l], past1[l], past2[l], 1, 0);
        float u = ab_predict(aux[h], past1[h], past2[h], 1, 0);
        float2 delta = pole_rate(k + 2 + 6 * m, e, p, u);
        rate -= delta.x;
        past2[l] = past1[l];
        past2[h] = past1[h];
        past1[l] = aux[l];
        past1[h] = aux[h];
        aux[l] += dt * delta.x;
        aux[h] += dt * delta.y;
    }
    rhs[j] = rate;
}
