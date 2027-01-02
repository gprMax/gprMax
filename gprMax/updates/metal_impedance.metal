// Sparse FDTD tangential fields and their local constitutive histories.
#include <metal_stdlib>
using namespace metal;

// Match impedance_packing._stencil_dtype(float32), including signed offsets
// to samples in a virtual guide's upper padding layer.
struct Stencil {
    long h_offset[H_TERMS];
    int h_component[H_TERMS], component, h_count;
    int order[2], coefficient[2], poles, frozen;
    int start, size, start_y, start_p, start_delta, start_pml;
#if SPLIT
    int start_split;
#endif
    float h_weight[H_TERMS], g_over_z[2], inv_z[2], runtime[2], pml_scale;
};
static_assert(sizeof(Stencil) == STENCIL_BYTES, "Incompatible impedance stencil layout");

inline device float *electric(int c, device float *x, device float *y, device float *z)
{
    return c == 0 ? x : (c == 1 ? y : z);
}

#if SPLIT
// Opposing terms on the cut face can almost cancel. Accumulate the
// product and addition residuals before rounding the result to float.
using Sum = float2;
inline void add_product(thread Sum &sum, float a, float b)
{
    float product = a * b;
    float next = sum.x + product;
    float high = next - sum.x;
    sum.y += ((sum.x - (next - high)) + (product - high)) + fma(a, b, -product);
    sum.x = next;
}
inline float rounded(Sum sum) { return sum.x + sum.y; }
inline void subtract_history(thread Sum &sum, float scale, Sum history)
{
    add_product(sum, -scale, history.x);
    add_product(sum, -scale, history.y);
}
#else
using Sum = float;
inline void add_product(thread Sum &sum, float a, float b) { sum += a * b; }
inline float rounded(Sum sum) { return sum; }
inline void subtract_history(thread Sum &sum, float scale, Sum history) { sum -= scale * history; }
#endif

#if SPLIT
// Each magnetic target is owned by one thread, even at a multi-sheet edge.
kernel void split_magnetic(device const ulong *targets, device const float *factors,
                           device const ulong *sources, device const float *weights,
                           device const float *extra_e, device float *extra_h,
                           device const float *ex, device const float *ey, device const float *ez,
                           device float *hx, device float *hy, device float *hz,
                           uint i [[thread_position_in_grid]])
{
    const ulong stride = FIELD_STRIDE;
    const ulong t = targets[i];
    device float *h = t < stride ? hx + t :
                      t < 2 * stride ? hy + (t - stride) :
                      t < 3 * stride ? hz + (t - 2 * stride) : extra_h + (t - 3 * stride);
    Sum value(0);
    add_product(value, factors[i], *h);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const ulong k = 8ul * i + j;
        if (weights[k] == 0) continue;
        const ulong e = sources[k];
        float sample = e < stride ? ex[e] :
                       e < 2 * stride ? ey[e - stride] :
                       e < 3 * stride ? ez[e - 2 * stride] : extra_e[e - 3 * stride];
        add_product(value, weights[k], sample);
    }
    *h = rounded(value);
}

// Dense Ex..Hz blocks followed by the independent E and H side samples.
kernel void sample_split_fields(constant ulong &base, constant ulong &first_extra_h,
                                device const ulong *sources, device float *values,
                                device const float *ex, device const float *ey, device const float *ez,
                                device const float *hx, device const float *hy, device const float *hz,
                                device const float *extra_e, device const float *extra_h,
                                uint i [[thread_position_in_grid]])
{
    const ulong stride = FIELD_STRIDE;
    const ulong p = sources[i];
    values[base + i] = p < stride ? ex[p] :
                       p < 2 * stride ? ey[p - stride] :
                       p < 3 * stride ? ez[p - 2 * stride] :
                       p < 4 * stride ? hx[p - 3 * stride] :
                       p < 5 * stride ? hy[p - 4 * stride] :
                       p < 6 * stride ? hz[p - 5 * stride] :
                       p < first_extra_h ? extra_e[p - 6 * stride] : extra_h[p - first_extra_h];
}
#endif

#if PML_EDGES
kernel void save_pml(device const int2 *edges, device const CELL_INDEX *cell,
                     device float *old, device float *ex, device float *ey,
                     device float *ez, uint i [[thread_position_in_grid]])
{
    int2 edge = edges[i];
    device float *e = electric(edge.y, ex, ey, ez) + cell[edge.x];
    old[i] = *e;
    *e = 0;
}
#endif

kernel void advance(device const int2 *schedule, device const Stencil *table,
                    device const CELL_INDEX *cell,
#if FOSTER_PORTS
                    device const float2 *fq, device float *y,
#endif
#if BULK_POLES
                    device const float2 *pole, device float2 *polarization,
#endif
#if PML_EDGES
                    device const float *old,
#endif
#if DRIVEN_EDGES
                    device float *delta_e,
#endif
#if SPLIT
                    device const int *traces, device float *extra_e, device const float *extra_h,
#endif
                    device float *ex, device float *ey, device float *ez,
                    device const float *hx, device const float *hy, device const float *hz,
                    uint i [[thread_position_in_grid]])
{
    // A schedule entry covers 32 edges with one stencil. No padded states
    // are allocated for the final, possibly incomplete group of a run.
    int2 task = schedule[i >> 5];
    device const Stencil &s = table[task.x];
    int lane = task.y + int(i & 31);
    if (lane >= s.size) return;
    CELL_INDEX pos = cell[s.start + lane];
#if SPLIT
    const ulong trace = 6ul * (s.start_split + lane);
    device float *e = s.component == 3 ? extra_e + traces[trace] : electric(s.component, ex, ey, ez) + pos;
#else
    device float *e = electric(s.component, ex, ey, ez) + pos;
#endif
    float previous = *e, delta = 0;
#if DRIVEN_EDGES
    if (s.start_delta >= 0) {
        int slot = s.start_delta + lane;
        delta = delta_e[slot];
        delta_e[slot] = 0;
    }
#endif
#if PML_EDGES
    if (s.pml_scale != 0) {
        // The native electric PML wrote its additive correction into E.
        delta += previous * s.pml_scale * s.runtime[1];
        previous = old[s.start_pml + lane];
    }
#endif
#if FROZEN_EDGES
    if (s.frozen) {
        *e = previous;
        return;
    }
#endif
    Sum circulation(0);
    #pragma unroll
    for (int j = 0; j < H_TERMS; ++j) {
        if (j < s.h_count) {
            int c = s.h_component[j];
#if SPLIT
            if (c == 3) {
                add_product(circulation, s.h_weight[j], extra_h[traces[trace + j + 1]]);
                continue;
            }
#endif
            device const float *h = c == 0 ? hx : (c == 1 ? hy : hz);
            add_product(circulation, s.h_weight[j], h[long(pos) + s.h_offset[j]]);
        }
    }
    add_product(circulation, s.runtime[0], previous);
#if FOSTER_PORTS
    float history[FOSTER_PORTS] = {};
    int state = s.start_y + lane;
    #pragma unroll
    for (int port = 0; port < FOSTER_PORTS; ++port) {
        Sum accum(0);
        for (int j = 0; j < s.order[port]; ++j)
            add_product(accum, 1, y[state + j * s.size]);
        history[port] = rounded(accum);
        subtract_history(circulation, s.g_over_z[port], accum);
        state += s.order[port] * s.size;
    }
#endif
    float rhs = rounded(circulation);
#if BULK_POLES
    for (int j = 0; j < s.poles; ++j) {
        int k = s.start_p + lane + j * s.size;
        float2 a = pole[2ul * BULK_POLES + k], p = polarization[k];
        rhs -= a.x * p.x - a.y * p.y;
    }
#endif
    float next = rhs * s.runtime[1] + delta;
    *e = next;
#if BULK_POLES
    for (int j = 0; j < s.poles; ++j) {
        int k = s.start_p + lane + j * s.size;
        float2 a = pole[k], p = polarization[k];
        float2 product = float2(a.x * p.x - a.y * p.y, a.y * p.x + a.x * p.y);
        polarization[k] = product + pole[ulong(BULK_POLES) + k] * (previous - next);
    }
#endif
#if FOSTER_PORTS
    float midpoint = 0.5f * (previous + next);
    state = s.start_y + lane;
    #pragma unroll
    for (int port = 0; port < FOSTER_PORTS; ++port) {
        float current = (midpoint - history[port]) * s.inv_z[port];
        for (int j = 0; j < s.order[port]; ++j) {
            float2 coeff = fq[s.coefficient[port] + j];
            int k = state + j * s.size;
            y[k] = coeff.x * y[k] + coeff.y * current;
        }
        state += s.order[port] * s.size;
    }
#endif
}
