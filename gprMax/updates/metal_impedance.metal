// Sparse FDTD tangential fields and their local constitutive histories.
#include <metal_stdlib>
using namespace metal;

// Match impedance_packing._stencil_dtype(float32), including signed offsets
// to samples in a virtual guide's upper padding layer.
struct Stencil {
    long h_offset[4];
    int h_component[4], component, h_count;
    int order[2], coefficient[2], poles, frozen;
    int start, size, start_y, start_p, start_delta, start_pml;
    float h_weight[4], g_over_z[2], inv_z[2], runtime[2], pml_scale;
};
static_assert(sizeof(Stencil) == STENCIL_BYTES, "Incompatible impedance stencil layout");

inline device float *electric(int c, device float *x, device float *y, device float *z)
{
    return c == 0 ? x : (c == 1 ? y : z);
}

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
    device float *e = electric(s.component, ex, ey, ez) + pos;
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
    float circulation = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < s.h_count) {
            int c = s.h_component[j];
            device const float *h = c == 0 ? hx : (c == 1 ? hy : hz);
            circulation += s.h_weight[j] * h[long(pos) + s.h_offset[j]];
        }
    }
    float rhs = s.runtime[0] * previous + circulation;
#if FOSTER_PORTS
    float history[FOSTER_PORTS] = {};
    int state = s.start_y + lane;
    #pragma unroll
    for (int port = 0; port < FOSTER_PORTS; ++port) {
        for (int j = 0; j < s.order[port]; ++j)
            history[port] += y[state + j * s.size];
        rhs -= s.g_over_z[port] * history[port];
        state += s.order[port] * s.size;
    }
#endif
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
