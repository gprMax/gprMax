// IEEE binary64 DG/Yee Verlet updates on shared Metal buffers.
#include "soft64.h"

kernel void verlet_stage64(device ulong *state, device const ulong *rhs,
                           constant int &volume_size, constant int &magnetic,
                           constant ulong &step, uint i [[thread_position_in_grid]])
{
    // Only E steps advance the shared Yee edges after the volume entries.
    // Planar shears preselect the active rows and set volume_size to zero.
    if (magnetic == (i < volume_size && i % 6 >= 3))
        state[i] = add64(state[i], mul64(step, rhs[i]));
}

kernel void edge_impulse64(device ulong *edges, device const ulong *impulse,
                           uint i [[thread_position_in_grid]])
{
    edges[i] = add64(edges[i], impulse[i]);
}

kernel void verlet_restrict64(constant int &width, device const int *cells,
                              device const ulong *state, device ulong *restricted,
                              uint i [[thread_position_in_grid]])
{
    int j = width * cells[i / width] + i % width;
    restricted[j] = state[j];
}

kernel void verlet_indexed64(device const int *cells, device ulong *state,
                             device const ulong *rhs, constant int &offset,
                             constant ulong &step, uint i [[thread_position_in_grid]])
{
    int node = i / 3;
    int j = 6 * (np * cells[node / np] + node % np) + offset + i % 3;
    state[j] = add64(state[j], mul64(step, rhs[j]));
}

kernel void verlet_backing64(device const int *cells, device const ulong *loss,
                             device ulong *state, device ulong *rhs, device ulong *saved,
                             constant int &magnetic, constant ulong &step,
                             uint i [[thread_position_in_grid]])
{
    int k = i / (3 * np);
    int j = 6 * (np * cells[k] + (i / 3) % np) + 3 * magnetic + i % 3;
    if (step << 1) {
        saved[i] = state[j];
        state[j] = add64(state[j], mul64(step, rhs[j]));
    } else {
        // Restore the endpoint after a trial midpoint solve. Subtract
        // the predictor's extra material damping from the corrected rate.
        ulong correction = mul64(loss[2 * k + magnetic], sub64(state[j], saved[i]));
        rhs[j] = add64(rhs[j], correction);
        state[j] = saved[i];
    }
}
