/* Compiled on demand with maxwell_tile.h and one HP_MAXWELL invocation per
 * active degree. Each specialization reads and writes the packed fields.
 * A face link holds the donor cell, its packed offset, its oriented list
 * of native face nodes, and a transfer offset (-1 for equal degrees). */
#define HP_ARGS int count, const int *cells, const int *offsets, const int4 *links, \
    const int *donors, const double *weights, const double *geometry, const double *medium, \
    const int *walls, const double *law, const double *inverse, const int *nodes, \
    const double *diff, const double *lift, const double *state, double *rhs

extern "C++" {
template<int F>
__device__ __forceinline__ void hp_exterior(int j, int4 link, const int *donors,
                                           const double *weights, const double *state,
                                           double *v)
{
    const int *ids = donors + link.z + 1;
    const double2 *base = reinterpret_cast<const double2 *>(state + 6 * link.y);
    if (link.w < 0) {
        // Equal degrees require only the oriented permutation.
        const double2 *u = base + 3 * ids[j];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const double2 pair = u[c];
            v[2*c] = pair.x;
            v[2*c+1] = pair.y;
        }
    } else {
        const int size = donors[link.z];
        const double *map = weights + link.w + j;
#pragma unroll
        for (int c = 0; c < 6; ++c) v[c] = 0;
        for (int i = 0; i < size; ++i) {
            const double a = map[i * F];
            const double2 *u = base + 3 * ids[i];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const double2 pair = u[c];
                v[2*c]   += a * pair.x;
                v[2*c+1] += a * pair.y;
            }
        }
    }
}

template<int N, int F, int T>
__device__ __forceinline__ void hp_apply(HP_ARGS)
{
    constexpr int cells_per_block = T == 32 ? 4 : 1;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;  // Only complete warps (or blocks) can return.
    const int lane = threadIdx.x % T, slot = threadIdx.x / T;
    const int k = cells[tid / T], start = 6 * offsets[k];
    const double *metric = inverse + 9 * k, *mat = medium + 5 * k;
    __shared__ double fields[cells_per_block][6 * N];
    __shared__ double fluxes[cells_per_block][24 * F];
    double *u = fields[slot], *flux = fluxes[slot];
    for (int d = lane; d < 6 * N; d += T)
        u[d] = state[start + d];
    if (T == 32) __syncwarp(); else __syncthreads();

    for (int q = lane; q < 4 * F; q += T) {
        const int face = 4 * k + q / F, j = q % F;
        const int4 link = links[face];
        double v[6] = {0};
        if (link.x >= 0) hp_exterior<F>(j, link, donors, weights, state, v);
        const double *own = u + 6 * nodes[q], *n = geometry + 4 * face;
        const bool centered = walls[face] < 0;
        double de[3], dh[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            de[c] = v[c] - own[c];
            dh[c] = own[3+c] - v[3+c];
        }
        dg_tiled_flux(de, dh, n, law + 2 * face, mat[4], centered, flux + 6 * q);
    }
    dg_tiled_volume<N, F, T, cells_per_block>(
        lane, slot, metric, mat, diff, lift, u, flux, rhs + start);
}
}

#define HP_MAXWELL(N,F,T) __global__ void hp_maxwell_##N(HP_ARGS) { \
    hp_apply<N,F,T>(count, cells, offsets, links, donors, weights, geometry, medium, \
                    walls, law, inverse, nodes, diff, lift, state, rhs); \
}
