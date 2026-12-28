/* Shared by the uniform and compact CUDA Maxwell operators. */
extern "C++" {
// Equispaced P2 nodes are the barycentric pairs 00,01,...,33.
__device__ __constant__ int dg_p2_ends[10][2] = {{0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 1},
                                                 {1, 2}, {1, 3}, {2, 2}, {2, 3}, {3, 3}};
__device__ __constant__ int dg_tri_vertex[3] = {0, 3, 5}, dg_tri_opposite_edge[3] = {4, 2, 1};
__device__ __constant__ double2 dg_p2_lift_pair[4] = {{0, 0}, {10, -4}, {-2, 5}, {-1.5, 9}};

__device__ __forceinline__ int dg_p2_node(int a, int b)
{
    const int lo = min(a, b);
    return (lo * (7 - lo)) / 2 + max(a, b);
}

__device__ __forceinline__ double dg_nodal_curl(const double *grad, int node, int c)
{
    const int offset = 6 * node + (c < 3 ? 3 : 0);
    return grad[2 * (offset + (c + 2) % 3) + 1] - grad[2 * (offset + (c + 1) % 3)];
}

__device__ __forceinline__ void dg_tiled_flux(const double *de, const double *dh,
    const double *n, const double *weights, double z, bool centered, double *out)
{
    double electric_flux[3];
    const double en = n[0] * de[0] + n[1] * de[1] + n[2] * de[2];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int a = (c + 1) % 3, b = (c + 2) % 3;
        const double electric_jump = weights[0] * (de[c] - n[c] * en);
        const double current_jump = weights[1] * (n[b] * dh[a] - n[a] * dh[b]);
        out[c] = centered ? current_jump : electric_jump + current_jump;
        electric_flux[c] = centered ? electric_jump : out[c];
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int a = (c + 1) % 3, b = (c + 2) % 3;
        out[3 + c] = z * (n[b] * electric_flux[a] - n[a] * electric_flux[b]);
    }
}

// Small cells are batched by warp. Large cells can use a complete block.
template <int N, int F, int Threads, int Slots>
__device__ __forceinline__ void dg_tiled_volume(int lane, int warp, const double *metric,
    const double *mat, const double *diff, const double *lift, const double *u,
    const double *flux, double *rhs)
{
    constexpr int derivative_nodes = N == 10 ? 4 : N;
    __shared__ double gradients[Slots][12 * derivative_nodes], lift_base[Slots][N == 10 ? 96 : 1];
    double *grad = gradients[warp];
    // Differentiate each scalar once in reference space. Its two transverse
    // derivatives suffice for curl; the affine transform is outside the sum.
    for (int d = lane; d < 6 * derivative_nodes; d += Threads) {
        const int i = d / 6, c = d % 6, a = (c + 1) % 3, b = (c + 2) % 3;
        double r = 0, s = 0, t = 0;
        if (N == 10) {
            // The curl of a quadratic is affine. At vertex i the derivative
            // of its nodal interpolant w.r.t. barycentric coordinate j is
            // 4*u_ij-u_jj. Subtract the lambda_0 derivative for r,s,t.
            const double base = 4 * u[6 * dg_p2_node(i, 0) + c] - u[c];
            r = 4 * u[6 * dg_p2_node(i, 1) + c] - u[6 * 4 + c] - base;
            s = 4 * u[6 * dg_p2_node(i, 2) + c] - u[6 * 7 + c] - base;
            t = 4 * u[6 * dg_p2_node(i, 3) + c] - u[6 * 9 + c] - base;
        } else if (N == 4) {
            r = u[6 + c] - u[c];
            s = u[12 + c] - u[c];
            t = u[18 + c] - u[c];
        } else {
#pragma unroll (Threads == 32 ? N : 4)
            for (int j = 0; j < N; ++j) {
                const double value = u[6 * j + c];
                r += diff[j * N + i] * value;
                s += diff[(N + j) * N + i] * value;
                t += diff[(2 * N + j) * N + i] * value;
            }
        }
        grad[2 * d] = metric[a] * r + metric[3 + a] * s + metric[6 + a] * t;
        grad[2 * d + 1] = metric[b] * r + metric[3 + b] * s + metric[6 + b] * t;
    }
    if (Threads == 32) __syncwarp(); else __syncthreads();
    if (N == 10) {
        // The P2 lift on a face depends only on the vertex sum, the edge
        // midpoint sum, and one opposite vertex/edge pair. Form the four
        // common terms once per face and field component.
        if (lane < 24) {
            const int face = lane / 6, c = lane % 6;
            const double *v = flux + 36 * face + c;
            const double vertices = v[0] + v[18] + v[30], edges = v[6] + v[12] + v[24];
            double *base = lift_base[warp] + 24 * face + c;
            base[0] = 10 * edges;
            base[6] = 4 * edges - vertices;
            base[12] = 1.25 * vertices - 3.5 * edges;
            base[18] = 0.5 * vertices + 2 * edges;
        }
        __syncwarp();
    }
    for (int d = lane; d < 6 * N; d += Threads) {
        const int i = d / 6, c = d % 6;
        double curl;
        if (N == 10) {
            curl =
                0.5 * (dg_nodal_curl(grad, dg_p2_ends[i][0], c) + dg_nodal_curl(grad, dg_p2_ends[i][1], c));
        } else {
            curl = dg_nodal_curl(grad, i, c);
        }
        double value = c < 3 ? curl : -curl;
        if (N == 10) {
            const int va = dg_p2_ends[i][0], vb = dg_p2_ends[i][1];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int kind = va == vb ? (va == f ? 0 : 1) : (va == f || vb == f ? 2 : 3);
                const int vertex = kind == 0 ? 0 : kind == 3 ? 6 - va - vb - f : va == f ? vb : va;
                const int local = vertex - (vertex > f);
                const double2 weight = dg_p2_lift_pair[kind];
                const double *v = flux + 36 * f + c;
                value += lift_base[warp][24 * f + 6 * kind + c] + weight.x * v[6 * dg_tri_vertex[local]] +
                         weight.y * v[6 * dg_tri_opposite_edge[local]];
            }
        } else {
#pragma unroll (Threads == 32 ? 4 * F : 4)
            for (int q = 0; q < 4 * F; ++q)
                value += lift[q * N + i] * flux[6 * q + c];
        }
        value = mat[c < 3 ? 0 : 1] * value - mat[c < 3 ? 2 : 3] * u[d];
        rhs[d] = value;
    }
}
}
