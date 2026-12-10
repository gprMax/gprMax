/* maxwell.h is prepended by the existing PyCUDA SourceModule compiler. */
__global__ void native_pml(int count, const int *nodes, const double *rates,
    const double *state, double *rhs, double *q, double *residual, double a, double b, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dg_pml(i, nodes, rates, state, rhs, q, residual, a, b, dt);
}

__global__ void native_ab_pml(int count, const int *ids, const int *nodes, const double *rates,
    const double *mean, double *rhs, double *q, double *q1, double *q2, double dt)
{
    int i=blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dg_ab_pml(i, ids, nodes, rates, mean, rhs, q, q1, q2, dt);
}
__global__ void face_rhs(int count, int np, int nf, const int *nodes, const int *plus,
    const double *geometry, const double *medium, const int *wall, const double *law,
    const double *state, const double *yee, double *flux, double *history, double *scratch, int stage)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dg_face(i, np, nf, nodes, plus, geometry, medium, wall, law, state, yee,
                           flux, history, scratch, stage);
}

__global__ void volume_rhs(int count, int np, int nf, const double *diff,
    const double *lift, const double *inverse, const double *medium,
    const double *state, const double *flux, double *rhs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dg_volume(i, np, nf, diff, lift, inverse, medium, state, flux, rhs);
}

__global__ void rk_stage(int count, double *state, double *residual, const double *rhs,
    double a, double b, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        residual[i] = a*residual[i] + dt*rhs[i];
        state[i] += b*residual[i];
    }
}

__global__ void ab_faces(int count, int np, int nf, const int *elements, const int *nodes,
    const int *plus, const double *geometry, const double *medium, const int *walls,
    const double *coeff, const double *mean, const double *yee, double *flux, double *history,
    double *scratch, const double *state, const double *past1, const double *past2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int stride=4*nf, j=elements[i/stride]*stride+i%stride;
    if (walls[3*(j/nf)+1])
        dg_ab_wall(j, np, nf, nodes, geometry, medium, walls, coeff, state, past1, past2, history, scratch);
    dg_face(j, np, nf, nodes, plus, geometry, medium, walls, coeff, mean, yee, flux, history, scratch, 6);
}

__global__ void ab_volume(int count, int np, int nf, const int *elements, const double *diff,
    const double *lift, const double *inverse, const double *medium,
    const double *mean, const double *flux, double *rhs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dg_volume(elements[i/np]*np+i%np, np, nf, diff, lift, inverse, medium, mean, flux, rhs);
}

__global__ void ab_mean(int count, const int *ids, const double *state, const double *past1,
    const double *past2, double *mean, int phase)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int j=ids[i];
        mean[j]=dg_ab_mean(state[j], past1[j], past2[j], phase);
    }
}

__global__ void ab_advance(int count, const int *ids, double *state, double *past1,
    double *past2, const double *rhs, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int j=ids[i];
        past2[j]=past1[j];
        past1[j]=state[j];
        if (dt != 0) state[j]+=dt*rhs[j];
    }
}

__global__ void ab_register(int count, const int *ids, double *mean, double *saved, int combine)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int j=ids[i];
        if (combine) mean[j]=0.5*(saved[i]+mean[j]);
        else saved[i]=mean[j];
    }
}

__global__ void csr(int count, const int *ptr, const int *col, const double *val,
    const double *src, double *dst, const double *bias)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        double sum = bias ? bias[i] : 0;
        for (int j = ptr[i]; j < ptr[i+1]; ++j) sum += val[j]*src[col[j]];
        dst[i] = sum;
    }
}

__global__ void huygens_stage(int count, const int *ids, double *rhs, const double *e0,
    const double *e1, const double *h0, const double *h1, double t)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        rhs[ids[i]] += (1-t)*e0[i] + t*e1[i] + (0.5-t)*h0[i] + (0.5+t)*h1[i];
}

__global__ void yee_transfer(int count, long long stride, const long long *ids,
    YEE_REAL *x, YEE_REAL *y, YEE_REAL *z, double *buffer, int store)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        long long idx = ids[i], c = idx / stride;
        YEE_REAL *field = c == 0 ? x : (c == 1 ? y : z);
        if (store) field[idx % stride] = (YEE_REAL) buffer[i];
        else buffer[i] = (double) field[idx % stride];
    }
}

__global__ void add_edge_impulse(int count, double *edge, const double *impulse)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) edge[i] += impulse[i];
}

// One quadratic form per tetrahedron and Cartesian field component.
__global__ void dg_field_energy(int count, int nodes, const double *mass, const double *weights,
                                double *terms, const double *fields)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double *field = fields + (i / 6) * nodes * 6 + i % 6;
    double value = 0.0;
    for (int a = 0; a < nodes; ++a) {
        double product = 0.0;
        for (int b = 0; b < nodes; ++b)
            product += mass[a * nodes + b] * field[6 * b];
        value += field[6 * a] * product;
    }
    terms[i] = weights[i] * value;
}

/* The lift has one entry per DISTINCT field index, including at a corner
 * shared by several port triangles. No atomic write or full-grid transfer. */
__global__ void native_port_lift(int count, const int *ids, const double *lift,
    double *rhs, const double *feedback, double drive, double gain)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) rhs[ids[i]] += lift[i] * (drive - (feedback ? gain * feedback[0] : 0));
}

__global__ void native_port_record(int count, const double *value, double *history, int offset)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) history[offset+i] = value[i];
}

/* A one-port admittance has one current and a small set of conjugate poles.
 * Eliminate the feed-through capacitance before updating any pole history. */
__global__ void native_network_stage(int count, const double *voltage, const double *free_rate,
    const double *coeff, double *state, double *residual, double *current, int poles,
    double conductance, double capacitance, double beta, double source, double source_rate,
    double a, double b, double h)
{
    if (blockIdx.x || threadIdx.x) return;
    const double u = voltage[0] - source;
    double dynamic = 0;
    for (int k = 0; k < poles; ++k) dynamic += state[2*k];
    current[0] = (conductance*u + dynamic + capacitance*(free_rate[0] - source_rate))
                 / (1 + beta*capacitance);
    if (!h) return;
    for (int k = 0; k < poles; ++k) {
        const double *c = coeff + 4*k;
        const double x = state[2*k], y = state[2*k+1];
        residual[2*k] = a*residual[2*k] + h*(c[0]*x - c[1]*y + c[2]*u);
        residual[2*k+1] = a*residual[2*k+1] + h*(c[0]*y + c[1]*x + c[3]*u);
        state[2*k] += b*residual[2*k];
        state[2*k+1] += b*residual[2*k+1];
    }
}

/* A warp owns one tetrahedron. Face fluxes and reference derivatives only
 * travel between lanes of that warp. No neighboring warp reads an endpoint
 * while it is being updated: all fluxes read immutable interval means. */
#define DG_TILE_ARGS int count, const int *elements, const int *nodes, const int *plus, \
    const double *geometry, const double *weights, const double *medium, const int *walls, \
    const double *coeff, const double *diff, const double *lift, const double *inverse, \
    const double *mean, const double *yee, double *state, double *rhs, double *past1, \
    double *past2, double *next_mean, const int *register_id, double *cross0, double *cross1, \
    double *history, double *scratch, int mode, int stage, double dt, int dynamic_wall
#define DG_TILE_PASS count, elements, nodes, plus, geometry, weights, medium, walls, coeff, \
    diff, lift, inverse, mean, yee, state, rhs, past1, past2, next_mean, register_id, \
    cross0, cross1, history, scratch, mode, stage, dt, dynamic_wall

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

template <int N, int F, bool AB> __device__ __forceinline__ void dg_tile(DG_TILE_ARGS)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count)
        return; // count is a multiple of the warp size
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int k = elements ? elements[tid / 32] : tid / 32;
    constexpr int derivative_nodes = N == 10 ? 4 : N;
    __shared__ double fields[4][6 * N], gradients[4][12 * derivative_nodes], fluxes[4][24 * F];
    __shared__ double lift_base[4][N == 10 ? 96 : 1];
    double *u = fields[warp], *grad = gradients[warp], *flux = fluxes[warp];
    const double *metric = inverse + 9 * k, *mat = medium + 5 * k;
    for (int d = lane; d < 6 * N; d += 32)
        u[d] = mean[6 * N * k + d];
    __syncwarp();

    for (int q = lane; q < 4 * F; q += 32) {
        const int id = 4 * F * k + q, face = id / F, neighbor = plus[id];
        double *out = flux + 6 * q;
        if (neighbor >= 0) {
            // A tagged index addresses a compact trace on the other time tier.
            constexpr int other_tier = 1 << 30;
            const bool external = AB && (neighbor & other_tier);
            const double *external_mean = mode == 2 ? cross1 : cross0;
            const double *v = external ? external_mean + 6 * (neighbor ^ other_tier) : mean + 6 * neighbor;
            const double *own = u + 6 * nodes[q], *n = geometry + 4 * face;
            // A six-double trace starts on a 16-byte boundary.
            const double2 *pair = reinterpret_cast<const double2 *>(v);
            const double2 v01 = pair[0], v23 = pair[1], v45 = pair[2];
            double de[3] = {v01.x - own[0], v01.y - own[1], v23.x - own[2]};
            double dh[3] = {own[3] - v23.y, own[4] - v45.x, own[5] - v45.y}, dq[3];
            const double en = n[0] * de[0] + n[1] * de[1] + n[2] * de[2];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int a = (c + 1) % 3, b = (c + 2) % 3;
                dq[c] = weights[2 * face] * (de[c] - n[c] * en) +
                        weights[2 * face + 1] * (n[b] * dh[a] - n[a] * dh[b]);
                out[c] = dq[c];
            }
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int a = (c + 1) % 3, b = (c + 2) % 3;
                out[3 + c] = mat[4] * (n[b] * dq[a] - n[a] * dq[b]);
            }
        } else {
            if (AB && dynamic_wall && walls[3 * face + 1])
                dg_ab_wall(id, N, F, nodes, geometry, medium, walls, coeff, state, past1, past2, history,
                           scratch);
            dg_face_flux(id, N, F, nodes, plus, geometry, medium, walls, coeff, mean, yee, out, history,
                         scratch, AB ? 6 : stage);
        }
    }
    // Differentiate each scalar once in reference space. Its two transverse
    // derivatives suffice for curl; the affine transform is outside the sum.
    for (int d = lane; d < 6 * derivative_nodes; d += 32) {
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
        } else {
#pragma unroll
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
    __syncwarp();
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
    for (int d = lane; d < 6 * N; d += 32) {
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
#pragma unroll
            for (int q = 0; q < 4 * F; ++q)
                value += lift[q * N + i] * flux[6 * q + c];
        }
        value = mat[c < 3 ? 0 : 1] * value - mat[c < 3 ? 2 : 3] * u[d];
        const int id = 6 * N * k + d;
        if (!AB) {
            rhs[id] = value;
            continue;
        }
        const double old = state[id], previous = past1[id], next = old + dt * value;
        if (dynamic_wall)
            past2[id] = previous;
        past1[id] = old;
        state[id] = next;
        next_mean[id] = dg_ab_mean(next, old, previous, 0);
        const int reg = register_id ? register_id[N * k + i] : -1;
        if (reg >= 0) {
            const int j = 6 * reg + c;
            if (mode == 1)
                cross0[j] = u[d];
            else if (mode == 2)
                cross0[j] = 0.5 * (cross0[j] + u[d]);
            else {
                cross0[j] = dg_ab_mean(next, old, previous, 1);
                cross1[j] = dg_ab_mean(next, old, previous, 2);
            }
        }
    }
}
}
#define DG_ORDER(N,F) \
__global__ void ab_tile_##N(DG_TILE_ARGS) { dg_tile<N,F,true>(DG_TILE_PASS); } \
__global__ void rk_tile_##N(DG_TILE_ARGS) { dg_tile<N,F,false>(DG_TILE_PASS); }
#if !defined(DG_TILE_NODES) || DG_TILE_NODES == 4
DG_ORDER(4,3)
#endif
#if !defined(DG_TILE_NODES) || DG_TILE_NODES == 10
DG_ORDER(10,6)
#endif
#if !defined(DG_TILE_NODES) || DG_TILE_NODES == 20
DG_ORDER(20,10)
#endif
#if !defined(DG_TILE_NODES) || DG_TILE_NODES == 35
DG_ORDER(35,15)
#endif

__global__ void rk_wall_finish(int count, int np, int nf, const int *ids, const int *nodes, const int *plus,
                               const double *geometry, const double *medium, const int *walls,
                               const double *coeff, const double *state, const double *yee, double *history,
                               double *scratch)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dg_face_flux(ids[i], np, nf, nodes, plus, geometry, medium, walls, coeff, state, yee, nullptr,
                     history, scratch, 5);
}

__global__ void ab_save_tier(int count, int width, int bulk, int edge_start, const int *elements,
                             const double *state, double *past1, double *past2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int j = i < bulk ? width * elements[i / width] + i % width : edge_start + (i - bulk);
    past2[j] = past1[j];
    past1[j] = state[j];
}

__global__ void ab_seed(int count, int bulk, const int *register_id, const double *state,
                        const double *past1, const double *past2, double *mean, double *cross0,
                        double *cross1)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const double u = state[i], v = past1[i], w = past2[i];
    mean[i] = dg_ab_mean(u, v, w, 0);
    const int reg = register_id && i < bulk ? register_id[i / 6] : -1;
    if (reg >= 0) {
        cross0[6 * reg + i % 6] = dg_ab_mean(u, v, w, 1);
        cross1[6 * reg + i % 6] = dg_ab_mean(u, v, w, 2);
    }
}

__global__ void ab_yee_edges(int count, const int *ptr, const int *col, const double *val,
                             const double *mean, const double *forcing, double *state, double *past1,
                             double *past2, double *next_mean, double dt)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    double rate = forcing[i];
    for (int j = ptr[i]; j < ptr[i + 1]; ++j)
        rate += val[j] * mean[col[j]];
    const double u = state[i], v = past1[i], next = u + dt * rate;
    state[i] = next;
    past2[i] = v;
    past1[i] = u;
    next_mean[i] = dg_ab_mean(next, u, v, 0);
}

__global__ void ab_read_yee(int count, long long stride, const long long *ids, const YEE_REAL *x,
                            const YEE_REAL *y, const YEE_REAL *z, double *state, const double *past1,
                            const double *past2, double *mean)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const long long id = ids[i], component = id / stride;
    const YEE_REAL *field = component == 0 ? x : (component == 1 ? y : z);
    const double imported = field[id % stride];
    // A single-precision Yee grid rounds the exported double-precision DG edge.
    if (mean && imported != state[i])
        mean[i] = dg_ab_mean(imported, past1[i], past2[i], 0);
    state[i] = imported;
}
__global__ void bulk_rk(int n, int poles, const int* ids, const double* coeff, const double* fields,
                        double* rhs, double* aux, double* residual, double a, double b, double dt)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) dg_bulk_rk(i,n,poles,ids,coeff,fields,rhs,aux,residual,a,b,dt);
}

__global__ void bulk_ab(int n, int poles, const int* ids, const double* coeff, const double* mean,
                        double* rhs, double* aux, double* old, double* older, double dt)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) dg_bulk_ab(i,n,poles,ids,coeff,mean,rhs,aux,old,older,dt);
}
