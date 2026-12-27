/* maxwell.h is prepended by the existing PyCUDA SourceModule compiler. */
// One block per cell with a shared restriction, or a mapped restriction for
// each cell. All threads read the old rate before any new value is written.
__global__ void hp_project(int count, int n, int m, int width, int mapped,
    const int *cells, const double *up, const double *down, double *rhs)
{
    int lane = threadIdx.x, component = lane % width, node = lane / width;
    int base = cells[blockIdx.x] * n * width;
    __shared__ double reduced[35 * 6];
    if (node < m) {
        const double *row = down + (mapped * blockIdx.x * m + node) * n;
        double value = 0;
        for (int j = 0; j < n; ++j)
            value += row[j] * rhs[base + j * width + component];
        reduced[lane] = value;
    }
    __syncthreads();
    double value = 0;
    for (int j = 0; j < m; ++j)
        value += up[node * m + j] * reduced[j * width + component];
    rhs[base + lane] = value;
}

// rules[k] = (packed node offset, active nodes, start of B, start of R).
// Use only the due tier in AB. RK visits the whole mesh during startup.
__global__ void hp_update(int count, int n, const int4 *rules, const double *table,
    double *state, const int *elements, const double *rhs, double *first,
    double *second, double a, double b, double dt)
{
    int cell = elements ? elements[blockIdx.x] : blockIdx.x;
    int4 r = rules[cell];
    int lane = threadIdx.x, node = lane / 6, component = lane % 6;
    int base = cell * n * 6, i = r.x * 6 + lane;
    if (r.y == n) {
        // A complete block takes this branch for a full-order cell.
        int j = base + lane;
        if (second) {
            second[i] = first[i];
            first[i] = state[j];
            if (dt) state[j] += dt * rhs[j];
        } else {
            first[i] = a * first[i] + dt * rhs[j];
            state[j] += b * first[i];
        }
        return;
    }
    __shared__ double delta[35 * 6];
    if (node < r.y) {
        const double *row = table + r.w + node * n;
        double rate = 0., value = 0.;
        for (int j = 0; j < n; ++j) {
            int p = base + 6 * j + component;
            if (dt) rate += row[j] * rhs[p];
            if (second) value += row[j] * state[p];
        }
        if (second) {
            second[i] = first[i];
            first[i] = value;
            delta[lane] = dt * rate;
        } else {
            first[i] = a * first[i] + dt * rate;
            delta[lane] = b * first[i];
        }
    }
    __syncthreads();
    if (!dt) return; // Save endpoint histories before an RK startup step.
    const double *row = table + r.z + node * r.y;
    double change = 0.;
    for (int j = 0; j < r.y; ++j) change += row[j] * delta[6*j + component];
    state[base + lane] += change;
}

// The cross-tier predictor writes only requested trace rows. Overwriting
// other rows would invalidate flux registers of neighbouring receivers.
__global__ void hp_predict(int count, int n, const int4 *rules, const double *table,
    const double *state, const double *first, const double *second, double *mean,
    const int *ids, int cells, int ratio, int phase)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    int width = 6 * n;
    int i = cells ? ids[t / width] * width + t % width : ids[t];
    int4 r = rules[i / width];
    int base = 6 * r.x;
    double u = 0., v = 0.;
    if (r.y == n) {
        int j = base + i % width;
        u = first[j];
        v = second[j];
    } else {
        const double *row = table + r.z + (i % width / 6) * r.y;
        for (int j = 0; j < r.y; ++j) {
            int k = base + 6*j + i % 6;
            u += row[j] * first[k];
            v += row[j] * second[k];
        }
    }
    mean[i] = dg_ab_mean(state[i], u, v, ratio, phase);
}

__global__ void planar_ab(int count, const int *ids, double *state, const double *rhs,
                          double *previous, double *older, int stride, int phase, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    state[ids[i]] += dt * dg_ab_mean(rhs[i], previous[i], older[i], stride, phase);
    if (phase == stride - 1) {
        older[i] = previous[i];
        previous[i] = rhs[i];
    }
}

// One block per tetrahedron. All 6*n threads read v before updating it.
__global__ void native_pml(int count, int nodes, const int *cells, const int *elements,
    const double *loss, const int *offsets, const double *matrices,
    const double *state, double *rhs, double *q, double *past, double *older,
    int ab, double a, double b, double dt)
{
#ifdef DG_TILE_NODES
    const int n = DG_TILE_NODES;
#else
    const int n = nodes;
#endif
    __shared__ double v[6*35];
    int i = threadIdx.x, k = cells[blockIdx.x];
    v[i] = dg_pml_value(12*n*k+i,q,past,older,ab);
    __syncthreads();
    dg_pml_node(i,n,k,elements,loss,offsets,matrices,state,rhs,v,q,past,older,ab,a,b,dt);
}

__global__ void native_verlet_pml(int count, int n, int axis, const int *elements,
    const double *loss, const double *d, const double *state, const double *rhs,
    const double *q, double *y, int magnetic, const double *transverse, double half_step)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dg_verlet_pml(i, n, axis, elements, loss, d, state, rhs, q, y,
                                 magnetic, transverse, half_step);
}

__global__ void native_verlet_pml_apply(int count, int n, int axis, const int *elements,
    const double *loss, const double *state, double *rhs, double *q, const double *y,
    int magnetic, double step)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dg_verlet_pml_apply(i, n, axis, elements, loss, state, rhs, q, y, magnetic, step);
}

// Only upwind faces in the port absorber use a same-field jump. Evaluate
// that jump at the predicted midpoint, then restore the original field and
// conductivity term for the implicit material update.
__global__ void verlet_backing(int count, int np, const int *elements, const double *loss,
    double *state, double *rhs, double *saved, int magnetic, double step)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int k = i / (3 * np);
    int j = 6 * (elements[k] * np + (i / 3) % np) + 3 * magnetic + i % 3;
    if (step) {
        saved[i] = state[j];
        state[j] += step * rhs[j];
    } else {
        rhs[j] += loss[2*k+magnetic] * (state[j] - saved[i]);
        state[j] = saved[i];
    }
}

__global__ void verlet_wall(int count, const int *rows, const double *maps,
    double *current, double *state, double *scratch, int commit)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dg_verlet_wall(i, rows, maps, current, state, scratch, commit);
}

__global__ void add_indexed(int count, const int *indices, const double *values, double *dst)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[indices[i]] += values[i];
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

__global__ void verlet_stage(int count, double *state, const double *rhs, int volume_size,
                             int magnetic, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && magnetic == (i < volume_size && i % 6 >= 3))
        state[i] += dt * rhs[i];
}

/* Keep inactive E columns zero. Supply H locally for magnetic loss. */
__global__ void verlet_restrict(int count, int width, const int *elements,
                                const double *state, double *restricted)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int j = elements[i / width] * width + i % width;
        restricted[j] = state[j];
    }
}

__global__ void verlet_indexed(int count, int nodes, const int *elements,
                               double *state, const double *rhs, int offset, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int node = i / 3;
        int j = 6 * (elements[node / nodes] * nodes + node % nodes) + offset + i % 3;
        state[j] += dt * rhs[j];
    }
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

__global__ void mapped_face(int count, int np, int nf, int nq, const int *rows,
    const int *cells, const int *nodes, const int *plus, const double *basis,
    const double *normal, const double *medium, const int *walls, const double *coeff,
    const double *mean, const double *yee, double *flux, double *history,
    double *scratch, const double *state, const double *past1, const double *past2,
    int stage)
{
    int i=blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dg_mapped_face(i, np, nf, nq, rows, cells, nodes, plus,
                       basis, normal, medium, walls, coeff, mean, yee,
                       flux, history, scratch, state, past1, past2, stage);
}

__global__ void mapped_volume(int count, int np, int nf, int nq, const int *rows,
    const int *cells, const int *nodes, const int *plus, const double *gradient,
    const double *lift, const double *medium, const double *state, const double *yee,
    const double *flux, double *rhs)
{
    int i=blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dg_mapped_volume(i, np, nf, nq, rows, cells, nodes, plus,
                       gradient, lift, medium, state, yee, flux, rhs);
}

__global__ void indexed_faces(int count, int np, int nf, const int *elements, const int *nodes,
    const int *plus, const double *geometry, const double *medium, const int *walls,
    const double *coeff, const double *state, const double *yee, double *flux,
    double *history, double *scratch, int stage)
{
    int i=blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dg_face(elements[i/(4*nf)]*4*nf+i%(4*nf), np, nf, nodes, plus, geometry, medium,
                       walls, coeff, state, yee, flux, history, scratch,
                       stage);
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
    const double *past2, double *mean, int ratio, int phase)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int j=ids[i];
        mean[j]=dg_ab_mean(state[j], past1[j], past2[j], ratio, phase);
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

__global__ void ab_register(int count, const int *ids, double *mean, double *saved, int ratio, int phase)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int j=ids[i];
        if (phase == ratio) mean[j]=saved[i]/ratio;
        else if (phase == 0) saved[i]=mean[j];
        else saved[i]+=mean[j];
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
__global__ void dg_field_energy(int count, int nodes, const int *mass_index, const double *mass,
                                const double *weights, double *terms, const double *fields)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double *field = fields + (i / 6) * nodes * 6 + i % 6;
    mass += (size_t)mass_index[i / 6] * nodes * nodes;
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
    double *rhs, const double *feedback, double drive, double gain,
    const double *series, const int *cursor, int slot)
{
    if (series) drive = series[*cursor + slot];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) rhs[ids[i]] += lift[i] * (drive - (feedback ? gain * feedback[0] : 0));
}

__global__ void native_port_record(int count, const double *value, double *history, unsigned long long offset)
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

__global__ void native_network_midpoint(int count, const double *voltage, const double *free_rate,
    const double *coeff, double *state, double *current, int poles, double y, double c,
    double d, double beta, double half_step, double source, double source_rate,
    const double *series, const int *cursor, int slot)
{
    if (blockIdx.x || threadIdx.x) return;
    if (series) {
        source = series[*cursor + slot];
        source_rate = series[*cursor + slot + 1];
    }
    double u = voltage[0] - source;
    double memory = 0;
    for (int k = 0; k < poles; ++k)
        memory += coeff[4*k]*state[2*k] - coeff[4*k+1]*state[2*k+1];
    current[0] = (y*u + memory + d*free_rate[0] - c*source_rate) / (1 + d*beta);
    u += half_step * (free_rate[0] - beta*current[0]);
    for (int k = 0; k < poles; ++k) {
        const double *ab = coeff + 4*k;
        const double x = state[2*k], v = state[2*k+1];
        state[2*k] = 2 * (ab[0]*x - ab[1]*v + ab[2]*u) - x;
        state[2*k+1] = 2 * (ab[0]*v + ab[1]*x + ab[3]*u) - v;
    }
}

/* Each warp evaluates the Maxwell right-hand side of one tetrahedron. */
#define DG_TILE_ARGS(T) int count, const int *elements, const int *nodes, const int *plus, \
    const double *geometry, const double *weights, const double *medium, const int *walls, \
    const double *coeff, const double *diff, const double *lift, const double *inverse, \
    const T *state, const double *yee, double *rhs, double *history, double *scratch, int stage
#define DG_TILE_PASS count, elements, nodes, plus, geometry, weights, medium, walls, coeff, \
    diff, lift, inverse, state, yee, rhs, history, scratch, stage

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

template <int N, int F, typename T, typename Pair>
__device__ __forceinline__ void dg_tile(DG_TILE_ARGS(T))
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
        u[d] = state[6 * N * k + d];
    __syncwarp();

    for (int q = lane; q < 4 * F; q += 32) {
        const int id = 4 * F * k + q, face = id / F, neighbor = plus[id];
        double *out = flux + 6 * q;
        if (neighbor >= 0) {
            const T *v = state + 6 * neighbor;
            const double *own = u + 6 * nodes[q], *n = geometry + 4 * face;
            // A six-component trace starts on a two-component boundary.
            const Pair *pair = reinterpret_cast<const Pair *>(v);
            const Pair v01 = pair[0], v23 = pair[1], v45 = pair[2];
            double de[3] = {v01.x - own[0], v01.y - own[1], v23.x - own[2]};
            double dh[3] = {own[3] - v23.y, own[4] - v45.x, own[5] - v45.y}, electric_flux[3];
            const double en = n[0] * de[0] + n[1] * de[1] + n[2] * de[2];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int a = (c + 1) % 3, b = (c + 2) % 3;
                const double electric_jump = weights[2 * face] * (de[c] - n[c] * en);
                const double current_jump = weights[2 * face + 1] * (n[b] * dh[a] - n[a] * dh[b]);
                const bool centered = walls[3 * face] < 0;
                out[c] = centered ? current_jump : electric_jump + current_jump;
                electric_flux[c] = centered ? electric_jump : out[c];
            }
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int a = (c + 1) % 3, b = (c + 2) % 3;
                out[3 + c] = mat[4] * (n[b] * electric_flux[a] - n[a] * electric_flux[b]);
            }
        } else {
            const double *v = neighbor <= -3 ? yee + 3 * (-3 - neighbor) : u;
            dg_point_flux(N, face, id % F, neighbor, geometry + 4 * face, medium, walls, coeff,
                          u + 6 * nodes[q], v, out, history, scratch, stage);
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
        rhs[id] = value;
    }
}
}
#ifdef DG_MIXED
#define DG_FLOAT_ORDER(N,F) __global__ void mixed_tile_##N(DG_TILE_ARGS(float)) { dg_tile<N,F,float,float2>(DG_TILE_PASS); }
#else
#define DG_FLOAT_ORDER(N,F)
#endif
#define DG_ORDER(N,F) DG_FLOAT_ORDER(N,F) __global__ void maxwell_tile_##N(DG_TILE_ARGS(double)) { dg_tile<N,F,double,double2>(DG_TILE_PASS); }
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

__global__ void bulk_verlet(int n, int poles, const int *ids, const double *coeff, const double *fields,
                            double *rhs, double *aux, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dg_bulk_verlet(i, n, poles, ids, coeff, fields, rhs, aux, dt);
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

__global__ void dg_next_drive(int count, int *cursor, int width, int capacity)
{
    if (!threadIdx.x) *cursor = (*cursor + width) % capacity;
}

__global__ void csr_warp(int count, const int *ptr, const int *col, const double *val,
    const double *src, double *dst, const double *bias)
{
    int t = blockIdx.x*blockDim.x+threadIdx.x;
    if (t >= count) return;
    int i=t/32, lane=t%32;
    double sum=0;
    for (long long j=(long long)ptr[i]+lane; j<ptr[i+1]; j+=32)
        sum += val[j]*src[col[j]];
    for (int shift=16; shift; shift/=2)
        sum += __shfl_down_sync(0xffffffff,sum,shift);
    if (!lane) dst[i]=sum+(bias?bias[i]:0);
}

__global__ void tier_mean(int count, const int *elements, int width, const double *state,
    const double *past1, const double *past2, double *mean)
{
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    int j=elements[t/width]*width+t%width;
    mean[j]=dg_ab_mean(state[j],past1[j],past2[j],1,0);
}

__global__ void tier_step(int count, const int *elements, int width, double *state,
    double *past1, double *past2, const double *rhs, double dt)
{
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    int j=elements[t/width]*width+t%width;
    past2[j]=past1[j];
    past1[j]=state[j];
    if (dt!=0) state[j]+=dt*rhs[j];
}

#ifdef DG_MIXED
/* FP32 stored fields, FP64 operator coefficients, sums and time arithmetic. */
__global__ void mixed_csr(int count, const int *ptr, const int *col, const double *val,
    const float *src, double *dst, const double *bias)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double total = bias ? bias[i] : 0;
    for (int j = ptr[i]; j < ptr[i+1]; ++j) total += val[j] * src[col[j]];
    dst[i] = total;
}

__global__ void mixed_rk(int count, float *state, float *residual, const double *rhs,
    double *working, double a, double b, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double delta = a * residual[i] + dt * rhs[i];
    double old = working ? working[i] : state[i];
    residual[i] = delta;
    state[i] = old + b * delta;
    if (working) working[i] = state[i];
}

__global__ void mixed_port_lift(int count, const int *ids, const double *lift,
    float *state, const double *feedback, double drive, double gain)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) state[ids[i]] += lift[i] * (drive - gain * feedback[0]);
}

__global__ void mixed_planar_ab(int count, const int *ids, float *state, const double *rhs,
    double *previous, double *older, int stride, int phase, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    state[ids[i]] += dt * dg_ab_mean(rhs[i], previous[i], older[i], stride, phase);
    if (phase == stride - 1) {
        older[i] = previous[i];
        previous[i] = rhs[i];
    }
}
#endif

#ifdef DG_MIXED
/* The FP64 work buffer is present only for double-only operators. */
#define DG_MIXED_HISTORY(T, PREFIX) \
__global__ void PREFIX##_mean(int count, const int *ids, const float *state, \
    const T *previous, const T *older, const double *working, double *mean, int ratio, int phase) \
{ \
    int i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i >= count) return; \
    int j = ids[i]; \
    double value = working ? working[j] : state[j]; \
    mean[j] = dg_ab_mean(value, previous[j], older[j], ratio, phase); \
} \
__global__ void PREFIX##_advance(int count, const int *ids, float *state, \
    T *previous, T *older, double *working, const double *rhs, double dt) \
{ \
    int i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i >= count) return; \
    int j = ids[i]; \
    double value = working ? working[j] : state[j]; \
    older[j] = previous[j]; \
    previous[j] = value; \
    if (dt != 0.0) { \
        state[j] = value + dt * rhs[j]; \
        if (working) working[j] = state[j]; \
    } \
}
DG_MIXED_HISTORY(float, mixed)
DG_MIXED_HISTORY(double, mixed_dynamic)
#endif
