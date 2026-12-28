// Planar observers use FP64 arithmetic for both native and mixed field storage.
__device__ double value(const void *state, int i, int mixed) {
    return mixed ? ((const float *)state)[i] : ((const double *)state)[i];
}

__global__ void tri2d_pilot(int n, const void *state, int mixed, const double *jac,
                             const double *scale, int divergence, double *peak) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const double *a = jac + 4 * k;
    double sum = 0.;
    for (int c = 0; c < 3; ++c) {
        const int j = 9 * k + c;
        const double s = scale[3 * k + c];
        const double u = value(state, j, mixed) / s;
        const double v = value(state, j + 3, mixed) / s - u;
        const double w = value(state, j + 6, mixed) / s - u;
        if (!isfinite(u) || !isfinite(v) || !isfinite(w)) {
            // The divergence score alone does not inspect the scalar field.
            peak[k] = nan("");
            return;
        }
        const double x = a[0] * v + a[1] * w, y = a[2] * v + a[3] * w;
        if (divergence < 0) sum += x * x + y * y;
        else if (c == divergence) sum += x;
        else if (c == divergence + 1) sum += y;
    }
    const double score = divergence < 0 ? sqrt(sum) : fabs(sum);
    // A NaN must survive later finite samples so ranking can reject the pilot.
    if (score > peak[k] || !isfinite(score)) peak[k] = score;
}

__global__ void tri2d_energy(int n, const void *state, int mixed, int nodes,
                              const double *mass, const double *inverse, double *terms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int cell = i / (3 * nodes), component = i % 3;
    const double *row = mass + (size_t)(i / 3) * nodes;
    double product = 0.;
    for (int j = 0; j < nodes; ++j)
        product += row[j] * value(state, 3 * (cell * nodes + j) + component, mixed);
    terms[i] = 0.5 * value(state, i, mixed) * product / inverse[3 * cell + component];
}

__global__ void tri2d_snapshot(int n, const void *state, int mixed, const int *cells,
                                const double *weights, const int *components, int points,
                                int nodes, double *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int p = i % points, k = cells[p], c = components[i / points];
    double u = 0.;
    if (k >= 0 && c >= 0)
        for (int j = 0; j < nodes; ++j)
            u += weights[(size_t)p * nodes + j] * value(state, 3 * (k * nodes + j) + c, mixed);
    out[i] = k < 0 ? nan("") : u;
}

// At a homogeneous TF/SF node the active interval may straddle both a gate
// and a sample knot. A Verlet shear lasts at most one source table spacing.
__global__ void tri2d_wave(int n, const double *delay, const double *table, int count,
                            double dt, double start, double span, double *samples,
                            double time, double step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double u = (time - delay[i]) - start;
    const double x = fmin(fmax(0., u / dt), count - 1.);
    const int j = (int)x;
    const double a = x - j;
    const double v0 = table[j], v1 = table[min(j + 1, count - 1)];
    if (!step) {
        samples[i] = u >= 0. && u <= span ? v0 + a * (v1 - v0) : 0.;
        return;
    }
    const double width = fmax(0., fmin(step, span - u) - fmax(0., -u)) / dt;
    const double first = fmin(width, 1. - a), last = width - first;
    const double v2 = table[min(j + 2, count - 1)];
    samples[i] = (first * (v0 + (a + 0.5 * first) * (v1 - v0))
                + last * (v1 + 0.5 * last * (v2 - v1))) * (dt / step);
}

// Modal drives use a midpoint sample. Stratified incident fields pair E/H
// samples at each depth and integrate the causal trace over a Verlet shear.
__global__ void tri2d_table(int n, const double *arrival, const double *table, int count,
                             double dt, double *samples, double time, double step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double x = arrival ? (time - arrival[i / 2]) / dt : time / dt;
    const double *v = table + i;
    double result = 0.;
    if (!arrival || !step) {
        if (x >= 0. && (arrival ? x <= count - 1 : x < count)) {
            const int j = (int)x;
            const double a = v[(size_t)j * n], b = v[(size_t)min(j + 1, count - 1) * n];
            result = a + (x - j) * (b - a);
        }
    } else {
        const double end = x + step / dt;
        for (int j = (int)fmax(floor(x), 0.); j < count - 1 && j < end; ++j) {
            const double a = fmax(x - j, 0.), b = fmin(end - j, 1.);
            const double left = v[(size_t)j * n], right = v[(size_t)(j + 1) * n];
            result += (b - a) * (left + 0.5 * (a + b) * (right - left));
        }
        result *= dt / step;
    }
    samples[i] = result;
}

__global__ void tri2d_lift(int n, const int *ids, const int *offset, const int *columns,
                            const double *weights, const double *samples, double *rhs) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    double sum = 0.;
    for (int j = offset[row]; j < offset[row + 1]; ++j)
        sum += weights[j] * samples[columns[j]];
    rhs[ids[row]] += sum;
}
