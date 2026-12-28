// Collocated tetrahedral fields. SourceModule supplies FIELD and the same
// double atomic addition used by the FDTD retarded-time collector.
extern "C" __global__ void project_trace(
    int count, int physical, int nodes, const long long *start, const double *basis,
    const double *gradient, const FIELD *field, const signed char *parity,
    const double *normal, double *values, double *derivatives,
    double *electric_current, double *magnetic_current, int *invalid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int row = i % physical;
    const signed char *sign = parity + 6 * (i / physical);
    const FIELD *element = field + start[row];
    double x[6] = {}, dx[6] = {};
    for (int j = 0; j < nodes; ++j) {
        size_t pos = (size_t)row * nodes + j;
        double a = basis[pos], b = derivatives ? gradient[pos] : 0.;
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            double u = element[6*j+c];
            x[c] += a * u;
            if (derivatives) dx[c] += b * u;
        }
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        x[c] *= sign[c];
        if (!isfinite(x[c]) || (derivatives && !isfinite(dx[c])))
            atomicExch(invalid, 1);
        if (derivatives) {
            values[c*count+i] = x[c];
            derivatives[c*count+i] = sign[c] * dx[c];
        }
    }
    if (electric_current) {
        // J = n x H, M = -n x E. Both currents are at the same instant.
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int a = (c+1)%3, b = (c+2)%3;
            electric_current[3*i+c] = normal[3*i+a]*x[3+b] - normal[3*i+b]*x[3+a];
            magnetic_current[3*i+c] = normal[3*i+b]*x[a] - normal[3*i+a]*x[b];
        }
    }
}

// A thread owns one direction and quadrature point. Apply the two currents
// together since their collocated derivatives share the same half-step delay.
extern "C" __global__ void deposit_far(
    int total, int count, int length, int sample, double inv_dt, double impedance,
    const double *j, const double *old_j, const double *m, const double *old_m,
    const double *theta, const double *phi, const double *area, const int *delay,
    const double *fraction, double *out_theta, double *out_phi)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int direction = i / count, point = i % count;
    double et = 0., ep = 0.;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int v = 3*point+c, axis = 3*direction+c;
        double dj = (j[v]-old_j[v])*impedance;
        double dm = m[v]-old_m[v];
        et += theta[axis]*dj + phi[axis]*dm;
        ep += phi[axis]*dj - theta[axis]*dm;
    }
    int index = direction*length + sample + delay[i];
    double weight = area[point]*inv_dt;
    double lower = (1.-fraction[i])*weight, upper = fraction[i]*weight;
    ksir_atomic_add(out_theta + index, lower*et);
    ksir_atomic_add(out_theta + index + 1, upper*et);
    ksir_atomic_add(out_phi + index, lower*ep);
    ksir_atomic_add(out_phi + index + 1, upper*ep);
}
