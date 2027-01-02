// Collocated tetrahedral fields. SourceModule supplies FIELD and the same
// double atomic addition used by the FDTD retarded-time collector.
extern "C" __global__ void project_trace(
    int count, int physical, int nodes, const int *pairs, const int *ids,
    const double *impedance, const double *basis,
    const double *gradient, const FIELD *field, const signed char *parity,
    const double *normal, double *values, double *derivatives,
    double *electric_current, double *magnetic_current, int *invalid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int row = i % physical;
    const signed char *sign = parity + 6 * (i / physical);
    int pair = pairs[row];
    const int *offsets = ids + pair * nodes * (derivatives ? 1 : 2);
    double x[6] = {}, dx[6] = {};
    for (int j = 0; j < nodes; ++j) {
        size_t pos = (size_t)row * nodes + j;
        double a = basis[pos], b = derivatives ? gradient[pos] : 0.;
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            double u = field[offsets[j] + c];
            if (derivatives) {
                x[c] += a * u;
                dx[c] += b * u;
            } else {
                double v = field[offsets[nodes+j] + c];
                x[c] += 0.5 * a * (u + v);
                if (impedance) dx[c] += 0.5 * a * (u - v);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        x[c] *= sign[c];
        dx[c] *= sign[c];
        if (!isfinite(x[c]) || !isfinite(dx[c]))
            atomicExch(invalid, 1);
        if (derivatives) {
            values[c*count+i] = x[c];
            derivatives[c*count+i] = dx[c];
        }
    }
    if (electric_current) {
        // dx is half the inside-minus-outside jump, projected at the same instant.
        double z = impedance ? impedance[pair] : 1.0;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int a = (c+1)%3, b = (c+2)%3;
            double tangent = normal[3*i+c] == 0 ? 1.0 : 0.0;
            electric_current[3*i+c] = normal[3*i+a]*x[3+b] - normal[3*i+b]*x[3+a]
                - tangent * dx[c] / z;
            magnetic_current[3*i+c] = normal[3*i+b]*x[a] - normal[3*i+a]*x[b]
                - tangent * z * dx[3+c];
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
