// DGTD observations use the solver's FP64 state, including on a float Yee grid.
#include <math.h>

__global__ void observe_snapshot(int count, const double *u, const int *cell,
    const double *weights, const int *components, double *out, int points, int nodes)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int p = i % points;
    if (cell[p] < 0) { out[i] = NAN; return; }
    double value = 0;
    for (int n = 0; n < nodes; ++n)
        value += weights[p*nodes+n] * u[6*(cell[p]*nodes+n)+components[i/points]];
    out[i] = value;
}

// P1 nodal differences, multiplied either by the affine inverse transpose or
// by the mapped derivative at each of the four quadrature nodes.
__global__ void observe_pilot(int count, const int2 *ids, const double *inverse,
    const double *gradient, const double *mass, double *sums, double z, int divergence,
    const double *fields)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int2 row = ids[i];
    const double *u = fields + row.x*24;
    int nodes = row.y < 0 ? 1 : 4;
    double score = 0;
    for (int channel = 0; channel < (divergence ? 1 : 18); ++channel) {
        double g[4] = {};
        for (int axis = 0; axis < 3; ++axis) {
            if (!divergence && channel/6 != axis) continue;
            int c = divergence ? 3+axis : channel%6;
            for (int p = 0; p < nodes; ++p) {
                const double *a = row.y < 0 ? inverse + 9*i + 3*axis :
                    gradient + 36*row.y + 12*axis + 3*p;
                for (int n = 0; n < 3; ++n)
                    g[p] += a[n] * ((u[(n+1)*6+c] - u[c]) * (c < 3 ? 1 : z));
            }
        }
        if (row.y < 0) score += g[0]*g[0];
        else for (int p = 0; p < 4; ++p)
            for (int q = 0; q < 4; ++q)
                score += g[p] * mass[row.y*16+p*4+q] * g[q];
    }
    sums[i] += score;
}

__global__ void observe_finite(int count, const double *values, int *bad, size_t length)
{
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < length; i += count)
        if (!isfinite(values[i])) atomicExch(bad, 1);
}

__device__ double warp_sum(double v)
{
    for (int offset=16; offset; offset/=2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

// One warp per frequency/channel. Drive is optional and is tiled on the host.
__global__ void observe_trace(int count, const double *x, const double *freq,
    double2 *out, int width, size_t start, size_t stop, double dt, const double *drive,
    double divisor)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int row = i/32, lane = i%32;
    double omega = -6.2831853071795864769 * freq[row/width];
    double re=0, im=0;
    for (size_t j=start+lane; j<stop; j+=32) {
        double v = x[j*width + row%width];
        if (drive) {
            double d = drive[j-start];
            v = isnan(d) ? 0 : (d-v)/divisor;
        }
        double s, c;
        sincos(omega*(dt*j), &s, &c);
        re += c*v;
        im += s*v;
    }
    re=warp_sum(re); im=warp_sum(im);
    if (!lane) out[row] = make_double2(dt*re, dt*im);
}
