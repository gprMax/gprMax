/* maxwell.h is prepended by the existing PyCUDA SourceModule compiler. */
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
