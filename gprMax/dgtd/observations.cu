// DGTD observations use the solver's FP64 state, including on a float Yee grid.

__global__ void observe_snapshot(int count, const double *u, const int *cell,
    const double *weights, const int *components, double *out, int points, int nodes)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int p = i % points;
    if (cell[p] < 0) { out[i] = __longlong_as_double(0x7ff8000000000000LL); return; }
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

__global__ void observe_love(int count, const double2 *nodal, const int *rows,
    const double *basis, const double *normal, double2 *currents,
    int n, int width, int points, int first)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int p = first + i%points;
    const double2 *u = nodal + size_t(i/points)*width + rows[p]*n*6;
    double2 field[6] = {};
    for (int a = 0; a < n; ++a) {
        double b = basis[size_t(p)*n + a];
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            field[c].x += b*u[a*6+c].x;
            field[c].y += b*u[a*6+c].y;
        }
    }
    #pragma unroll
    for (int c=0; c<6; ++c) {
        int a=(c+1)%3, b=(c+2)%3, k=c<3 ? 3 : 0;
        double sign=c<3 ? 1.0 : -1.0;
        double s=sign*normal[3*p+a], t=sign*normal[3*p+b];
        currents[6*i+c]=make_double2(s*field[k+b].x-t*field[k+a].x,
                                     s*field[k+b].y-t*field[k+a].y);
    }
}

// Reduce six real components in a fixed order without FP64 atomics.
// Each block has 128 threads. Only its first thread consumes the result.
__device__ void reduce_six(double *v)
{
    __shared__ double part[6][4];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    #pragma unroll
    for (int j=0; j<6; ++j) {
        double s=warp_sum(v[j]);
        if (!lane) part[j][warp]=s;
    }
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int j=0; j<6; ++j)
            v[j]=warp_sum(lane<4 ? part[j][lane] : 0.);
    }
}

struct DGPoint { double x,y,z,w; };
__global__ void observe_radiation(int count, const double2 *values, const DGPoint *xyz,
    const double *wave, const double *direction, double2 *out, double impedance,
    int points, int rays)
{
    int f=blockIdx.x/rays;
    const double *d=direction+3*(blockIdx.x%rays);
    double k=wave[f], v[6]={};
    for (int p=threadIdx.x; p<points; p+=blockDim.x) {
        DGPoint x=xyz[p];
        double s,c;
        sincos(k*(x.x*d[0]+x.y*d[1]+x.z*d[2]), &s, &c);
        const double2 *a=values+6*(f*points+p);
        // r exp(+ikr) E = -ik/(4 pi) [Z J_transverse - d cross M]
        #pragma unroll
        for (int h=0; h<2; ++h) {
            double j[3],m[3];
            #pragma unroll
            for (int i=0; i<3; ++i) {
                j[i]=h ? a[i].y : a[i].x;
                m[i]=h ? a[i+3].y : a[i+3].x;
            }
            double dot=j[0]*d[0]+j[1]*d[1]+j[2]*d[2];
            #pragma unroll
            for (int i=0; i<3; ++i) {
                int b=(i+1)%3, e=(i+2)%3;
                double w=x.w*(impedance*(j[i]-dot*d[i])-d[b]*m[e]+d[e]*m[b]);
                v[2*i] += (h ? c : s)*w;
                v[2*i+1] += (h ? s : -c)*w;
            }
        }
    }
    reduce_six(v);
    if (!threadIdx.x) {
        double scale=k/12.56637061435917295385;
        for (int i=0; i<3; ++i)
            out[3*blockIdx.x+i]=make_double2(scale*v[2*i],scale*v[2*i+1]);
    }
}

__global__ void observe_norms(int count, const double2 *now, const double2 *old,
    const DGPoint *xyz, double *result, int points)
{
    double v[6] = {};
    for (int p=threadIdx.x; p<points; p+=blockDim.x) {
        int base=6*(blockIdx.x*points+p);
        #pragma unroll
        for (int c=0;c<6;++c) {
            double2 a=now[base+c], b=old[base+c];
            double x=a.x-b.x, y=a.y-b.y, w=xyz[p].w;
            int j=c<3 ? 0 : 3;
            v[j]   += w*(a.x*a.x+a.y*a.y);
            v[j+1] += w*(b.x*b.x+b.y*b.y);
            v[j+2] += w*(x*x+y*y);
        }
    }
    reduce_six(v);
    if (!threadIdx.x)
        for (int i=0;i<6;++i) result[6*blockIdx.x+i]=v[i];
}
