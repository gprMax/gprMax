// Benchmark-only alternatives to the solver kernels.
__global__ void csr_sliced(int count, const int *rows, const int *col, const double *val,
    const double *src, double *dst, const double *bias)
{
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t >= count) return;
    int i=rows[3*t];
    double sum=bias?bias[i]:0;
    for(int j=rows[3*t+1];j<rows[3*t+2];j+=32)
        sum += val[j]*src[col[j]];
    dst[i]=sum;
}

// P2 affine screening kernels. The fixture has only interior and PEC faces.
// Split a centered shear into tangential jumps and a three-component curl.
__global__ void trial_faces(int count, const int *nodes, const int *plus,
    const double *geometry, const double *medium, const double *u,
    double *flux, int magnetic)
{
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    int k=t/24, neighbor=plus[t], offset=magnetic?0:3;
    const double *own=u+6*(k*10+nodes[t%24])+offset, *n=geometry+4*(t/6);
    double jump[3];
    for (int c=0;c<3;++c) {
        if (neighbor>=0) {
            double z=medium[5*k+4], zr=medium[5*(neighbor/10)+4];
            jump[c]=(own[c]-u[6*neighbor+offset+c])*(magnetic?z:-zr)/(z+zr);
        } else jump[c]=magnetic?own[c]:0;
    }
    for (int c=0;c<3;++c) {
        int a=(c+1)%3,b=(c+2)%3;
        flux[3*t+c]=n[3]*(n[a]*jump[b]-n[b]*jump[a]);
    }
}

__device__ double trial_rate(int k,int i,int c,int magnetic,const double *diff,
    const double *lift,const double *inverse,const double *medium,
    const double *u,const double *flux)
{
    const double *metric=inverse+9*k;
    int a=(c+1)%3,b=(c+2)%3;
    double rate=0;
    for (int j=0;j<10;++j) {
        const double *v=u+60*k+6*j+(magnetic?0:3), *d=diff+j*10+i;
        double da=metric[a]*d[0]+metric[3+a]*d[100]+metric[6+a]*d[200];
        double db=metric[b]*d[0]+metric[3+b]*d[100]+metric[6+b]*d[200];
        rate+=da*v[b]-db*v[a];
    }
    if (magnetic) rate=-rate;
    for (int j=0;j<24;++j) rate+=lift[10*j+i]*flux[3*j+c];
    return medium[5*k+magnetic]*rate-medium[5*k+2+magnetic]*u[60*k+6*i+3*magnetic+c];
}

__global__ void trial_volume(int count, const double *diff,const double *lift,
    const double *inverse,const double *medium,const double *u,const double *flux,
    double *rhs,int magnetic)
{
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    int k=t/10;
    for (int c=0;c<3;++c)
        rhs[6*t+3*magnetic+c]=trial_rate(k,t%10,c,magnetic,diff,lift,inverse,medium,u,flux+72*k);
}

// Use immutable trial rates to predict both sides without a grid-wide barrier.
// Write corrected rates separately. The constitutive loss uses the original u.
__global__ void trial_backing(int count, const int *nodes, const int *plus,
    const double *geometry,const int *wall,const double *coeff,const double *diff,
    const double *lift,const double *inverse,const double *medium,
    const double *u,const double *trial,double *rhs,int magnetic,double half)
{
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    __shared__ double shared[4][72];
    double *flux=shared[threadIdx.x/32];
    int k=t/32,j=t%32;
    if (j<24) {
        int id=24*k+j, own=10*k+nodes[j], nb=plus[id];
        double a[6],b[6],out[6];
        for(int c=0;c<6;++c) {
            double dt=(c/3==magnetic)?half:0;
            a[c]=u[6*own+c]+dt*trial[6*own+c];
            b[c]=nb>=0?u[6*nb+c]+dt*trial[6*nb+c]:0;
        }
        dg_point_flux(10,id/6,j%6,nb,geometry+4*(id/6),medium,wall,coeff,a,b,out,0,0,0);
        for (int c=0;c<3;++c) flux[3*j+c]=out[3*magnetic+c];
    }
    __syncwarp();
    if (j<30)
        rhs[60*k+6*(j/3)+3*magnetic+j%3]=trial_rate(k,j/3,j%3,magnetic,diff,lift,inverse,medium,u,flux);
}
