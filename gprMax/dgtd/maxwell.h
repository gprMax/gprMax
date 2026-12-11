/* Matrix-free Maxwell operators shared by the OpenMP and CUDA implementations. */
#ifndef GPRMAX_DGTD_MAXWELL_H
#define GPRMAX_DGTD_MAXWELL_H
#ifdef __CUDACC__
#define DG_INLINE static __device__ __forceinline__
#else
#define DG_INLINE static inline
#endif
DG_INLINE void dg_pml(int id, const int *nodes, const double *rates, const double *state,
                      double *rhs, double *q, double *residual, double a, double b, double dt)
{
    int node = id / 6, c = id % 3, j = 6*nodes[node] + id%6;
    const double *d = rates + 5*node;
    double dy = d[(c+1)%3], dz = d[(c+2)%3];
    /* Apply s/(s+dy) and (s+dx)/(s+dz) to the unattenuated curl.
       This realization is regular even when dy == dz or a stretch vanishes. */
    double first = rhs[j] + d[3 + (id%6)/3]*state[j] - dy*q[2*id];
    double second = first - dz*q[2*id+1];
    rhs[j] += -dy*q[2*id] + (d[c]-dz)*q[2*id+1];
    residual[2*id] = a*residual[2*id] + dt*first;
    residual[2*id+1] = a*residual[2*id+1] + dt*second;
    q[2*id] += b*residual[2*id];
    q[2*id+1] += b*residual[2*id+1];
}

/* One oriented face node. q = -normal x H is the outgoing surface current.
 * E_t + Z q is the outgoing characteristic. The numerical flux preserves it
 * at material jumps and impedance walls. The Yee port prescribes E_t and
 * returns the DG magnetic current through the transpose surface integral. */
DG_INLINE void dg_face_flux(int id, int np, int nf, const int *local_faces,
    const int *plus, const double *faces, const double *medium,
    const int *walls, const double *coeff, const double *state,
    const double *yee, double *out, double *history, double *scratch, int stage)
{
    int face = id / nf, elem = face / 4, j = id % nf;
    int node = elem * np + local_faces[(face % 4) * nf + j];
    const double *u = state + 6 * node, *n = faces + 4 * face;
    double z = medium[5 * elem + 4], delta_e[3], delta_q[3];
    double en = n[0]*u[0] + n[1]*u[1] + n[2]*u[2];
    int neighbor = plus[id];
    if (stage == 5 && (neighbor != -1 || walls[3*face+1] == 0)) return;
    for (int c = 0; c < 3; ++c) {
        int a = (c+1)%3, b = (c+2)%3;
        double et = u[c] - n[c]*en;
        double qm = n[b]*u[3+a] - n[a]*u[3+b];
        double outgoing = et + z*qm, star;
        if (neighbor >= 0) {
            const double *v = state + 6*neighbor;
            double zr = medium[5*(neighbor/np)+4];
            double er = v[c] - n[c]*(n[0]*v[0]+n[1]*v[1]+n[2]*v[2]);
            double qr = n[b]*v[3+a] - n[a]*v[3+b];
            if (walls[3*face] < 0) {
                delta_q[c] = zr / (z + zr) * (qm - qr);
                delta_e[c] = z / (z + zr) * (er - et);
                continue;
            }
            star = (outgoing - er + zr*qr) / (z + zr);
        } else if (neighbor <= -3) {
            delta_e[c] = yee[3*(-3-neighbor)+c] - et;
            delta_q[c] = 0;  /* Alternating trace takes the DG magnetic field. */
            continue;
        } else if (walls[3*face] < 0) {
            delta_q[c] = neighbor == -2 ? qm : 0;
            delta_e[c] = neighbor == -1 ? -et : 0;
            continue;
        } else if (neighbor == -2) {
            star = 0;  /* PMC */
        } else {
            const int *wall = walls + 3*face;
            const double *law = coeff + wall[0];
            int order = wall[1], first = wall[2] + 3*j*(order+1) + c;
            double memory = 0;
            if (order && stage == 6) {
                memory = scratch[first];  /* Interval-mean Cx from dg_ab_wall. */
            } else if (order) {
                if (stage == 0) history[first] = outgoing;
                const double *map = law + 1 + stage*(order+2);
                if (stage == 5) {
                    for (int l = 0; l < order; ++l) {
                        double x = map[order*order+l]*history[first] + map[order*order+order+l]*outgoing;
                        for (int m = 0; m < order; ++m) x += map[l*order+m]*history[first+3+3*m];
                        scratch[first+3+3*l] = x;
                    }
                    for (int l = 0; l < order; ++l) history[first+3+3*l] = scratch[first+3+3*l];
                    continue;
                }
                memory = map[order]*history[first] + map[order+1]*outgoing;
                for (int l = 0; l < order; ++l) memory += map[l]*history[first+3+3*l];
            }
            star = (outgoing - memory) / (z + law[0]);
        }
        delta_q[c] = qm - star;
        delta_e[c] = z * delta_q[c];
    }
    if (stage == 5) return;
    for (int c = 0; c < 3; ++c) {
        int a = (c+1)%3, b = (c+2)%3;
        out[c] = n[3]*delta_q[c];
        out[3+c] = n[3]*(n[b]*delta_e[a] - n[a]*delta_e[b]);
    }
}

DG_INLINE void dg_face(int id, int np, int nf, const int *local_faces,
    const int *plus, const double *faces, const double *medium,
    const int *walls, const double *coeff, const double *state,
    const double *yee, double *flux, double *history, double *scratch, int stage)
{
    dg_face_flux(id, np, nf, local_faces, plus, faces, medium, walls, coeff,
                 state, yee, flux + 6*id, history, scratch, stage);
}

/* Exact ADE memory and endpoint, driven by a quadratic in the outgoing trace.
 * Each thread owns this oriented wall node, including on two-sided sheets. */
DG_INLINE void dg_ab_wall(int id, int np, int nf, const int *local_faces,
    const double *faces, const double *medium, const int *walls, const double *coeff,
    const double *state, const double *past1, const double *past2,
    double *history, double *scratch)
{
    int face = id/nf, elem = face/4, j = id%nf;
    const int *wall = walls + 3*face;
    int order = wall[1];
    if (!order) return;
    int i = 6*(elem*np + local_faces[(face%4)*nf+j]);
    const double *u[3] = {state+i, past1+i, past2+i};
    const double *n = faces+4*face, *mean = coeff+wall[0]+1;
    const double *transition = mean+order+3, *input = transition+order*order;
    for (int c=0; c<3; ++c) {
        int a=(c+1)%3, b=(c+2)%3, first=wall[2]+3*j*(order+1)+c;
        double w[3], memory=0;
        for (int t=0; t<3; ++t) {
            const double *v=u[t];
            w[t]=v[c]-n[c]*(n[0]*v[0]+n[1]*v[1]+n[2]*v[2])
                +medium[5*elem+4]*(n[b]*v[3+a]-n[a]*v[3+b]);
            memory += mean[order+t]*w[t];
        }
        for (int m=0; m<order; ++m) memory += mean[m]*history[first+3+3*m];
        scratch[first]=memory;
        for (int l=0; l<order; ++l) {
            double x=0;
            for (int t=0; t<3; ++t) x += input[3*l+t]*w[t];
            for (int m=0; m<order; ++m) x += transition[l*order+m]*history[first+3+3*m];
            scratch[first+3+3*l]=x;
        }
        for (int l=0; l<order; ++l) history[first+3+3*l]=scratch[first+3+3*l];
    }
}

/* Mean of the nodal quadratic over a local step, or either half of a slow step. */
DG_INLINE double dg_ab_mean(double u, double past1, double past2, int phase)
{
    if (phase == 1) return (17*u-7*past1+2*past2)/12;
    if (phase == 2) return (29*u-25*past1+8*past2)/12;
    return (23*u-16*past1+5*past2)/12;
}

/* Interval-mean coordinate stretch. Each tetrahedron owns its PML history and
 * advances it at the same rate as its Maxwell fields. */
DG_INLINE void dg_ab_pml(int i, const int *ids, const int *nodes, const double *rates,
    const double *mean, double *rhs, double *q, double *q1, double *q2, double dt)
{
    int id=ids[i], node=id/6, c=id%3, j=6*nodes[node]+id%6;
    const double *d=rates+5*node;
    int v=2*id, w=v+1;
    double mv=dg_ab_mean(q[v],q1[v],q2[v],0), mw=dg_ab_mean(q[w],q1[w],q2[w],0);
    double dy=d[(c+1)%3], dz=d[(c+2)%3];
    double first=rhs[j]+d[3+(id%6)/3]*mean[j]-dy*mv;
    double second=first-dz*mw;
    rhs[j] += -dy*mv+(d[c]-dz)*mw;
    q2[v]=q1[v]; q1[v]=q[v]; q[v]+=dt*first;
    q2[w]=q1[w]; q1[w]=q[w]; q[w]+=dt*second;
}

/* One DG volume node. Only reference differentiation and lift matrices are
 * stored. Affine metrics and constitutive coefficients are per tetrahedron. */
DG_INLINE void dg_volume(int id, int np, int nf, const double *diff,
    const double *lift, const double *inverse, const double *medium,
    const double *state, const double *flux, double *rhs)
{
    int elem = id / np, i = id % np;
    const double *inv = inverse + 9*elem, *mat = medium + 5*elem;
    double val[6] = {0,0,0,0,0,0};
    for (int j = 0; j < np; ++j) {
        double grad[3];
        for (int c = 0; c < 3; ++c)
            grad[c] = inv[c]*diff[i*np+j] + inv[3+c]*diff[(np+i)*np+j]
                    + inv[6+c]*diff[(2*np+i)*np+j];
        const double *u = state + 6*(elem*np+j);
        for (int c = 0; c < 3; ++c) {
            int a = (c+1)%3, b = (c+2)%3;
            val[c] += grad[a]*u[3+b] - grad[b]*u[3+a];
            val[3+c] += grad[b]*u[a] - grad[a]*u[b];
        }
    }
    for (int f = 0; f < 4; ++f) {
        for (int j = 0; j < nf; ++j) {
            double weight = lift[(f*np+i)*nf+j];
            const double *v = flux + 6*((4*elem+f)*nf+j);
            for (int c = 0; c < 6; ++c)
                val[c] += weight*v[c];
        }
    }
    for (int c = 0; c < 3; ++c) {
        rhs[6*id+c] = mat[0]*val[c] - mat[2]*state[6*id+c];
        rhs[6*id+3+c] = mat[1]*val[3+c] - mat[3]*state[6*id+3+c];
    }
}
// Each thread owns one active DG field component and its polarization histories.
/* During a Verlet shear the opposite field is fixed. Use a local midpoint
 * solve for the field and every pole on this axis, eliminating the pole
 * increments before solving the single scalar field equation. */
DG_INLINE void dg_bulk_verlet(int i, int n, int poles, const int *ids, const double *k,
                              const double *state, double *rhs, double *aux, double dt)
{
    const int j = ids[i];
    const double field = state[j];
    double rate = k[0] * rhs[j] + k[1] * field;
    for (int m = 0; m < poles; ++m) {
        const int l = 2*m*n + i;
        const double *c = k + 3 + 6*m;
        rate -= c[0]*field + c[1]*aux[l] + c[2]*aux[l+n];
    }
    rhs[j] = rate * k[2];
    const double midpoint = field + 0.5*dt*rhs[j];
    for (int m = 0; m < poles; ++m) {
        const int l = 2*m*n + i;
        const double *c = k + 3 + 6*m;
        const double p = aux[l], u = aux[l+n];
        aux[l]   += dt * (c[0]*midpoint + c[1]*p + c[2]*u);
        aux[l+n] += dt * (c[3]*midpoint + c[4]*p + c[5]*u);
    }
}

DG_INLINE void dg_bulk_rk(int i, int n, int poles, const int* ids, const double* k,
                        const double* state, double* rhs, double* aux, double* res,
                        double a,double b,double dt)
{
    int j=ids[i];
    double e=state[j], r=k[0]*rhs[j]+k[1]*e;
    for (int m=0; m<poles; ++m) {
        int l=(2*m)*n+i;
        const double* c=k+2+6*m;
        double p=aux[l], u=aux[l+n];
        double dp=c[0]*e+c[1]*p+c[2]*u, du=c[3]*e+c[4]*p+c[5]*u;
        r-=dp;
        res[l]=a*res[l]+dt*dp; res[l+n]=a*res[l+n]+dt*du;
        aux[l]+=b*res[l]; aux[l+n]+=b*res[l+n];
    }
    rhs[j]=r;
}

DG_INLINE void dg_bulk_ab(int i, int n,int poles,const int* ids,const double* k,
                        const double* mean,double* rhs,double* aux,double* old,
                        double* older,double dt)
{
    int j=ids[i];
    double e=mean[j],r=k[0]*rhs[j]+k[1]*e;
    for (int m=0;m<poles;++m) {
        int l=2*m*n+i, h=l+n;
        const double* c=k+2+6*m;
        double p=(23*aux[l]-16*old[l]+5*older[l])/12;
        double u=(23*aux[h]-16*old[h]+5*older[h])/12;
        double dp=c[0]*e+c[1]*p+c[2]*u,du=c[3]*e+c[4]*p+c[5]*u;
        r-=dp;
        older[l]=old[l]; older[h]=old[h]; old[l]=aux[l]; old[h]=aux[h];
        aux[l]+=dt*dp; aux[h]+=dt*du;
    }
    rhs[j]=r;
}
#endif
