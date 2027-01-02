/* Matrix-free Maxwell operators shared by the OpenMP and CUDA implementations. */
#ifndef GPRMAX_DGTD_MAXWELL_H
#define GPRMAX_DGTD_MAXWELL_H
/* P6 has binomial(6+3, 3) = 84 nodes. Keep in sync with MAX_FIELD_ORDER. */
#define DG_MAX_TET_NODES 84
#define DG_MAX_TET_FACE_NODES 28
#ifdef __CUDACC__
#define DG_INLINE static __device__ __forceinline__
#else
#define DG_INLINE static inline
#endif
DG_INLINE double dg_ab_mean(double u, double past1, double past2, int ratio, int phase)
{
    if (ratio == 1) return (23*u-16*past1+5*past2)/12;
    // Mean of the quadratic through samples at 0, -1 and -2 on
    // [phase/ratio, (phase+1)/ratio], in units of the donor step.
    double t = (phase + 0.5) / ratio;
    double t2 = (phase * (phase + 1) + 1.0/3.0) / (ratio * ratio);
    return u + t*(u-past1) + 0.5*(t2+t)*(u-2*past1+past2);
}

/* For RK, past is the low-storage residual. For AB, past and older
 * hold the preceding two samples on the same time tier as this cell. */
DG_INLINE double dg_pml_value(int p, const double *q, const double *past,
                              const double *older, int ab)
{
    return ab ? dg_ab_mean(q[p],past[p],older[p],1,0) : q[p];
}

DG_INLINE void dg_pml_advance(int p, double rate, double *q, double *past,
    double *older, int ab, double a, double b, double dt)
{
    if (ab) {
        older[p] = past[p];
        past[p] = q[p];
        q[p] += dt*rate;
    } else if (dt) {
        past[p] = a*past[p] + dt*rate;
        q[p] += b*past[p];
    }
}

DG_INLINE double dg_pml_product(int n, const double *matrices, int offset,
                                int i, const double *v)
{
    double sum = 0;
    /* GPU threads for neighboring output nodes read a matrix column.
       On CPU, store each row contiguously for the inner product. */
#ifdef __CUDACC__
    for (int j = 0; j < n; ++j) sum += matrices[offset+n*j+i]*v[6*j];
#else
    for (int j = 0; j < n; ++j) sum += matrices[offset+n*i+j]*v[6*j];
#endif
    return sum;
}

/* v' = r - (D_y+D_z)v - w, w' = D_yz v. Only v is shared between
 * nodes, so one local copy lets us advance both histories in place. */
DG_INLINE void dg_pml_node(int i, int n, int k, int start_node,
    const double *loss, const int *offsets, const double *matrices,
    const double *state, double *rhs, const double *local_v, double *q,
    double *past, double *older, int ab, double a, double b, double dt)
{
    int c = i%3, node = i/6, j = 6*start_node+i, p = 12*n*k+i;
    const int *d = offsets + 6*k;
    const double *v = local_v + i%6;
    double gamma = loss[2*k+(i%6)/3]*state[j];
    double dv = rhs[j] + gamma - dg_pml_value(p+6*n,q,past,older,ab);
    double axial = 0, dw = 0;
    for (int l=0; l<3; ++l) {
        if (d[l] < 0) continue;
        double term = dg_pml_product(n,matrices,d[l],node,v);
        if (l == c) axial = term;
        else dv -= term;
    }
    if (d[c+3] >= 0) dw = dg_pml_product(n,matrices,d[c+3],node,v);
    rhs[j] = dv + axial - gamma;
    dg_pml_advance(p,dv,q,past,older,ab,a,b,dt);
    dg_pml_advance(p+6*n,dw,q,past,older,ab,a,b,dt);
}

#ifndef __CUDACC__
DG_INLINE void dg_pml_cell(int k, int n, int start,
    const double *loss, const int *offsets, const double *matrices,
    const double *state, double *rhs, double *q, double *past, double *older,
    int ab, double a, double b, double dt)
{
    double v[6*DG_MAX_TET_NODES];
    for (int i=0; i<6*n; ++i) v[i] = dg_pml_value(12*n*k+i,q,past,older,ab);
    for (int i=0; i<6*n; ++i)
        dg_pml_node(i,n,k,start,loss,offsets,matrices,state,rhs,v,q,past,older,ab,a,b,dt);
}
#endif

/* Solve for y = D v_mid in the axial PML of a modal port. All nodal
 * curls must remain available for the duration of this matrix product. */
DG_INLINE void dg_verlet_pml(int id, int n, int axis, const int *elements,
    const double *loss, const double *d, const double *state, const double *rhs,
    const double *q, double *y, int magnetic, const double *transverse, double half_step)
{
    int i = id%n, c = (id/n)%3, k = id/(3*n), comp = 3*magnetic+c;
    int j = 6*n*elements[k] + comp, p = n*(6*k+comp);
    const double *row = (c == axis ? d : transverse) + n*(n*k+i);
    double gamma = loss[2*k+magnetic], sum = 0;
    for (int l = 0; l < n; ++l) {
        double r = rhs[j+6*l] + gamma*state[j+6*l];
        sum += row[l]*(q[p+l]+half_step*r);
    }
    y[id] = sum;
}

DG_INLINE void dg_verlet_pml_apply(int id, int n, int axis, const int *elements,
    const double *loss, const double *state, double *rhs, double *q,
    const double *y, int magnetic, double step)
{
    int i = id%n, c = (id/n)%3, k = id/(3*n), comp = 3*magnetic+c;
    int j = 6*(n*elements[k]+i) + comp, p = n*(6*k+comp)+i;
    double r = rhs[j] + loss[2*k+magnetic]*state[j];
    if (c == axis) {
        rhs[j] += y[id];
        q[p] += step*r;
    } else {
        rhs[j] -= y[id];
        q[p] += step*(r-y[id]);
    }
}

/* One of the two tangential current components at a fitted wall node.
 * The trial reads L*x/Z0. Commit F*x+G*q only after the field solve. */
DG_INLINE void dg_verlet_wall(int i, const int *rows, const double *maps,
    double *current, double *state, double *scratch, int commit)
{
    const int j = rows[3*i], k = rows[3*i+2];
    const double *law = maps + rows[3*i+1];
    const int n = (int)law[0];
    if (!commit) {
        for (int l=0; l<n; ++l) current[j] += law[1+l] * state[k+l];
        return;
    }
    const double *g = law+1+n, *f = g+n;
    for (int l=0; l<n; ++l) {
        double x = g[l]*current[j];
        for (int m=0; m<n; ++m) x += f[l*n+m]*state[k+m];
        scratch[k+l] = x;
    }
    for (int l=0; l<n; ++l) state[k+l] = scratch[k+l];
}

/* One oriented face node. q = -normal x H is the outgoing surface current.
 * E_t + Z q is the outgoing characteristic. The numerical flux preserves it
 * at material jumps and impedance walls. The Yee port prescribes E_t and
 * returns the DG magnetic current through the transpose surface integral. */
DG_INLINE void dg_point_flux(int np, int face, int j, int neighbor, const double *n,
    const double *medium, const int *walls, const double *coeff, const double *u,
    const double *v, double *out, double *history, double *scratch, int stage)
{
    double z = medium[5 * (face / 4) + 4], delta_e[3], delta_q[3];
    double en = n[0]*u[0] + n[1]*u[1] + n[2]*u[2];
    if (stage == 5 && (neighbor != -1 || walls[3*face+1] == 0)) return;
    for (int c = 0; c < 3; ++c) {
        int a = (c+1)%3, b = (c+2)%3;
        double et = u[c] - n[c]*en;
        double qm = n[b]*u[3+a] - n[a]*u[3+b];
        double outgoing = et + z*qm, star;
        if (neighbor >= 0) {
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
            delta_e[c] = v[c] - et;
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

DG_INLINE void dg_face_flux(int id, int np, int nf, const int *local_faces,
    const int *plus, const double *faces, const double *medium,
    const int *walls, const double *coeff, const double *state,
    const double *yee, double *out, double *history, double *scratch, int stage)
{
    int face = id / nf, j = id % nf, neighbor = plus[id];
    int node = face / 4 * np + local_faces[(face % 4) * nf + j];
    const double *v = neighbor >= 0 ? state + 6*neighbor :
                      (neighbor <= -3 ? yee + 3*(-3-neighbor) : state);
    dg_point_flux(np, face, j, neighbor, faces+4*face, medium, walls, coeff,
                  state+6*node, v, out, history, scratch, stage);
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
DG_INLINE void dg_ab_point(int face, int j, const double *n, const double *medium,
    const int *walls, const double *coeff, const double *state, const double *past1,
    const double *past2, double *history, double *scratch)
{
    int elem = face/4;
    const int *wall = walls + 3*face;
    int order = wall[1];
    if (!order) return;
    const double *u[3] = {state, past1, past2};
    const double *mean = coeff+wall[0]+1;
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

DG_INLINE void dg_ab_wall(int id, int np, int nf, const int *local_faces,
    const double *faces, const double *medium, const int *walls, const double *coeff,
    const double *state, const double *past1, const double *past2,
    double *history, double *scratch)
{
    int face = id/nf, j = id%nf;
    int i = 6*(face/4*np + local_faces[(face%4)*nf+j]);
    dg_ab_point(face, j, faces+4*face, medium, walls, coeff, state+i,
                past1+i, past2+i, history, scratch);
}

/* A curved face is sampled in physical quadrature space. The shared Riemann
 * solver and the wall ADE see the true normal and own one state per point. */
DG_INLINE void dg_mapped_face(int id, int np, int nf, int nq, const int *rows,
    const int *cells, const int *nodes, const int *plus, const double *basis,
    const double *normal, const double *medium, const int *walls, const double *coeff,
    const double *mean, const double *yee, double *flux, double *history, double *scratch,
    const double *state, const double *past1, const double *past2, int stage)
{
    int r=rows[id/(4*nq)], f=(id/nq)%4, q=id%nq, k=cells[r], face=4*k+f;
    int packed=4*r+f, pos=packed*nq+q;
    int nb=plus[packed*nf];
    int dynamic = walls[3*face+1] != 0;
    if (stage==5 && !dynamic) return;
    const double *n=normal+4*pos;
    double u[6]={0}, v[6]={0}, h[3][6]={{0}};
    for (int j=0; j<nf; ++j) {
        int i=6*(k*np+nodes[packed*nf+j]), neighbor=plus[packed*nf+j];
        double w=basis[q*nf+j];
        for (int c=0; c<6; ++c) {
            u[c]+=w*mean[i+c];
            if (nb>=0) v[c]+=w*mean[6*neighbor+c];
            else if (nb<=-3 && c<3) v[c]+=w*yee[3*(-3-neighbor)+c];
            if (dynamic && stage==6) {
                h[0][c]+=w*state[i+c];
                h[1][c]+=w*past1[i+c];
                h[2][c]+=w*past2[i+c];
            }
        }
    }
    if (dynamic && stage==6)
        dg_ab_point(face,q,n,medium,walls,coeff,h[0],h[1],h[2],history,scratch);
    dg_point_flux(np,face,q,nb,n,medium,walls,coeff,u,v,flux+6*pos,history,scratch,stage);
}

/* Derivatives contain M_K^{-1} S_K. The general lift acts on quadrature
 * fluxes. For centered traces, integrate the oriented normal times the
 * polynomial jump once during assembly and apply a cross product below. */
DG_INLINE void dg_mapped_volume(int id, int np, int nf, int nq, const int *rows,
    const int *cells, const int *nodes, const int *plus, const double *gradient,
    const double *lift, const double *medium, const double *state, const double *yee,
    const double *flux, double *rhs)
{
    int r=rows[id/np], i=id%np, k=cells[r];
    const double *mat=medium+5*k, *field=state+6*k*np;
    double val[6]={0};
    for (int j=0; j<np; ++j) {
        const double *g=gradient+3*((r*np+j)*np+i), *u=field+6*j;
        for (int c=0; c<3; ++c) {
            int a=(c+1)%3,b=(c+2)%3;
            val[c]+=g[a]*u[3+b]-g[b]*u[3+a];
            val[3+c]+=g[b]*u[a]-g[a]*u[b];
        }
    }
    if (nq) {
        for (int j=0; j<4*nq; ++j) {
            double w=lift[(4*nq*r+j)*np+i];
            for (int c=0; c<6; ++c) val[c]+=w*flux[6*(4*nq*r+j)+c];
        }
    } else {
        for (int j=0; j<4*nf; ++j) {
            const double *g=lift+3*((4*nf*r+j)*np+i), *u=field+6*nodes[j];
            int other=plus[k*4*nf+j];
            double de[3], dh[3];
            if (other>=0) {
                const double *v=state+6*other;
                double z=mat[4], zr=medium[5*(other/np)+4];
                for (int c=0;c<3;++c) {
                    dh[c]=zr/(z+zr)*(v[c+3]-u[c+3]);
                    de[c]=z/(z+zr)*(u[c]-v[c]);
                }
            } else {
                for (int c=0;c<3;++c) {
                    dh[c]=other==-2 ? -u[c+3] : 0;
                    de[c]=other==-2 ? 0 : u[c]-(other<=-3 ? yee[3*(-3-other)+c] : 0);
                }
            }
            for (int c=0; c<3; ++c) {
                int a=(c+1)%3,b=(c+2)%3;
                val[c]+=g[a]*dh[b]-g[b]*dh[a];
                val[3+c]+=g[a]*de[b]-g[b]*de[a];
            }
        }
    }
    for (int c=0;c<6;++c)
        rhs[6*(k*np+i)+c]=mat[c/3]*val[c]-mat[2+c/3]*field[6*i+c];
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
