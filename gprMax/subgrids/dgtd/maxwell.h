/* Matrix-free Maxwell operators shared by the OpenMP and CUDA implementations. */
#ifndef GPRMAX_DGTD_MAXWELL_H
#define GPRMAX_DGTD_MAXWELL_H
#ifdef __CUDACC__
#define DG_INLINE static __device__ __forceinline__
#else
#define DG_INLINE static inline
#endif

/* One oriented face node. q = -normal x H is the outgoing surface current.
 * E_t + Z q is the outgoing characteristic. The numerical flux preserves it
 * at material jumps and impedance walls. The Yee port prescribes E_t and
 * accepts the interior current through the transpose surface integral. */
DG_INLINE void dg_face(int id, int np, int nf, const int *local_faces,
    const int *plus, const double *faces, const double *medium,
    const int *walls, const double *coeff, const double *state,
    const double *yee, double *flux, double *history, double *scratch, int stage)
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
            star = (outgoing - er + zr*qr) / (z + zr);
        } else if (neighbor <= -3) {
            delta_q[c] = 0;
            delta_e[c] = yee[3*(-3-neighbor)+c] - et;
            continue;
        } else if (neighbor == -2) {
            star = 0;  /* PMC */
        } else {
            const int *wall = walls + 3*face;
            const double *law = coeff + wall[0];
            int order = wall[1], first = wall[2] + 3*j*(order+1) + c;
            double memory = 0;
            if (order) {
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
        flux[6*id+c] = n[3]*delta_q[c];
        flux[6*id+3+c] = n[3]*(n[b]*delta_e[a] - n[a]*delta_e[b]);
    }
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
#endif
