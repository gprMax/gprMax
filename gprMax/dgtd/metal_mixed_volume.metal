// Affine tetrahedra. RK can read binary32 traces and volume fields
// directly, while AB interval means are already binary64. Geometry,
// material coefficients, fluxes and rates use binary64 in both cases.
#include "soft64.h"

inline ulong mixed_normal(device const ulong *n, device const uint *u)
{
    ulong x = mul64(n[0], from32(u[0]));
    ulong y = mul64(n[1], from32(u[1]));
    return add64(add64(x, y), mul64(n[2], from32(u[2])));
}

inline ulong mixed_current(device const ulong *n, device const uint *u, int a, int b)
{
    return sub64(mul64(n[b], from32(u[3 + a])), mul64(n[a], from32(u[3 + b])));
}

// dg_point_flux with a static impedance. One lane owns all components of
// a face node and reuses the normal projection in the tangential jump.
kernel void mixed_tet_faces32(device const int *elements, device const int *nodes,
                              device const int *plus, device const ulong *geometry,
                              device const ulong *medium, device const int *walls,
                              device const ulong *reciprocal, device const uint *fields,
                              device ulong *flux, uint gid [[thread_position_in_grid]])
{
    int k = elements[gid / (4 * nf)], local = gid % (4 * nf);
    int id = 4 * nf * k + local, face = id / nf, other = plus[id];
    device const ulong *n = geometry + 4 * face;
    device const uint *u = fields + 6 * (k * np + nodes[local]);
    device const uint *v = other >= 0 ? fields + 6 * other : u;
    ulong z = medium[5 * k + 4], zr = other >= 0 ? medium[5 * (other / np) + 4] : 0;
    ulong en = mixed_normal(n, u), vn = other >= 0 ? mixed_normal(n, v) : 0;
    ulong weight = reciprocal[face], de[3];
    bool centered = walls[face] < 0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 3; ++c) {
        int a = (c + 1) % 3, b = (c + 2) % 3;
        ulong et = sub64(from32(u[c]), mul64(n[c], en));
        ulong q = mixed_current(n, u, a, b), dq;
        if (other >= 0) {
            ulong er = sub64(from32(v[c]), mul64(n[c], vn));
            ulong qr = mixed_current(n, v, a, b);
            if (centered) {
                dq = mul64(mul64(zr, weight), sub64(q, qr));
                de[c] = mul64(mul64(z, weight), sub64(er, et));
            } else {
                ulong outgoing = add64(et, mul64(z, q));
                ulong jump = add64(sub64(outgoing, er), mul64(zr, qr));
                dq = sub64(q, mul64(weight, jump));
                de[c] = mul64(z, dq);
            }
        } else if (centered) {
            dq = other == -2 ? q : 0;
            de[c] = other == -1 ? sub64(0, et) : 0;
        } else {
            ulong outgoing = add64(et, mul64(z, q));
            dq = other == -2 ? q : sub64(q, mul64(weight, outgoing));
            de[c] = mul64(z, dq);
        }
        flux[6 * id + c] = mul64(n[3], dq);
    }
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 3; ++c) {
        int a = (c + 1) % 3, b = (c + 2) % 3;
        ulong dh = sub64(mul64(n[b], de[a]), mul64(n[a], de[b]));
        flux[6 * id + 3 + c] = mul64(n[3], dh);
    }
}

inline ulong mixed_gradient(device const ulong *inverse, int axis, device const ulong *diff)
{
    ulong r = mul64(inverse[axis], diff[0]);
    ulong s = mul64(inverse[3 + axis], diff[np * np]);
    ulong t = mul64(inverse[6 + axis], diff[2 * np * np]);
    return add64(add64(r, s), t);
}

inline ulong mixed_read(ulong x) { return x; }
inline ulong mixed_read(uint x) { return from32(x); }

template <typename Word>
inline void mixed_volume(device const int *elements, device const ulong *diff,
                         device const ulong *lift, device const ulong *inverse,
                         device const ulong *medium, device const Word *fields,
                         device const ulong *flux, device ulong *rhs, uint gid)
{
    int k = elements[gid / (3 * np)], node = gid / 3 % np, c = gid % 3;
    int a = (c + 1) % 3, b = (c + 2) % 3;
    device const ulong *metric = inverse + 9 * k;
    ulong e = 0, h = 0;
    // mapped.py transposes reference tables for contiguous receiver rows.
    // Preserve dg_volume's summation order through the two opposite curls.
    #pragma clang loop unroll(disable)
    for (int j = 0; j < np; ++j) {
        device const ulong *col = diff + j * np + node;
        ulong da = mixed_gradient(metric, a, col);
        ulong db = mixed_gradient(metric, b, col);
        device const Word *u = fields + 6 * (k * np + j);
        e = add64(e, sub64(mul64(da, mixed_read(u[3 + b])), mul64(db, mixed_read(u[3 + a]))));
        h = add64(h, sub64(mul64(db, mixed_read(u[a])), mul64(da, mixed_read(u[b]))));
    }
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 4 * nf; ++j) {
        ulong weight = lift[j * np + node];
        int q = 6 * (k * 4 * nf + j) + c;
        e = add64(e, mul64(weight, flux[q]));
        h = add64(h, mul64(weight, flux[q + 3]));
    }
    device const ulong *mat = medium + 5 * k;
    int i = 6 * (k * np + node) + c;
    rhs[i] = sub64(mul64(mat[0], e), mul64(mat[2], mixed_read(fields[i])));
    rhs[i + 3] = sub64(mul64(mat[1], h), mul64(mat[3], mixed_read(fields[i + 3])));
}

kernel void mixed_tet_volume(device const int *elements, device const ulong *diff,
                             device const ulong *lift, device const ulong *inverse,
                             device const ulong *medium, device const ulong *fields,
                             device const ulong *flux, device ulong *rhs,
                             uint gid [[thread_position_in_grid]])
{
    mixed_volume(elements, diff, lift, inverse, medium, fields, flux, rhs, gid);
}

kernel void mixed_tet_volume32(device const int *elements, device const ulong *diff,
                               device const ulong *lift, device const ulong *inverse,
                               device const ulong *medium, device const uint *fields,
                               device const ulong *flux, device ulong *rhs,
                               uint gid [[thread_position_in_grid]])
{
    mixed_volume(elements, diff, lift, inverse, medium, fields, flux, rhs, gid);
}
