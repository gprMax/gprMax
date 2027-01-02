// Rotate component axes cyclically. At a magnetic node the own-axis wall
// planes participate in 3D, as required for PMC ghost nodes.
#include "soft64.h"

kernel void yee_curl64(device const uint *ids, device const ulong *coeff,
                       device ulong *target, device const ulong *v, device const ulong *w,
                       constant int &nx, constant int &ny, constant int &nz,
                       constant int &c, constant int &electric, constant int &planar,
                       uint i [[thread_position_in_grid]])
{
    int a = (c + 1) % 3, b = (c + 2) % 3;
    int3 n(nx, ny, nz);
    int3 stride((ny + 1) * (nz + 1), nz + 1, 1);
    int3 p(int(i) / stride.x, (int(i) / stride.y) % (ny + 1), int(i) % (nz + 1));
    if (p[a] >= n[a] || p[b] >= n[b]) return;
    if (electric) {
        if (!p[a] || !p[b] || p[c] >= n[c]) return;
    } else if (planar && (!p[c] || p[c] >= n[c])) {
        return;
    }
    ulong plane = ulong(nx + 1) * stride.x;
    device const ulong *m = coeff + 5ul * ids[plane * (electric ? c : c + 3) + i];
    ulong u = mul64(m[0], target[i]);
    if (electric) {
        u = add64(u, mul64(m[1 + a], sub64(v[i], v[i - stride[a]])));
        u = sub64(u, mul64(m[1 + b], sub64(w[i], w[i - stride[b]])));
    } else {
        u = sub64(u, mul64(m[1 + a], sub64(v[i + stride[a]], v[i])));
        u = add64(u, mul64(m[1 + b], sub64(w[i + stride[b]], w[i])));
    }
    target[i] = u;
}
