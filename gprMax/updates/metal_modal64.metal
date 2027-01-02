// Binary64 Yee aperture kernels. Complex values are (real, imaginary)
// IEEE encodings. The helper functions perform rounded arithmetic on bits.
#include "soft64.h"

inline ulong2 cscale64(ulong2 a, ulong b) {
    return ulong2(mul64(a.x, b), mul64(a.y, b));
}

inline ulong2 cmul64(ulong2 a, ulong2 b) {
    return ulong2(sub64(mul64(a.x, b.x), mul64(a.y, b.y)),
                  add64(mul64(a.x, b.y), mul64(a.y, b.x)));
}

// Each thread owns one tangential edge and walks the source bases in
// sequence. The final rows supply impressed jumps to the implicit wall
// solve and must not overwrite its held electric field.
kernel void modal_inject64(device const ulong *indices, device const ulong *gain,
                           device const ulong *profiles, device const ulong *weights,
                           device ulong *u, device ulong *v, device ulong *delta,
                           constant uint &first, constant uint &dense, constant uint &count,
                           constant uint &bases, uint i [[thread_position_in_grid]]) {
    ulong index = indices[i];
    ulong value = i < first ? u[index] : (i < dense ? v[index] : 0ul);
    for (uint j = 0; j < bases; ++j) {
        if ((weights[j] << 1) == 0ul) continue;
        ulong a = mul64(gain[i], weights[j]);
        value = add64(value, mul64(a, profiles[ulong(j) * count + i]));
    }
    if (i < first) u[index] = value;
    else if (i < dense) v[index] = value;
    else delta[i - dense] = value;
}

inline ulong midpoint64(device const ulong *field, ulong index, ulong offset) {
    return mul64(0x3fe0000000000000ul, add64(field[index], field[index + offset]));
}

inline ulong2 cross64(ulong2 sum, ulong2 a, ulong b, ulong2 c, ulong d) {
    ulong2 left = cscale64(a, b), right = cscale64(c, d);
    return ulong2(add64(sum.x, sub64(left.x, right.x)),
                  add64(sum.y, sub64(left.y, right.y)));
}

// One thread per frequency, mode and aperture tile. Pair neighbouring
// tangential Yee samples before applying the conjugate dual basis.
kernel void modal_project64(device const ulong2 *index, device const ulong *strides,
                            device const ulong *eu, device const ulong *ev,
                            device const ulong *hu, device const ulong *hv,
                            device const ulong2 *conj_eu, device const ulong2 *conj_ev,
                            device const ulong2 *conj_hu, device const ulong2 *conj_hv,
                            device ulong4 *partial, constant uint &points,
                            constant uint &tiles, constant uint &width,
                            uint i [[thread_position_in_grid]]) {
    ulong2 e(0), h(0);
    uint first = (i % tiles) * width;
    for (uint j = first; j < min(points, first + width); ++j) {
        ulong2 p = index[j];
        ulong k = ulong(i / tiles) * points + j;
        e = cross64(e, conj_hv[k], midpoint64(eu, p.x, strides[1]),
                       conj_hu[k], midpoint64(ev, p.x, strides[0]));
        h = cross64(h, conj_eu[k], midpoint64(hv, p.y, strides[1]),
                       conj_ev[k], midpoint64(hu, p.y, strides[0]));
    }
    partial[i] = ulong4(e, h);
}

// Each frequency owns its phases. All its modes sample the same time level
// before the E(n) and H(n+1/2) oscillators advance by one full step.
kernel void modal_dft64(device const ulong4 *partial, device ulong2 *phases,
                        device ulong2 *electric, device ulong2 *magnetic,
                        constant ulong &efactor, constant ulong &hfactor,
                        constant uint &modes, constant uint &tiles,
                        uint f [[thread_position_in_grid]]) {
    ulong2 ep = phases[3*f], hp = phases[3*f+1], step = phases[3*f+2];
    for (uint m = 0; m < modes; ++m) {
        ulong channel = ulong(f) * modes + m;
        ulong4 sum(0);
        for (uint j = 0; j < tiles; ++j) {
            ulong4 v = partial[channel * tiles + j];
            sum = ulong4(add64(sum.x, v.x), add64(sum.y, v.y),
                         add64(sum.z, v.z), add64(sum.w, v.w));
        }
        ulong2 e = cmul64(cscale64(ep, efactor), sum.xy);
        ulong2 h = cmul64(cscale64(hp, hfactor), sum.zw);
        ulong2 old_e = electric[channel], old_h = magnetic[channel];
        electric[channel] = ulong2(add64(old_e.x, e.x), add64(old_e.y, e.y));
        magnetic[channel] = ulong2(add64(old_h.x, h.x), add64(old_h.y, h.y));
    }
    phases[3*f] = cmul64(ep, step);
    phases[3*f+1] = cmul64(hp, step);
}
