// One ulong per binary64 value. Packed addresses span the three ordinary
// field arrays followed by the side samples of a split impedance surface.
#include "soft64.h"

inline device ulong *target64(ulong p, ulong n, device ulong *x, device ulong *y,
                              device ulong *z, device ulong *extra)
{
    if (p < n) return x + p;
    if (p < 2 * n) return y + (p - n);
    if (p < 3 * n) return z + (p - 2 * n);
    return extra + (p - 3 * n);
}

inline ulong sample64(ulong p, ulong n, device const ulong *x, device const ulong *y,
                      device const ulong *z, device const ulong *extra)
{
    if (p < n) return x[p];
    if (p < 2 * n) return y[p - n];
    if (p < 3 * n) return z[p - 2 * n];
    return extra[p - 3 * n];
}

kernel void split_magnetic64(
    constant ulong &stride, device const ulong *targets, device const ulong *factors,
    device const ulong *sources, device const ulong *weights,
    device const ulong *extra_e, device ulong *extra_h,
    device const ulong *ex, device const ulong *ey, device const ulong *ez,
    device ulong *hx, device ulong *hy, device ulong *hz, uint i [[thread_position_in_grid]])
{
    device ulong *h = target64(targets[i], stride, hx, hy, hz, extra_h);
    ulong value = mul64(factors[i], *h);
    // Four incident edges, up to two signed terms per correction.
    for (ulong j = 8ul * i; j < 8ul * (i + 1); ++j) {
        if ((weights[j] << 1) == 0) continue;
        ulong e = sample64(sources[j], stride, ex, ey, ez, extra_e);
        value = add64(value, mul64(e, weights[j]));
    }
    *h = value;
}

inline ulong real_product64(ulong2 a, ulong2 b)
{
    return sub64(mul64(a.x, b.x), mul64(a.y, b.y));
}

kernel void impedance_electric64(
    constant ulong &stride, device const ulong *electric, device const int4 *ranges,
    device const ulong2 *runtime, device const ulong *magnetic, device const ulong *weights,
    device const int2 *ports, device const ulong2 *admittance,
    device const int2 *models, device const ulong2 *fq, device ulong *y,
    device const int *offsets, device const ulong2 *poles, device ulong2 *polarization,
    device ulong *extra_e, device const ulong *extra_h,
    device ulong *ex, device ulong *ey, device ulong *ez,
    device const ulong *hx, device const ulong *hy, device const ulong *hz,
    uint i [[thread_position_in_grid]])
{
    device ulong *e = target64(electric[i], stride, ex, ey, ez, extra_e);
    ulong old = *e;
    // The CPU's compiled edge record holds (H start, H count, port start, port count).
    int4 r = ranges[i];
    ulong circulation = 0;
    for (int j = r.x; j < r.x + r.y; ++j) {
        ulong h = sample64(magnetic[j], stride, hx, hy, hz, extra_h);
        circulation = add64(circulation, mul64(weights[j], h));
    }
    ulong rhs = add64(mul64(runtime[i].x, old), circulation);
    ulong history[2] = {};
    for (int k = 0; k < r.w; ++k) {
        int p = r.z + k;
        int2 port = ports[p];
        int order = models[port.x].x;
        for (int j = 0; j < order; ++j)
            history[k] = add64(history[k], y[port.y + j]);
        rhs = sub64(rhs, mul64(admittance[p].x, history[k]));
    }
    int first = offsets[i], stop = offsets[i + 1];
    for (int j = first; j < stop; ++j)
        rhs = sub64(rhs, real_product64(poles[3ul * j + 2], polarization[j]));
    ulong next = mul64(rhs, runtime[i].y);
    *e = next;

    // Complex bulk histories use three pairs of coefficients (F, B, C).
    ulong difference = sub64(old, next);
    for (int j = first; j < stop; ++j) {
        ulong2 f = poles[3ul * j], b = poles[3ul * j + 1], v = polarization[j];
        ulong real = real_product64(f, v);
        ulong imag = add64(mul64(f.y, v.x), mul64(f.x, v.y));
        polarization[j] = ulong2(add64(real, mul64(b.x, difference)),
                                 add64(imag, mul64(b.y, difference)));
    }
    ulong midpoint = mul64(0x3fe0000000000000ul, add64(old, next));
    for (int k = 0; k < r.w; ++k) {
        int p = r.z + k;
        int2 port = ports[p], model = models[port.x];
        ulong current = mul64(sub64(midpoint, history[k]), admittance[p].y);
        for (int j = 0; j < model.x; ++j) {
            ulong2 coeff = fq[model.y + j];
            int index = port.y + j;
            y[index] = add64(mul64(coeff.x, y[index]), mul64(coeff.y, current));
        }
    }
}
