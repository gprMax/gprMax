#include "soft64.h"

// Fields and low-storage RK residuals are binary32. Form each increment
// before rounding either output, including a hard constraint in working.
kernel void mixed_stage64(device uint *fields, device uint *residual,
                          device const ulong *rhs, device ulong *working,
                          constant int &use_working, constant ulong &a,
                          constant ulong &b, constant ulong &dt,
                          uint i [[thread_position_in_grid]])
{
    ulong x = use_working ? working[i] : from32(fields[i]);
    ulong r = add64(mul64(dt, rhs[i]), mul64(a, from32(residual[i])));
    fields[i] = to32(add64(x, mul64(b, r)));
    residual[i] = to32(r);
    if (use_working) working[i] = from32(fields[i]);
}

kernel void mixed_rows64(device const int *ptr, device const int *idx,
                         device const ulong *weights, device const uint *fields,
                         device const ulong *bias, device ulong *rhs,
                         constant int &use_bias, uint i [[thread_position_in_grid]])
{
    ulong sum = 0;
    for (int j = ptr[i]; j < ptr[i + 1]; ++j)
        sum = add64(sum, mul64(weights[j], from32(fields[idx[j]])));
    rhs[i] = use_bias ? add64(sum, bias[i]) : sum;
}

inline ulong polynomial64(ulong u, ulong v, ulong w, ulong t, ulong c)
{
    ulong d1 = sub64(u, v);
    ulong d2 = add64(sub64(u, add64(v, v)), w);
    return add64(add64(u, mul64(t, d1)), mul64(c, d2));
}

kernel void mixed_planar_ab64(device const int *ids, device uint *fields,
                              device const ulong *rhs, device ulong *previous,
                              device ulong *older, constant ulong &t,
                              constant ulong &c, constant ulong &dt, constant int &save,
                              uint i [[thread_position_in_grid]])
{
    ulong rate = polynomial64(rhs[i], previous[i], older[i], t, c);
    int j = ids[i];
    fields[j] = to32(add64(from32(fields[j]), mul64(dt, rate)));
    if (save) { older[i] = previous[i]; previous[i] = rhs[i]; }
}

kernel void mixed_predict64(device const int *ids, device const ulong *state,
                            device const uint *previous, device const uint *older,
                            device ulong *mean, device const uint *fields,
                            constant int &use_working, constant ulong &t, constant ulong &c,
                            uint i [[thread_position_in_grid]])
{
    int k = ids[i];
    ulong u = use_working ? state[k] : from32(fields[k]);
    mean[k] = polynomial64(u, from32(previous[k]), from32(older[k]), t, c);
}

kernel void mixed_advance64(device const int *ids, device ulong *state, device uint *fields,
                            device uint *previous, device uint *older, device const ulong *rhs,
                            constant int &use_working, constant ulong &dt,
                            uint i [[thread_position_in_grid]])
{
    int k = ids[i];
    older[k] = previous[k];
    ulong u = use_working ? state[k] : from32(fields[k]);
    previous[k] = to32(u);
    if (dt) {
        fields[k] = to32(add64(u, mul64(dt, rhs[k])));
        if (use_working) state[k] = from32(fields[k]);
    }
}

kernel void dgtd_stage64(device ulong *fields, device ulong *residual,
                         device const ulong *rhs, constant ulong &a,
                         constant ulong &b, constant ulong &dt,
                         uint i [[thread_position_in_grid]])
{
    ulong r = add64(mul64(a, residual[i]), mul64(dt, rhs[i]));
    residual[i] = r;
    fields[i] = add64(fields[i], mul64(b, r));
}

kernel void dgtd_rows64(device const int *ptr, device const int *idx,
                        device const ulong *weights, device const ulong *fields,
                        device const ulong *bias, device ulong *rhs,
                        constant int &use_bias, uint i [[thread_position_in_grid]])
{
    ulong sum = 0;
    for (int j = ptr[i]; j < ptr[i + 1]; ++j)
        sum = add64(sum, mul64(weights[j], fields[idx[j]]));
    rhs[i] = use_bias ? add64(sum, bias[i]) : sum;
}
