// Each image reuses its physical element's interpolation rows. The parity
// already accounts for reflecting the outward normal with the surface.
#include <metal_stdlib>
using namespace metal;

kernel void dgtd_time_trace(device const int *pairs, device const int *ids,
                            device const float *impedance, device const float *basis,
                            device const float *gradient, device const int *parity,
                            device const packed_float3 *normals, device atomic_uint *invalid,
                            constant int &count, constant int &physical, constant int &nodes,
                            constant int &receivers,
                            constant int &far, constant int &subgrid, device const float *field,
                            device float *values, device float *derivatives,
                            device packed_float3 *electric, device packed_float3 *magnetic,
                            uint i [[thread_position_in_grid]])
{
    int row = i % physical;
    device const int *signs = parity + 6 * (i / physical);
    int pair = pairs[row];
    device const int *offsets = ids + pair * nodes * (receivers ? 1 : 2);
    float x[6] = {}, dx[6] = {};
    for (int a = 0; a < nodes; ++a) {
        int pos = row * nodes + a;
        for (int c = 0; c < 6; ++c) {
            float u = field[offsets[a] + c];
            if (receivers) {
                x[c] += basis[pos] * u;
                dx[c] += gradient[pos] * u;
            } else {
                float v = field[offsets[nodes+a] + c];
                x[c] += 0.5f * basis[pos] * (u + v);
                if (!subgrid) dx[c] += 0.5f * basis[pos] * (u - v);
            }
        }
    }
    for (int c = 0; c < 6; ++c) {
        x[c] *= signs[c];
        dx[c] *= signs[c];
        if (!isfinite(x[c]) || !isfinite(dx[c]))
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        if (receivers) {
            values[c * count + i] = x[c];
            derivatives[c * count + i] = dx[c];
        }
    }
    if (far) {
        float3 n = normals[i];
        float z = impedance[pair];
        float3 tangent = 1.f - abs(n);
        float3 de = tangent * float3(dx[0], dx[1], dx[2]);
        float3 dh = tangent * float3(dx[3], dx[4], dx[5]);
        electric[i] = packed_float3(cross(n, float3(x[3], x[4], x[5])) - de / z);
        magnetic[i] = packed_float3(cross(float3(x[0], x[1], x[2]), n) - z * dh);
    }
}

// One direction owns each output history. Both currents are collocated, so
// their derivatives share a half-step delay and the same deposition stencil.
kernel void dgtd_deposit_far(device const packed_float3 *theta, device const packed_float3 *phi,
                             device const float *area, device const int *delay,
                             device const float *fraction, device float *out_theta,
                             device float *out_phi, constant float &impedance,
                             constant float &inv_dt, constant int &count, constant int &length,
                             device const packed_float3 *j, device const packed_float3 *old_j,
                             device const packed_float3 *m, device const packed_float3 *old_m,
                             constant int &sample, uint ray [[thread_position_in_grid]])
{
    float3 t = theta[ray], p = phi[ray];
    for (int q = 0; q < count; ++q) {
        int i = ray * count + q;
        int at = ray * length + sample + delay[i];
        float3 dj = impedance * (float3(j[q]) - float3(old_j[q]));
        float3 dm = float3(m[q]) - float3(old_m[q]);
        float2 value = (area[q] * inv_dt) * float2(dot(t, dj) + dot(p, dm),
                                                   dot(p, dj) - dot(t, dm));
        float a = fraction[i];
        out_theta[at] += (1 - a) * value.x;
        out_theta[at + 1] += a * value.x;
        out_phi[at] += (1 - a) * value.y;
        out_phi[at + 1] += a * value.y;
    }
}
