// Two-field DGTD operator for Runge-Kutta, Adams-Bashforth and upwind port
// backings. The affine and curved bindings use the same tables as mapped.py.
// np and nf are fixed when the library is compiled for the current mesh.
#include <metal_stdlib>
using namespace metal;

struct MaxwellField {
    float3 e;
    float3 h;
};

inline MaxwellField nodal_field(device const packed_float3 *fields, int node)
{
    return {float3(fields[2 * node]), float3(fields[2 * node + 1])};
}

inline MaxwellField face_field(device const packed_float3 *fields, int base,
                               device const int *nodes, device const float *basis)
{
    MaxwellField value = {float3(0), float3(0)};
    for (int j = 0; j < nf; ++j) {
        MaxwellField u = nodal_field(fields, base + nodes[j]);
        value.e += basis[j] * u.e;
        value.h += basis[j] * u.h;
    }
    return value;
}

inline float3 outgoing(MaxwellField u, float3 normal, float z)
{
    return u.e - normal * dot(normal, u.e) - z * cross(normal, u.h);
}

// Each face point owns (one saved characteristic, order pole states) in
// triples. All old pole states must remain readable until the last row of
// the transition has been evaluated. See DGOperator.prepare_walls and
// ab_wall_coefficients for the different endpoint input matrix layouts.
inline float3 wall_response(int order, int stage, device const float *law,
                            device packed_float3 *history, device packed_float3 *scratch,
                            float3 wave, thread const float3 *past)
{
    bool ab = stage == 6;
    device const float *coeff = law + 1;
    float3 memory(0);
    if (ab) {
        for (int t = 0; t < 3; ++t) memory += coeff[order + t] * past[t];
        for (int m = 0; m < order; ++m) memory += coeff[m] * float3(history[1 + m]);
        scratch[0] = packed_float3(memory);
        coeff += order + 3;
    } else {
        if (stage == 0) history[0] = packed_float3(wave);
        coeff += stage * (order + 2);
        if (stage < 5) {
            memory = coeff[order] * float3(history[0]) + coeff[order + 1] * wave;
            for (int m = 0; m < order; ++m) memory += coeff[m] * float3(history[1 + m]);
            return memory;
        }
    }
    device const float *input = coeff + order * order;
    for (int l = 0; l < order; ++l) {
        float3 x(0);
        if (ab) {
            for (int t = 0; t < 3; ++t) x += input[3 * l + t] * past[t];
        } else {
            x = input[l] * float3(history[0]) + input[order + l] * wave;
        }
        for (int m = 0; m < order; ++m) x += coeff[l * order + m] * float3(history[1 + m]);
        scratch[1 + l] = packed_float3(x);
    }
    for (int l = 0; l < order; ++l) history[1 + l] = scratch[1 + l];
    return memory;
}

// Characteristic flux of dg_point_flux in maxwell.h. The current pointing
// out of the cell is q = -n x H. Negative wall offsets select centered fluxes.
inline MaxwellField point_flux(int other, float4 plane, float z, device const float *medium,
                       int3 wall, device const float *coeff, int j, MaxwellField u,
                       MaxwellField v, device packed_float3 *history,
                       device packed_float3 *scratch, int stage, thread const float3 *past)
{
    float3 n = plane.xyz;
    float3 et = u.e - n * dot(n, u.e);
    float3 q = -cross(n, u.h);
    float3 dq, de;
    if (other >= 0) {
        float zr = medium[5 * (other / np) + 4];
        float3 er = v.e - n * dot(n, v.e);
        float3 qr = -cross(n, v.h);
        if (wall.x < 0) {
            dq = (zr / (z + zr)) * (q - qr);
            de = (z / (z + zr)) * (er - et);
        } else {
            dq = (er - et + zr * (q - qr)) / (z + zr);
            de = z * dq;
        }
    } else if (other <= -3) {
        dq = float3(0);
        de = v.e - et;  // The alternating trace prescribes only tangential E.
    } else if (wall.x < 0) {
        dq = other == -2 ? q : float3(0);
        de = other == -1 ? -et : float3(0);
    } else if (other == -2) {
        dq = q;
        de = z * dq;
    } else {
        device const float *law = coeff + wall.x;
        float3 memory(0);
        if (wall.y) {
            int first = wall.z / 3 + j * (wall.y + 1);
            memory = wall_response(wall.y, stage, law, history + first, scratch + first,
                                   et + z * q, past);
            if (stage == 5) return {};  // Commit only, retain the previous flux.
        }
        dq = (law[0] * q - et + memory) / (z + law[0]);
        de = z * dq;
    }
    return {plane.w * dq, plane.w * cross(de, n)};
}

inline void write_flux(device packed_float3 *flux, int id, MaxwellField value)
{
    flux[2 * id] = packed_float3(value.e);
    flux[2 * id + 1] = packed_float3(value.h);
}

inline MaxwellField affine_face(uint gid, device const int *elements, device const int *nodes,
                        device const int *plus, device const packed_float4 *geometry,
                        device const float *medium, device const packed_int3 *walls,
                        device const float *coeff, device const packed_float3 *fields,
                        device const packed_float3 *yee,
                        device packed_float3 *history, device packed_float3 *scratch,
                        device const packed_float3 *state, device const packed_float3 *past1,
                        device const packed_float3 *past2, int stage)
{
    int k = elements[gid / (4 * nf)], local_id = gid % (4 * nf);
    int id = 4 * nf * k + local_id, face = id / nf;
    int3 wall = walls[face];
    if (stage == 5 && !wall.y) return {};
    int node = k * np + nodes[local_id], other = plus[id];
    float4 plane = geometry[face];
    float z = medium[5 * k + 4];
    MaxwellField u = nodal_field(fields, node);
    MaxwellField v = {float3(0), float3(0)};
    if (other >= 0) v = nodal_field(fields, other);
    else if (other <= -3) v.e = yee[-3 - other];
    float3 past[3];
    if (wall.y && stage == 6) {
        past[0] = outgoing(nodal_field(state, node), plane.xyz, z);
        past[1] = outgoing(nodal_field(past1, node), plane.xyz, z);
        past[2] = outgoing(nodal_field(past2, node), plane.xyz, z);
    }
    return point_flux(other, plane, z, medium, wall, coeff, id % nf, u, v,
                      history, scratch, stage, past);
}

// Using the mesh constants inside the loops allows compile-time unrolling.
kernel void indexed_faces(device const int *elements, device const int *nodes,
                          device const int *plus, device const packed_float4 *geometry,
                          device const float *medium, device const packed_int3 *walls,
                          device const float *coeff, device const packed_float3 *fields,
                          device const packed_float3 *yee, device packed_float3 *flux,
                          device packed_float3 *history, device packed_float3 *scratch,
                          constant int &stage, uint gid [[thread_position_in_grid]])
{
    MaxwellField value = affine_face(gid, elements, nodes, plus, geometry, medium, walls, coeff,
                                     fields, yee, history, scratch, fields, fields, fields, stage);
    if (stage == 5) return;
    int id = elements[gid / (4 * nf)] * (4 * nf) + gid % (4 * nf);
    write_flux(flux, id, value);
}

kernel void ab_faces(device const int *elements, device const int *nodes,
                     device const int *plus, device const packed_float4 *geometry,
                     device const float *medium, device const packed_int3 *walls,
                     device const float *coeff, device const packed_float3 *fields,
                     device const packed_float3 *yee, device packed_float3 *flux,
                     device packed_float3 *history, device packed_float3 *scratch,
                     device const packed_float3 *state, device const packed_float3 *past1,
                     device const packed_float3 *past2, uint gid [[thread_position_in_grid]])
{
    MaxwellField value = affine_face(gid, elements, nodes, plus, geometry, medium, walls, coeff,
                                     fields, yee, history, scratch, state, past1, past2, 6);
    int id = elements[gid / (4 * nf)] * (4 * nf) + gid % (4 * nf);
    write_flux(flux, id, value);
}

kernel void mapped_face(constant int &nq, device const int *rows, device const int *cells,
                        device const int *nodes, device const int *plus, device const float *basis,
                        device const packed_float4 *geometry, device const float *medium,
                        device const packed_int3 *walls, device const float *coeff,
                        device const packed_float3 *fields, device const packed_float3 *yee,
                        device packed_float3 *flux, device packed_float3 *history,
                        device packed_float3 *scratch, device const packed_float3 *state,
                        device const packed_float3 *past1, device const packed_float3 *past2,
                        constant int &stage, uint gid [[thread_position_in_grid]])
{
    int r = rows[gid / (4 * nq)], f = (gid / nq) % 4, q = gid % nq;
    int k = cells[r], pos = (4 * r + f) * nq + q;
    int3 wall = walls[4 * k + f];
    if (stage == 5 && !wall.y) return;
    // The two sides of an interior face use the same physical quadrature
    // points, even if the local vertex numbers differ.
    device const int *own = nodes + (4 * r + f) * nf;
    device const int *adjacent = plus + (4 * r + f) * nf;
    device const float *weights = basis + q * nf;
    MaxwellField u = face_field(fields, k * np, own, weights);
    MaxwellField v = {float3(0), float3(0)};
    int other = adjacent[0];
    if (other >= 0) v = face_field(fields, 0, adjacent, weights);
    else if (other <= -3) {
        for (int j = 0; j < nf; ++j) v.e += weights[j] * float3(yee[-3 - adjacent[j]]);
    }
    float4 plane = geometry[pos];
    float z = medium[5 * k + 4];
    float3 past[3];
    if (wall.y && stage == 6) {
        past[0] = outgoing(face_field(state, k * np, own, weights), plane.xyz, z);
        past[1] = outgoing(face_field(past1, k * np, own, weights), plane.xyz, z);
        past[2] = outgoing(face_field(past2, k * np, own, weights), plane.xyz, z);
    }
    MaxwellField value = point_flux(other, plane, z, medium, wall, coeff, q, u, v,
                                    history, scratch, stage, past);
    if (stage != 5) write_flux(flux, pos, value);
}

inline void write_maxwell_rate(int node, device const float *mat,
                               device const packed_float3 *fields, device packed_float3 *rhs,
                               float3 e, float3 h)
{
    int j = 2 * node;
    rhs[j] = packed_float3(mat[0] * e - mat[2] * float3(fields[j]));
    rhs[j + 1] = packed_float3(mat[1] * h - mat[3] * float3(fields[j + 1]));
}

inline MaxwellField affine_curl(int k, int i, int base, int n, device const float *diff,
                                device const packed_float3 *inverse,
                                device const packed_float3 *fields)
{
    float3 dr = inverse[3 * k], ds = inverse[3 * k + 1], dt = inverse[3 * k + 2];
    float3 e(0), h(0);
    for (int j = 0; j < n; ++j) {
        int col = j * n + i;
        float3 grad = dr * diff[col] + ds * diff[col + n * n] + dt * diff[col + 2 * n * n];
        MaxwellField u = nodal_field(fields, base + j);
        e += cross(grad, u.h);
        h -= cross(grad, u.e);
    }
    return {e, h};
}

inline void tile_volume(uint lane, uint first, int count, device const int *elements,
                        device const float *medium, device const packed_float3 *fields,
                        device const float *diff, device const float *lift,
                        device const packed_float3 *inverse, threadgroup const MaxwellField *flux,
                        device packed_float3 *rhs)
{
    int cell = lane / np, i = lane % np;
    if (cell >= tile_cells || first + cell >= count) return;
    int k = elements[first + cell];
    MaxwellField rate = affine_curl(k, i, k * np, np, diff, inverse, fields);
    for (int j = 0; j < 4 * nf; ++j) {
        float weight = lift[j * np + i];
        int p = cell * 4 * nf + j;
        rate.e += weight * flux[p].e;
        rate.h += weight * flux[p].h;
    }
    write_maxwell_rate(k * np + i, medium + 5 * k, fields, rhs, rate.e, rate.h);
}

// A tile of ordinary upwind elements shares its face terms through on-chip
// memory. Every thread must reach the barrier, even on the last partial tile.
kernel void affine_upwind(device const int *elements, device const int *nodes,
                          device const int *plus, device const packed_float4 *geometry,
                          device const float *medium, device const packed_float3 *fields,
                          device const float *diff, device const float *lift,
                          device const packed_float3 *inverse, device packed_float3 *rhs,
                          constant int &count, uint lane [[thread_index_in_threadgroup]],
                          uint group [[threadgroup_position_in_grid]])
{
    threadgroup MaxwellField flux[tile_cells * 4 * nf];
    uint first = group * tile_cells;
    for (int a = lane; a < tile_cells * 4 * nf; a += tile_threads) {
        int cell = a / (4 * nf), local_id = a % (4 * nf);
        if (first + cell >= count) continue;
        int k = elements[first + cell], id = 4 * nf * k + local_id;
        int other = plus[id];
        float4 plane = geometry[id / nf];
        float3 n = plane.xyz;
        float z = medium[5 * k + 4];
        MaxwellField u = nodal_field(fields, k * np + nodes[local_id]);
        float3 et = u.e - n * dot(n, u.e), q = -cross(n, u.h);
        float3 dq;
        if (other >= 0) {
            MaxwellField v = nodal_field(fields, other);
            float zr = medium[5 * (other / np) + 4];
            float3 er = v.e - n * dot(n, v.e), qr = -cross(n, v.h);
            dq = (er - et + zr * (q - qr)) / (z + zr);
        } else {
            dq = other == -2 ? q : -et / z;  // PMC or PEC
        }
        flux[a].e = plane.w * dq;
        flux[a].h = plane.w * cross(z * dq, n);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tile_volume(lane, first, count, elements, medium, fields, diff, lift, inverse, flux, rhs);
}

kernel void affine_boundary(device const int *elements, device const int *nodes,
                            device const int *plus, device const packed_float4 *geometry,
                            device const float *medium, device const packed_float3 *fields,
                            device const float *diff, device const float *lift,
                            device const packed_float3 *inverse, device packed_float3 *rhs,
                            constant int &count, device const packed_int3 *walls,
                            device const float *coeff, device const packed_float3 *yee,
                            device packed_float3 *history, device packed_float3 *scratch,
                            device const packed_float3 *state, device const packed_float3 *past1,
                            device const packed_float3 *past2, constant int &stage,
                            uint lane [[thread_index_in_threadgroup]],
                            uint group [[threadgroup_position_in_grid]])
{
    threadgroup MaxwellField flux[tile_cells * 4 * nf];
    uint first = group * tile_cells;
    for (int a = lane; a < tile_cells * 4 * nf; a += tile_threads) {
        if (first + a / (4 * nf) >= count) continue;
        flux[a] = affine_face(first * 4 * nf + a, elements, nodes, plus, geometry, medium,
                              walls, coeff, fields, yee, history, scratch, state, past1, past2, stage);
    }
    if (stage == 5) return;  // Wall poles have advanced, preserve the previous RHS.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tile_volume(lane, first, count, elements, medium, fields, diff, lift, inverse, flux, rhs);
}

kernel void ab_volume(device const int *elements, device const float *diff,
                      device const float *lift, device const packed_float3 *inverse,
                      device const float *medium, device const packed_float3 *fields,
                      device const packed_float3 *flux, device packed_float3 *rhs,
                      uint gid [[thread_position_in_grid]])
{
    int k = elements[gid / np], i = gid % np;
    MaxwellField rate = affine_curl(k, i, k * np, np, diff, inverse, fields);
    for (int f = 0; f < 4; ++f) {
        for (int j = 0; j < nf; ++j) {
            float weight = lift[(f * nf + j) * np + i];
            int p = 2 * ((4 * k + f) * nf + j);
            rate.e += weight * float3(flux[p]);
            rate.h += weight * float3(flux[p + 1]);
        }
    }
    write_maxwell_rate(k * np + i, medium + 5 * k, fields, rhs, rate.e, rate.h);
}

// Project the oriented exterior trace onto the native face basis. Equal
// degrees use a permutation. At an order change the signed weights encode
// either exact inclusion or the face mass projection (hp_maxwell.py).
inline MaxwellField hp_exterior(int4 link, int i, int face_nodes, device const int *donors,
                                device const float *weights, device const packed_float3 *fields)
{
    MaxwellField v = {float3(0), float3(0)};
    if (link.x < 0) return v;
    device const int *ids = donors + link.z + 1;
    if (link.w < 0) return nodal_field(fields, link.y + ids[i]);
    for (int j = 0; j < donors[link.z]; ++j) {
        float a = weights[link.w + j * face_nodes + i];
        MaxwellField u = nodal_field(fields, link.y + ids[j]);
        v.e += a * u.e;
        v.h += a * u.h;
    }
    return v;
}

// One receiver cell per group. The shader is compiled for the ceiling nf
// and each active degree binds its own local derivative and lift tables.
kernel void hp_maxwell(device const int *cells, device const int *offsets,
                       device const int4 *links, device const int *donors,
                       device const float *weights, device const packed_float4 *geometry,
                       device const float *medium, device const int *walls,
                       device const float2 *law, device const packed_float3 *inverse,
                       device const int *nodes, device const float *diff,
                       device const float *lift, device const packed_float3 *fields,
                       device packed_float3 *rhs, constant int &n, constant int &face_nodes,
                       uint lane [[thread_index_in_threadgroup]],
                       uint group [[threadgroup_position_in_grid]])
{
    threadgroup MaxwellField flux[4 * nf];
    int k = cells[group], base = offsets[k];
    if (lane < 4 * face_nodes) {
        int face = 4 * k + lane / face_nodes;
        MaxwellField u = nodal_field(fields, base + nodes[lane]);
        MaxwellField v = hp_exterior(links[face], lane % face_nodes, face_nodes,
                                     donors, weights, fields);
        float3 normal = float4(geometry[face]).xyz;
        float3 de = v.e - u.e;
        float3 electric = law[face].x * (de - normal * dot(normal, de));
        float3 current = law[face].y * cross(u.h - v.h, normal);
        bool centered = walls[face] < 0;
        float3 dq = centered ? current : electric + current;
        flux[lane].e = dq;
        flux[lane].h = medium[5 * k + 4] * cross(centered ? electric : dq, normal);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= n) return;
    MaxwellField rate = affine_curl(k, lane, base, n, diff, inverse, fields);
    for (int j = 0; j < 4 * face_nodes; ++j) {
        float weight = lift[j * n + lane];
        rate.e += weight * flux[j].e;
        rate.h += weight * flux[j].h;
    }
    write_maxwell_rate(base + lane, medium + 5 * k, fields, rhs, rate.e, rate.h);
}

kernel void mapped_volume(constant int &nq, device const int *rows, device const int *cells,
                          device const int *nodes, device const int *plus,
                          device const packed_float3 *gradient, device const float *lift,
                          device const float *medium, device const packed_float3 *fields,
                          device const packed_float3 *yee, device const packed_float3 *flux,
                          device packed_float3 *rhs, uint gid [[thread_position_in_grid]])
{
    int r = rows[gid / np], k = cells[r], i = gid % np;
    float3 e(0), h(0);
    for (int j = 0; j < np; ++j) {
        float3 grad = gradient[(r * np + j) * np + i];
        MaxwellField u = nodal_field(fields, k * np + j);
        e += cross(grad, u.h);
        h -= cross(grad, u.e);
    }
    if (nq) {
        for (int j = 0; j < 4 * nq; ++j) {
            int p = 4 * nq * r + j;
            float weight = lift[p * np + i];
            e += weight * float3(flux[2 * p]);
            h += weight * float3(flux[2 * p + 1]);
        }
    } else {
        // Centered curved rows have the area-weighted normal in their lift.
        float z = medium[5 * k + 4];
        for (int j = 0; j < 4 * nf; ++j) {
            int p = 3 * ((4 * nf * r + j) * np + i);
            float3 normal(lift[p], lift[p + 1], lift[p + 2]);
            MaxwellField u = nodal_field(fields, k * np + nodes[j]);
            int other = plus[4 * k * nf + j];
            float3 dh(0), de(0);
            if (other >= 0) {
                MaxwellField v = nodal_field(fields, other);
                float zr = medium[5 * (other / np) + 4];
                dh = (zr / (z + zr)) * (v.h - u.h);
                de = (z / (z + zr)) * (u.e - v.e);
            } else if (other == -2) {
                dh = -u.h;
            } else {
                de = u.e;
                if (other <= -3) de -= float3(yee[-3 - other]);
            }
            e += cross(normal, dh);
            h += cross(normal, de);
        }
    }
    write_maxwell_rate(k * np + i, medium + 5 * k, fields, rhs, e, h);
}
