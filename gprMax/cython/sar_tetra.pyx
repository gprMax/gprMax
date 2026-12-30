# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Intersect physical tetrahedra with axis-aligned SAR cubes."""

import cython
import numpy as np
from libc.float cimport DBL_EPSILON
from libc.math cimport fabs, isfinite
from libc.string cimport memcpy


# A convex tetrahedron clipped by six planes has at most ten faces.
# Each new cap has at most one edge per existing face. Keeping discarded
# vertices therefore requires at most 4 + (4+5+6+7+8+9) = 43 slots.
cdef struct Polyhedron:
    double x[43][3]
    int face[10][10]
    int length[10]
    int vertices
    int faces


cdef inline double _det(const double *a, const double *b, const double *c, const double *d) noexcept nogil:
    cdef:
        double x = b[0] - a[0], y = b[1] - a[1], z = b[2] - a[2]
        double u = c[0] - a[0], v = c[1] - a[1], w = c[2] - a[2]
        double r = d[0] - a[0], s = d[1] - a[1], t = d[2] - a[2]
        double det = x * (v * t - w * s) + y * (w * r - u * t) + z * (u * s - v * r)
        double scale = (
            fabs(x) * (fabs(v * t) + fabs(w * s))
            + fabs(y) * (fabs(w * r) + fabs(u * t))
            + fabs(z) * (fabs(u * s) + fabs(v * r))
        )
    # A face touching a cutting plane can give a nonzero determinant from
    # cancellation. Scale the roundoff bound by the actual triple products.
    return 0 if fabs(det) <= 16 * DBL_EPSILON * scale else det


@cython.cdivision(True)
cdef int _clip(Polyhedron *p, int axis, double bound, int sign, double tol) noexcept nogil:
    """Clip each oriented face and join its reversed cut edges into the new cap."""
    cdef:
        double distance[43]
        double t
        int next_vertex[43]
        int cut_edges[10]
        int face[10]
        int f, i, j, k, a, b, n, edge, start = -1
        int old = p.vertices, kept = 0
        bint inside = False, outside = False

    for j in range(old):
        distance[j] = sign * (p.x[j][axis] - bound)
        if fabs(distance[j]) <= tol:
            distance[j] = 0
        next_vertex[j] = -1
    for f in range(p.faces):
        n = 0
        a = p.face[f][p.length[f] - 1]
        for j in range(p.length[f]):
            b = p.face[f][j]
            if distance[b] > 0:
                inside = True
            elif distance[b] < 0:
                outside = True
            if (distance[a] > 0 and distance[b] < 0) or (distance[a] < 0 and distance[b] > 0):
                # Use a single coordinate and vertex ID on both adjacent faces.
                edge = min(a, b) * 43 + max(a, b)
                k = old
                while k < p.vertices and cut_edges[k - old] != edge:
                    k += 1
                if k == p.vertices:
                    if k >= 43 or k - old >= 10:
                        return -1
                    cut_edges[k - old] = edge
                    t = distance[a] / (distance[a] - distance[b])
                    for i in range(3):
                        p.x[k][i] = p.x[a][i] + t * (p.x[b][i] - p.x[a][i])
                    p.x[k][axis] = bound
                    distance[k] = 0
                    next_vertex[k] = -1
                    p.vertices += 1
                if n >= 10:
                    return -1
                face[n] = k
                n += 1
            if distance[b] >= 0:
                if n >= 10:
                    return -1
                face[n] = b
                n += 1
            a = b
        if n < 3:
            continue
        p.length[kept] = n
        a = face[n - 1]
        for j in range(n):
            b = face[j]
            p.face[kept][j] = b
            if distance[a] == 0 and distance[b] == 0:
                next_vertex[b] = a
                start = b
            a = b
        kept += 1
    # The other cuts may already have removed the entire exterior or
    # left only a coincident face, edge or point.
    if not inside or kept == 0:
        return 0
    if not outside:
        return p.faces
    if start >= 0:
        n = 0
        a = start
        while True:
            if a < 0 or n >= 10 or kept >= 10:
                return -1
            p.face[kept][n] = a
            n += 1
            a = next_vertex[a]
            if a == start:
                break
        if n < 3:
            return 0
        p.length[kept] = n
        kept += 1
    p.faces = kept
    return kept


cdef int _intersection(
    Polyhedron *p, const double *xyz, const double *lower, const double *upper,
) noexcept nogil:
    cdef:
        int i, axis, code
        double low[3]
        double high[3]
        double tol
    for axis in range(3):
        if not isfinite(lower[axis]) or not isfinite(upper[axis]):
            return -2
        low[axis] = high[axis] = xyz[axis]
        for i in range(4):
            if not isfinite(xyz[3 * i + axis]):
                return -2
            low[axis] = min(low[axis], xyz[3 * i + axis])
            high[axis] = max(high[axis], xyz[3 * i + axis])
        if lower[axis] >= upper[axis] or high[axis] <= lower[axis] or low[axis] >= upper[axis]:
            return 0
    if _det(xyz, xyz + 3, xyz + 6, xyz + 9) == 0:
        return 0
    memcpy(p.x, xyz, 12 * sizeof(double))
    p.vertices = 4
    p.faces = 4
    # Opposite orientations on each shared edge close the cut loop
    # independently of the physical winding of the tetrahedron.
    for i in range(4):
        p.length[i] = 3
        p.face[i][0] = (i + 1) % 4
        p.face[i][1] = (i + 2 + i % 2) % 4
        p.face[i][2] = (i + 3 - i % 2) % 4
    for axis in range(3):
        tol = 8 * DBL_EPSILON * (high[axis] - low[axis])
        if low[axis] < lower[axis]:
            code = _clip(p, axis, lower[axis], 1, tol)
            if code <= 0:
                return code
        if high[axis] > upper[axis]:
            code = _clip(p, axis, upper[axis], -1, tol)
            if code <= 0:
                return code
    return p.faces


cdef int _fan(
    Polyhedron *p, double *volume, double *output, Py_ssize_t capacity,
) noexcept nogil:
    """Cone faces opposite a boundary vertex onto that vertex, once per triangle."""
    cdef:
        int f, j, a, b, c, root = p.face[0][0], count = 0
        double det, total = 0
        double *dest
        int score[43]
    if p.faces > 4:
        # A face containing the root saves (length - 2) tetrahedra.
        # Minimise the cost of the polynomial quadrature on the pieces.
        for j in range(p.vertices):
            score[j] = 0
        for f in range(p.faces):
            for j in range(p.length[f]):
                score[p.face[f][j]] += p.length[f] - 2
        for j in range(p.vertices):
            if score[j] > score[root]:
                root = j
    for f in range(p.faces):
        for j in range(p.length[f]):
            if p.face[f][j] == root:
                break
        else:
            a = p.face[f][0]
            for j in range(2, p.length[f]):
                b = p.face[f][j - 1]
                c = p.face[f][j]
                det = _det(p.x[root], p.x[a], p.x[b], p.x[c])
                if det == 0:
                    continue
                total += fabs(det)
                if output != NULL:
                    if count >= capacity:
                        return -1
                    dest = output + count * 12
                    memcpy(dest, p.x[root], 3 * sizeof(double))
                    memcpy(dest + 3, p.x[a], 3 * sizeof(double))
                    if det < 0:
                        b, c = c, b
                    memcpy(dest + 6, p.x[b], 3 * sizeof(double))
                    memcpy(dest + 9, p.x[c], 3 * sizeof(double))
                count += 1
    volume[0] = total / 6.0
    return count


cdef void _check_shapes(
    const double[:, :, ::1] xyz, const double[:, ::1] lower, const double[:, ::1] upper,
) except *:
    if (xyz.shape[1] != 4 or xyz.shape[2] != 3 or lower.shape[0] != xyz.shape[0]
            or upper.shape[0] != xyz.shape[0] or lower.shape[1] != 3 or upper.shape[1] != 3):
        raise ValueError("Expected paired tetrahedra (n, 4, 3) and box bounds (n, 3)")


cdef inline int _cut(
    const double *xyz, const double *lower, const double *upper,
    double *volume, double *output, Py_ssize_t capacity,
) except -1 nogil:
    cdef Polyhedron poly
    cdef int code = _intersection(&poly, xyz, lower, upper)
    if code == -2:
        raise ValueError("SAR geometry requires finite physical coordinates")
    if code < 0:
        raise ArithmeticError("Inconsistent polyhedron while clipping a SAR tetrahedron")
    if code == 0:
        volume[0] = 0
        return 0
    code = _fan(&poly, volume, output, capacity)
    if code < 0:
        raise RuntimeError("SAR geometry changed while clipping")
    return code


def volumes(const double[:, :, ::1] xyz, const double[:, ::1] lower, const double[:, ::1] upper):
    """Return intersection volumes (m³) for paired tetrahedra and box bounds.

    Coordinates in metres have shapes (n, 4, 3), (n, 3) and (n, 3).
    Touching faces, edges and vertices contribute zero volume.
    """
    _check_shapes(xyz, lower, upper)
    cdef:
        Py_ssize_t i, n = xyz.shape[0]
        double[::1] result = np.empty(n)
    with nogil:
        for i in range(n):
            _cut(&xyz[i, 0, 0], &lower[i, 0], &upper[i, 0], &result[i], NULL, 0)
    return np.asarray(result)


def pieces(const double[:, :, ::1] xyz, const double[:, ::1] lower, const double[:, ::1] upper):
    """Partition each intersection into positively oriented physical tetrahedra.

    Inputs follow volumes(). Output piece j has vertices[j, :, :] in
    metres and belongs to the tetrahedron and box at rows[j].
    """
    _check_shapes(xyz, lower, upper)
    cdef:
        Py_ssize_t i, j, count, n = xyz.shape[0], size = 0, offset = 0
        double v
        Py_ssize_t[::1] rows
        double[:, :, ::1] vertices
    # Count first to bound storage by the actual number of output tetrahedra.
    with nogil:
        for i in range(n):
            size += _cut(&xyz[i, 0, 0], &lower[i, 0], &upper[i, 0], &v, NULL, 0)
    rows = np.empty(size, dtype=np.intp)
    vertices = np.empty((size, 4, 3))
    with nogil:
        for i in range(n):
            if offset == size:
                break
            count = _cut(&xyz[i, 0, 0], &lower[i, 0], &upper[i, 0], &v,
                         &vertices[offset, 0, 0], size - offset)
            for j in range(count):
                rows[offset + j] = i
            offset += count
    if offset != size:
        raise RuntimeError("SAR geometry changed while clipping")
    return np.asarray(rows), np.asarray(vertices)
