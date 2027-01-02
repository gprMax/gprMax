# cython: language_level=3, boundscheck=False, wraparound=False
"""Scalar nearest-distance queries for Gmsh's point-at-a-time size callback."""

from libc.math cimport INFINITY, sqrt


cdef class _Branch:
    """Copy the partitions of a SciPy tree once, with contiguous leaf slices."""

    cdef int axis
    cdef double split
    cdef _Branch below, above
    cdef const double[:, ::1] points

    def __init__(self, node, const double[:, ::1] points):
        self.axis = node.split_dim
        if points.shape[1] != 3 or not -1 <= self.axis < 3:
            raise ValueError("Invalid 3D sizing partition")
        if self.axis < 0:
            if not 0 <= node.start_idx <= node.end_idx <= points.shape[0]:
                raise ValueError("Invalid sizing leaf")
            self.points = points[node.start_idx:node.end_idx]
        else:
            self.split = node.split
            self.below = _Branch(node.lesser, points)
            self.above = _Branch(node.greater, points)

    cdef double search(self, const double* xyz, double best) noexcept:
        cdef double dx, dy, dz, distance
        cdef Py_ssize_t i
        if self.axis < 0:
            for i in range(self.points.shape[0]):
                dx = xyz[0] - self.points[i, 0]
                dy = xyz[1] - self.points[i, 1]
                dz = xyz[2] - self.points[i, 2]
                distance = dx*dx + dy*dy + dz*dz
                if distance < best:
                    best = distance
        else:
            # Visit the far half only if the search ball crosses the split.
            dx = xyz[self.axis] - self.split
            if dx < 0:
                best = self.below.search(xyz, best)
                if dx*dx < best:
                    best = self.above.search(xyz, best)
            else:
                best = self.above.search(xyz, best)
                if dx*dx < best:
                    best = self.below.search(xyz, best)
        return best


cdef class GradingDistance:
    """Euclidean distance to a size band, with a strict upper bound."""

    cdef _Branch root

    def __init__(self, tree):
        if tree.m != 3 or tree.boxsize is not None:
            raise ValueError("Expected a non-periodic 3D sizing tree")
        self.root = _Branch(tree.tree, tree.data[tree.indices])

    def __call__(self, double x, double y, double z, double limit):
        cdef double xyz[3]
        cdef double bound = limit * limit
        xyz[0], xyz[1], xyz[2] = x, y, z
        cdef double best = self.root.search(xyz, bound)
        return sqrt(best) if best < bound else INFINITY
