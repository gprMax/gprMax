# cython: language_level=3, boundscheck=False, wraparound=False
"""Assemble a planar DG curl directly into sparse rows."""

from libc.limits cimport INT_MAX
from libc.string cimport memmove

import numpy as np


cdef class CurlRows:
    """Accumulate volume and flux blocks in the original summation order."""

    cdef int n, width, rows
    cdef int[::1] counts, indices
    cdef double[::1] data

    def __init__(self, int cells, int nodes, int edge):
        # At most two volume components and three components on both
        # sides of each of three edges contribute to an output row.
        if cells < 1 or not 2 <= edge <= 7 or nodes != edge * (edge + 1) // 2:
            raise ValueError("Expected a nonempty P1 through P6 triangular mesh")
        capacity = 2 * nodes + 18 * edge
        if cells > INT_MAX // (3 * nodes * capacity):
            raise OverflowError("Planar curl workspace exceeds 32-bit indexing")
        size = 3 * cells * nodes
        self.n, self.width, self.rows = nodes, capacity, size
        self.counts = np.zeros(size + 1, dtype=np.int32)
        self.indices = np.empty(capacity * size, dtype=np.int32)
        self.data = np.empty(capacity * size, dtype=np.float64)

    def add(self, const double[:, :, :] block, const int[:, :] columns, int out, int source):
        cdef int i, j, k, row, offset, first, node
        cdef double value
        if (self.rows == 0 or 3 * block.shape[0] * self.n != self.rows
                or block.shape[1] != self.n or block.shape[0] != columns.shape[0]
                or block.shape[2] != columns.shape[1]
                or not (0 <= out < 3 and 0 <= source < 3)):
            raise ValueError("Invalid planar curl block")
        for k in range(block.shape[0]):
            for i in range(self.n):
                row = 3 * (k * self.n + i) + out
                first = self.width * row
                offset = first + self.counts[row]
                if self.counts[row] + block.shape[2] > self.width:
                    raise ValueError("Too many planar curl contributions")
                for j in range(block.shape[2]):
                    value = block[k, i, j]
                    if value != 0.0:
                        node = columns[k, j]
                        if node < 0 or node >= self.rows // 3:
                            raise ValueError("Invalid planar curl column")
                        self.indices[offset] = 3 * node + source
                        self.data[offset] = value
                        offset += 1
                self.counts[row] = offset - first

    def finish(self):
        """Compact the row segments in place before the usual SciPy reduction."""
        from scipy.sparse import csr_matrix

        cdef int row, length, offset = 0
        if not self.rows:
            raise ValueError("Planar curl has already been assembled")
        for row in range(self.rows):
            length = self.counts[row]
            self.counts[row] = offset
            if length:
                memmove(&self.indices[offset], &self.indices[self.width * row], length * sizeof(int))
                memmove(&self.data[offset], &self.data[self.width * row], length * sizeof(double))
                offset += length
        self.counts[self.rows] = offset
        matrix = csr_matrix(
            (np.asarray(self.data)[:offset], np.asarray(self.indices)[:offset], np.asarray(self.counts)),
            shape=(self.rows, self.rows),
        )
        self.rows = 0
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        return matrix
