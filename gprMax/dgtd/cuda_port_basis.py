"""Device basis and sparse products for block Arnoldi on DGTD port loads."""

import numpy as np

# Each row of basis stores a contiguous complex vector. Each projection uses
# two passes of classical Gram-Schmidt. The second pass restores orthogonality
# when a Ritz vector is already close to an invariant subspace.
_KERNELS = r"""
#include <pycuda-complex.hpp>
using Z = pycuda::complex<double>;

__device__ Z sum_block(Z v) {
    __shared__ double2 tmp[128];
    int i = threadIdx.x;
    tmp[i] = make_double2(v.real(), v.imag());
    __syncthreads();
    for (int s = 64; s; s >>= 1) {
        if (i < s) {
            tmp[i].x += tmp[i+s].x;
            tmp[i].y += tmp[i+s].y;
        }
        __syncthreads();
    }
    return Z(tmp[0].x, tmp[0].y);
}

extern "C" __global__ void rows(int n, const int *ptr, const int *idx,
                                const Z *data, const Z *x, Z *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Z v(0., 0.);
    for (int j = ptr[i]; j < ptr[i+1]; ++j) v += data[j] * x[idx[j]];
    out[i] = v;
}

extern "C" __global__ void project(int n, const Z *q, const Z *w, Z *h,
                                   Z *correction, int pass) {
    int j = blockIdx.x;
    Z v(0., 0.);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        v += pycuda::conj(q[(size_t)j*n + i]) * w[i];
    v = sum_block(v);
    if (!threadIdx.x) {
        correction[j] = v;
        h[j] = pass ? h[j] + v : v;
    }
}

extern "C" __global__ void combine(int n, int k, const Z *q, const Z *weights,
                                   Z *out, int subtract) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Z v(0., 0.);
    for (int j = 0; j < k; ++j)
        v += q[(size_t)j*n + i] * weights[blockIdx.y*k + j];
    size_t dst = (size_t)blockIdx.y*n + i;
    out[dst] = subtract ? out[dst] - v : v;
}

extern "C" __global__ void normalize(int n, int k, const Z *w, Z *q, Z *h) {
    double v = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        v += pycuda::norm(w[i]);
    double length = sqrt(sum_block(Z(v, 0.)).real());
    if (!threadIdx.x) h[k] = Z(length, 0.);
    if (k < n && length > 0.)
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            q[(size_t)k*n+i] = w[i] / length;
}
"""


class ArnoldiBasis:
    """Iterate R S^-1 J without assembling that matrix or its Schur complement."""

    def __init__(self, rows, factor):
        from pycuda import gpuarray
        from pycuda.compiler import SourceModule

        self.factor = factor
        self.n, full = rows.shape
        self.load = gpuarray.zeros(full, np.complex128)
        self.field = gpuarray.empty_like(self.load)
        self.work = gpuarray.empty(self.n, np.complex128)
        self.grid = ((self.n + 127) // 128, 1)
        csr = rows.tocsr()
        if max(csr.nnz, full) > np.iinfo(np.int32).max:
            raise ValueError("CUDA port modes require 32-bit sparse indices")
        self.rows = tuple(
            gpuarray.to_gpu(np.ascontiguousarray(x, dtype))
            for x, dtype in ((csr.indptr, np.int32), (csr.indices, np.int32), (csr.data, complex))
        )
        module = SourceModule(_KERNELS, no_extern_c=True)
        self.multiply = module.get_function("rows").prepare("iPPPPP")
        self.project = module.get_function("project").prepare("iPPPPi")
        self.combine = module.get_function("combine").prepare("iiPPPi")
        self.normalize = module.get_function("normalize").prepare("iiPPP")

    def recover(self, load):
        """Recover a mixed field from one CPU load for direct solves and residuals."""
        self.load.set(np.ascontiguousarray(load, dtype=complex))
        self.factor.solve(self.load, self.field)
        return self.field.get()

    def expand(self, seeds, width):
        """Return H in T Q_m = Q_ext H, starting with orthonormal rows of seeds."""
        from pycuda import driver, gpuarray

        k, n = seeds.shape
        capacity = min(n, width + k)
        q = self.q = gpuarray.empty((capacity, n), np.complex128)
        q[:k].set(np.ascontiguousarray(seeds))
        h = gpuarray.empty(capacity + 1, np.complex128)
        correction = gpuarray.empty_like(h)
        projected = np.zeros((capacity, width), complex)
        block = (128, 1, 1)
        rows = tuple(a.gpudata for a in self.rows)
        w = self.work.gpudata
        for j in range(width):
            driver.memcpy_dtod(self.load.gpudata, q[j].gpudata, self.work.nbytes)
            self.factor.solve(self.load, self.field)
            self.multiply.prepared_call(self.grid, block, n, *rows, self.field.gpudata, w)
            for step in range(2):
                self.project.prepared_call(
                    (k, 1), block, n, q.gpudata, w, h.gpudata, correction.gpudata, step
                )
                self.combine.prepared_call(
                    self.grid, block, n, k, q.gpudata, correction.gpudata, w, 1
                )
            self.normalize.prepared_call((1, 1), block, n, k, w, q.gpudata, h.gpudata)
            column = h[: k + 1].get()
            projected[:k, j] = column[:k]
            if k < n and abs(column[k]) > 32 * np.finfo(float).eps * np.linalg.norm(column):
                projected[k, j] = column[k]
                k += 1
            if k == j + 1:
                # An invariant subspace has closed. Never iterate on a zero
                # vector or include uninitialized columns as spurious roots.
                return projected[:k, :k]
        return projected[:k]

    def lift(self, coefficients):
        """Form the trial loads Q_m Y on the device and return them as columns."""
        from pycuda import gpuarray

        m, count = coefficients.shape
        weights = gpuarray.to_gpu(np.ascontiguousarray(coefficients.T))
        loads = gpuarray.empty((count, self.n), np.complex128)
        self.combine.prepared_call(
            (self.grid[0], count),
            (128, 1, 1),
            self.n,
            m,
            self.q.gpudata,
            weights.gpudata,
            loads.gpudata,
            0,
        )
        return loads.get().T
