"""Device basis and sparse products for block Arnoldi on transverse port loads."""

import numpy as np

from .cuda_port_modes import _runtime_context, aperture_module

# Each row of basis stores a contiguous complex vector. Each projection uses
# two passes of classical Gram-Schmidt. The second pass restores orthogonality
# when a Ritz vector is already close to an invariant subspace.
_KERNELS = r"""
#include <pycuda-complex.hpp>
#include <float.h>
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

extern "C" __global__ void overlap(int n, const Z *a, const Z *b, Z *out) {
    Z v(0., 0.);
    for (size_t i = threadIdx.x; i < n; i += blockDim.x)
        v += pycuda::conj(a[(size_t)blockIdx.y*n + i]) * b[(size_t)blockIdx.x*n + i];
    v = sum_block(v);
    if (!threadIdx.x) out[(size_t)blockIdx.y*gridDim.x + blockIdx.x] = v;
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

extern "C" __global__ void normalize(int n, const Z *w, Z *q, Z *h, int *rank) {
    int k = *rank;
    double v = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        v += pycuda::norm(w[i]);
    double length = sqrt(sum_block(Z(v, 0.)).real());
    __syncthreads();
    double norm2 = 0.;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        norm2 += pycuda::norm(h[i]);
    double scale = sqrt(sum_block(Z(norm2, 0.)).real() + length * length);
    // Deflate an invariant vector without losing the other block seeds.
    if (k < n && length > 32. * DBL_EPSILON * scale) {
        if (!threadIdx.x) {
            h[k] = Z(length, 0.);
            *rank = k + 1;
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            q[(size_t)k*n+i] = w[i] / length;
    }
}
"""


@_runtime_context()
def field_products(left, right):
    """Compute all column inner products of two large complex field banks."""
    from pycuda import driver, gpuarray

    if left.shape[0] != right.shape[0]:
        raise ValueError("Tracking vectors must have the same number of samples")
    values = left.size + right.size + left.shape[1] * right.shape[1]
    if values * np.dtype(complex).itemsize > driver.mem_get_info()[0]:
        return left.conj().T @ right
    kernel = aperture_module(_KERNELS, no_extern_c=True).get_function("overlap")
    a, b = (gpuarray.to_gpu(np.ascontiguousarray(x.T, complex)) for x in (left, right))
    out = gpuarray.empty((a.shape[0], b.shape[0]), np.complex128)
    kernel(
        np.int32(len(left)), a.gpudata, b.gpudata, out.gpudata,
        grid=out.shape[::-1], block=(128, 1, 1),
    )
    return out.get()


class ArnoldiBasis:
    """Iterate R S^-1 J without assembling that matrix or its Schur complement."""

    backend = "CUDA"

    @staticmethod
    def restart_vectors(loads):
        """Download trial loads only when a restart is needed."""
        return loads.get().T

    def __init__(self, rows, factor):
        from pycuda import gpuarray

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
        module = aperture_module(_KERNELS, no_extern_c=True)
        self.multiply = module.get_function("rows").prepare("iPPPPP")
        self.project = module.get_function("project").prepare("iPPPPi")
        self.combine = module.get_function("combine").prepare("iiPPPi")
        self.normalize = module.get_function("normalize").prepare("iPPPP")

    def recover(self, load):
        """Transfer a complete small-aperture block and solve its columns in place."""
        from pycuda import gpuarray

        block = gpuarray.to_gpu(np.ascontiguousarray(load.T, dtype=complex))
        if block.ndim == 1:
            self.factor.solve(block, block)
        else:
            for i in range(block.shape[0]):
                self.factor.solve(block[i], block[i])
        return block.get().T

    def expand(self, seeds, width):
        """Return H in T Q_m = Q_ext H, starting with orthonormal rows of seeds."""
        from pycuda import driver, gpuarray

        k, n = seeds.shape
        capacity = min(n, width + k)
        # Deflated columns stay zero. Use an upper bound on the rank at
        # dispatch, avoiding a device synchronisation after every column.
        q = self.q = gpuarray.zeros((capacity, n), np.complex128)
        q[:k].set(np.ascontiguousarray(seeds))
        rank = gpuarray.to_gpu(np.array([k], dtype=np.int32))
        projected = gpuarray.zeros((width, capacity), np.complex128)
        correction = gpuarray.empty(capacity, np.complex128)
        block = (128, 1, 1)
        rows = tuple(a.gpudata for a in self.rows)
        w = self.work.gpudata
        for j in range(width):
            h = projected[j]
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
            self.normalize.prepared_call((1, 1), block, n, w, q.gpudata, h.gpudata, rank.gpudata)
            k = min(capacity, k + 1)
        used = int(rank.get()[0])
        return projected[:min(width, used)].get().T[:used]

    def _trial_loads(self, coefficients):
        """Form the trial loads Q_m Y without moving the basis to the CPU."""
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
        return loads

    def lift(self, coefficients):
        return self._trial_loads(coefficients).get().T

    def recover_trials(self, coefficients):
        """Apply the shared shifted solve directly to resident trial loads."""
        from pycuda import driver, gpuarray

        loads = self._trial_loads(coefficients)
        fields = gpuarray.empty((loads.shape[0], self.field.size), np.complex128)
        for i in range(loads.shape[0]):
            driver.memcpy_dtod(self.load.gpudata, loads[i].gpudata, self.work.nbytes)
            self.factor.solve(self.load, fields[i])
        return loads, fields.get().T
