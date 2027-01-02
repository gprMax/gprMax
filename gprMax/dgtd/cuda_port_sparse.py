"""Sparse shift-invert solves in the current PyCUDA context."""

import ctypes as ct
import sys
from contextlib import ExitStack
from ctypes.util import find_library
from functools import cache, partial

import numpy as np
from scipy.sparse.linalg import splu


# CUDA library_types.h and cusparse.h
_COMPLEX128, _INDEX32 = 5, 2
_FILL_MODE, _DIAG_TYPE = 0, 1


@cache
def _cusparse():
    """Bind only the generic CSR, vector and triangular-solve API."""
    try:
        if sys.platform == "win32":
            lib = ct.WinDLL(
                find_library("cusparse64_12")
                or find_library("cusparse64_11")
                or "cusparse64_12.dll"
            )
        else:
            lib = ct.CDLL(find_library("cusparse") or "libcusparse.so")
        p, i, n = ct.c_void_p, ct.c_int, ct.c_int64
        lib.cusparseGetErrorString.argtypes = (i,)
        lib.cusparseGetErrorString.restype = ct.c_char_p

        def check(status, function, args):
            if status:
                detail = lib.cusparseGetErrorString(status)
                raise RuntimeError(
                    f"{function.__name__} failed ({status}) {detail.decode() if detail else ''}"
                )

        def bind(name, *args):
            func = getattr(lib, "cusparse" + name)
            func.argtypes, func.restype, func.errcheck = args, i, check

        out = ct.POINTER(p)
        bind("Create", out)
        bind("CreateDnVec", out, n, p, i)
        bind("CreateCsr", out, n, n, n, p, p, p, i, i, i, i)
        bind("SpMatSetAttribute", p, i, p, ct.c_size_t)
        bind("SpSV_createDescr", out)
        for name in ("Destroy", "DestroyDnVec", "DestroySpMat", "SpSV_destroyDescr"):
            bind(name, p)
        solve = (p, i, p, p, p, p, i, i, p)
        bind("SpSV_bufferSize", *solve, ct.POINTER(ct.c_size_t))
        bind("SpSV_analysis", *solve, p)
        bind("SpSV_solve", *solve)
        return lib
    except (AttributeError, OSError) as exc:
        raise ImportError(
            "CUDA port modes require the CUDA Toolkit cuSPARSE library with SpSV"
        ) from exc


_GATHER = """
__global__ void gather(int n, const int *index, const double2 *src, double2 *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[index[i]];
}
"""


class ShiftedSolve:
    """Factor once with SuperLU and reuse two cuSPARSE analyses on the default stream."""

    def __init__(self, matrix):
        if not matrix.shape[0] or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("The shifted port matrix must be nonempty and square")
        self.matrix = matrix
        self._apply = None

    def __enter__(self):
        if self._apply is not None:
            raise RuntimeError("ShiftedSolve is already active")
        with ExitStack() as stack:
            self._apply = self._prepare(stack)
            self._cleanup = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self._apply = None
        self._cleanup.close()

    def _prepare(self, stack):
        from pycuda import driver

        from .cuda_port_modes import aperture_module

        context = driver.Context.get_current()
        if context is None:
            raise RuntimeError("ShiftedSolve requires an active PyCUDA context")
        lib = _cusparse()
        lu = splu(self.matrix.astype(np.complex128, copy=False))
        n = lu.shape[0]
        # Destroy all descriptors before releasing their arrays and workspaces,
        # including on partial failure during setup.
        buffers = stack.enter_context(ExitStack())

        def allocate(size):
            buf = driver.mem_alloc(max(1, size))
            buffers.callback(buf.free)
            return int(buf)

        def upload(values, dtype):
            host = np.ascontiguousarray(values, dtype=dtype)
            ptr = allocate(host.nbytes)
            driver.memcpy_htod(ptr, host)
            return ptr

        def create(make, destroy, *args):
            obj = ct.c_void_p()
            make(ct.byref(obj), *args)
            stack.callback(destroy, obj)
            return obj

        handle = create(lib.cusparseCreate, lib.cusparseDestroy)
        x, y = allocate(16 * n), allocate(16 * n)
        vx, vy = (
            create(lib.cusparseCreateDnVec, lib.cusparseDestroyDnVec, n, a, _COMPLEX128)
            for a in (x, y)
        )
        # Windows cuSPARSE can load the host scalar as a 16-byte aligned double2.
        # ctypes only guarantees double alignment. Keep the backing buffer alive
        # through the view captured by both triangular solves.
        storage = (ct.c_double * 3)()
        one = (ct.c_double * 2).from_buffer(storage, -ct.addressof(storage) % 16)
        one[0] = 1.0

        def triangular(factor, lower, src, dst):
            csr = factor.tocsr()
            if csr.nnz > np.iinfo(np.int32).max:
                raise ValueError("CUDA port factor exceeds the 32-bit CSR index range")
            a = create(
                lib.cusparseCreateCsr,
                lib.cusparseDestroySpMat,
                n,
                n,
                csr.nnz,
                upload(csr.indptr, np.int32),
                upload(csr.indices, np.int32),
                upload(csr.data, np.complex128),
                _INDEX32,
                _INDEX32,
                0,
                _COMPLEX128,
            )
            # L is unit lower (fill=0, diag=1), U is non-unit upper (1, 0).
            for attr, value in ((_FILL_MODE, not lower), (_DIAG_TYPE, lower)):
                lib.cusparseSpMatSetAttribute(
                    a, attr, ct.byref(ct.c_int(value)), ct.sizeof(ct.c_int)
                )
            plan = create(lib.cusparseSpSV_createDescr, lib.cusparseSpSV_destroyDescr)
            args = (handle, 0, one, a, src, dst, _COMPLEX128, 0, plan)
            size = ct.c_size_t()
            lib.cusparseSpSV_bufferSize(*args, ct.byref(size))
            lib.cusparseSpSV_analysis(*args, allocate(size.value))
            return partial(lib.cusparseSpSV_solve, *args)

        forward = triangular(lu.L, True, vx, vy)
        backward = triangular(lu.U, False, vy, vx)
        # Pr A Pc = L U. Gather Pr b with the inverse row permutation,
        # then gather Pc U^-1 L^-1 Pr b with the forward column permutation.
        rows = upload(np.argsort(lu.perm_r), np.int32)
        cols = upload(lu.perm_c, np.int32)
        kernel = aperture_module(_GATHER).get_function("gather")
        kernel.prepare("iPPP")
        gather = partial(kernel.prepared_call, ((n + 127) // 128, 1), (128, 1, 1), n)

        def apply(load, out):
            if driver.Context.get_current() != context:
                raise RuntimeError("ShiftedSolve requires its original PyCUDA context")
            gather(rows, load.gpudata, x)
            forward()
            backward()
            gather(cols, x, out.gpudata)

        return apply

    def solve(self, load, out):
        """Compute out = A^-1 load, allowing in-place solves without new device storage."""
        if self._apply is None:
            raise RuntimeError("Use ShiftedSolve inside its context manager")
        for v in (load, out):
            if (
                not hasattr(v, "gpudata")
                or v.shape != (self.matrix.shape[0],)
                or v.dtype != np.complex128
                or not v.flags.c_contiguous
                or int(v.gpudata) % 16  # CUDA double2 alignment
            ):
                raise ValueError(
                    "Expected contiguous complex128 device vectors matching the shifted matrix"
                )
        self._apply(load, out)
