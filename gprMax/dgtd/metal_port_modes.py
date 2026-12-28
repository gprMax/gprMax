"""Metal shift-invert solves and complex field products for Yee and DGTD ports.

Metal has no native double precision. Store each complex value as a rounded
float2 and its float2 remainder. The sparse solves and Arnoldi recurrence
stay on the device. SuperLU factorisation, projected eigensystems and the
residual checks on the original pencil use complex128 on the host.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .port_modes import solve_transverse

_session = ContextVar("metal_port_session", default=None)
_COMPLEX_BYTES = 4 * np.dtype(np.float32).itemsize


def _split(values):
    """Pack complex doubles as (Re high, Im high, Re low, Im low)."""
    parts = np.ascontiguousarray(values, dtype=complex).ravel().view(float).reshape(-1, 2)
    packed = np.empty((len(parts), 4), np.float32)
    with np.errstate(over="raise"):
        packed[:, :2] = parts
        packed[:, 2:] = parts - packed[:, :2]
    return packed


def _read(buffer, shape):
    """Copy completed device values into a complex128 array."""
    data = buffer.contents().as_buffer(int(np.prod(shape)) * _COMPLEX_BYTES)
    parts = np.frombuffer(data, np.float32).reshape(-1, 4)
    values = np.add(parts[:, :2], parts[:, 2:], dtype=float)
    return values.view(complex).reshape(shape)


class _Metal:
    def __init__(self):
        try:
            import Metal
        except ImportError as exc:
            raise ImportError("Metal port modes require the gprMax metal extra on macOS") from exc

        self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise RuntimeError("Metal port modes require an available Apple Metal device")
        self.queue = self.device.newCommandQueue()
        self.storage = Metal.MTLResourceStorageModeShared
        self.size = Metal.MTLSizeMake
        source = Path(__file__).with_suffix(".metal").read_text(encoding="utf-8")
        options = Metal.MTLCompileOptions.new()
        options.setFastMathEnabled_(False)
        self.library, error = self.device.newLibraryWithSource_options_error_(source, options, None)
        if self.library is None:
            raise RuntimeError(f"Cannot compile Metal port kernels: {error}")
        self.pipelines = {}

    def upload(self, data):
        values = np.ascontiguousarray(data)
        if not values.size:
            return self.zeros(1)
        buf = self.device.newBufferWithBytes_length_options_(values, values.nbytes, self.storage)
        if buf is None:
            raise MemoryError(f"Cannot upload {values.nbytes} bytes for Metal port modes")
        return buf

    def zeros(self, count):
        size = int(count) * _COMPLEX_BYTES
        buf = self.device.newBufferWithLength_options_(size, self.storage)
        if buf is None:
            raise MemoryError(f"Cannot allocate {size} bytes for Metal port modes")
        return buf

    def csr(self, matrix):
        csr = matrix.tocsr()
        if max(csr.nnz, *csr.shape) > np.iinfo(np.int32).max:
            raise ValueError("Metal port modes require 32-bit sparse indices")
        return (
            self.upload(csr.indptr.astype(np.uint32, copy=False)),
            self.upload(csr.indices.astype(np.uint32, copy=False)),
            self.upload(_split(csr.data)),
        )

    @contextmanager
    def commands(self):
        """Submit a serial compute pass. Read shared buffers only after completion."""
        import objc

        with objc.autorelease_pool():
            command = self.queue.commandBuffer()
            encoder = command.computeCommandEncoder()

            def dispatch(name, count, *args, groups=False):
                if name not in self.pipelines:
                    fn = self.library.newFunctionWithName_(name)
                    pipeline, error = self.device.newComputePipelineStateWithFunction_error_(
                        fn, None
                    )
                    if pipeline is None:
                        raise RuntimeError(f"Cannot build Metal port kernel {name}: {error}")
                    self.pipelines[name] = pipeline
                pipeline = self.pipelines[name]
                encoder.setComputePipelineState_(pipeline)
                for i, arg in enumerate(args):
                    if isinstance(arg, (int, np.integer)):
                        encoder.setBytes_length_atIndex_(int(arg).to_bytes(4, "little"), 4, i)
                    else:
                        encoder.setBuffer_offset_atIndex_(arg, 0, i)
                # Reductions and triangular solves need exactly one SIMD group per result.
                width = pipeline.threadExecutionWidth()
                threads = int(count) * (width if groups else 1)
                encoder.dispatchThreads_threadsPerThreadgroup_(
                    self.size(threads, 1, 1), self.size(width, 1, 1)
                )

            try:
                yield dispatch
            finally:
                encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if command.error() is not None:
                raise RuntimeError(f"Metal port computation failed: {command.error()}")


@contextmanager
def metal_context():
    """Scope a queue and compiled kernels to one bank of aperture solves."""
    active = _session.get()
    if active is not None:
        yield active
        return
    token = _session.set(_Metal())
    try:
        yield _session.get()
    finally:
        _session.reset(token)


def field_products(left, right):
    """Compute all conjugated column inner products of two complex field banks."""
    if len(left) != len(right):
        raise ValueError("Tracking vectors must have the same number of samples")
    m, n = left.shape[1], right.shape[1]
    with metal_context() as gpu:
        sizes = np.array([left.size, right.size, m * n]) * _COMPLEX_BYTES
        if (
            not sizes.all()
            or max(sizes) > gpu.device.maxBufferLength()
            or sum(sizes) + gpu.device.currentAllocatedSize()
            > gpu.device.recommendedMaxWorkingSetSize()
        ):
            return left.conj().T @ right
        a, b = (gpu.upload(_split(bank.T)) for bank in (left, right))
        out = gpu.zeros(m * n)
        with gpu.commands() as dispatch:
            dispatch("port_overlap", m * n, a, b, out, len(left), n, groups=True)
        return _read(out, (m, n))


class ArnoldiBasis:
    """Iterate R S^-1 J on transverse loads using resident sparse LU factors."""

    backend = "Metal"

    def __init__(self, gpu, rows, shifted):
        self.gpu = gpu
        self.n, self.full = rows.shape
        self.rows = gpu.csr(rows)
        lu = splu(shifted.astype(complex, copy=False))
        # Pr S Pc = L U. Gather Pr b with the inverse row permutation and
        # gather Pc x with the forward column permutation. Store both solves
        # in dependency order, with the non-unit diagonal inverted once.
        lower = sparse.tril(lu.L, -1, format="csr")
        upper = sparse.triu(lu.U, 1, format="csr")
        self.factor = (
            *gpu.csr(sparse.vstack((lower, upper[::-1]), format="csr")),
            gpu.upload(np.argsort(lu.perm_r).astype(np.uint32)),
            gpu.upload(lu.perm_c.astype(np.uint32)),
            gpu.upload(_split(1 / lu.U.diagonal())),
        )

    def _solve(self, dispatch, loads, first, count, scratch, fields):
        dispatch(
            "port_solve",
            count,
            *self.factor,
            loads,
            scratch,
            fields,
            self.full,
            self.n,
            first,
            groups=True,
        )

    def recover(self, load):
        """Solve a block of transverse loads padded with zero longitudinal rows."""
        values = load[: self.n].reshape(self.n, -1)
        count = values.shape[1]
        source = self.gpu.upload(_split(values.T))
        scratch, fields = (self.gpu.zeros(count * self.full) for _ in range(2))
        with self.gpu.commands() as dispatch:
            self._solve(dispatch, source, 0, count, scratch, fields)
        return _read(fields, (count, self.full)).T.reshape(load.shape)

    def expand(self, seeds, width):
        """Build T Q_m = Q_ext H using two Gram-Schmidt passes per column."""
        k, n = seeds.shape
        capacity = min(n, width + k)
        gpu = self.gpu
        q = self.q = gpu.zeros(capacity * n)
        initial = _split(seeds)
        data = q.contents().as_buffer(initial.nbytes)
        np.frombuffer(data, np.float32)[:] = initial.ravel()
        rank = gpu.upload(np.array([k], np.uint32))
        h, correction = gpu.zeros(width * capacity), gpu.zeros(capacity)
        scratch, field, work = gpu.zeros(self.full), gpu.zeros(self.full), gpu.zeros(n)
        with gpu.commands() as dispatch:
            for j in range(width):
                self._solve(dispatch, q, j, 1, scratch, field)
                dispatch("port_rows", n, *self.rows, field, work)
                for _ in range(2):
                    dispatch("port_project", k, q, work, h, correction, n, j, capacity, groups=True)
                    dispatch("port_combine", n, q, correction, work, n, k, 1)
                dispatch("port_normalize", 1, q, work, h, rank, n, j, capacity, groups=True)
                # Deflated columns remain zero. An upper bound avoids a host
                # synchronisation to read the new rank at each column.
                k = min(k + 1, capacity)
        used = int(np.frombuffer(rank.contents().as_buffer(4), np.uint32)[0])
        return _read(h, (width, capacity))[: min(width, used), :used].T

    def recover_trials(self, coefficients):
        """Lift Ritz vectors into physical fields without transferring the basis."""
        m, count = coefficients.shape
        weights = self.gpu.upload(_split(coefficients.T))
        loads = self.gpu.zeros(count * self.n)
        scratch, fields = (self.gpu.zeros(count * self.full) for _ in range(2))
        with self.gpu.commands() as dispatch:
            dispatch("port_combine", count * self.n, self.q, weights, loads, self.n, m, 0)
            self._solve(dispatch, loads, 0, count, scratch, fields)
        return loads, _read(fields, (count, self.full)).T

    def restart_vectors(self, loads):
        """Download trial loads only when a restart is needed."""
        return _read(loads, (loads.length() // (_COMPLEX_BYTES * self.n), self.n)).T


@contextmanager
def _basis(rows, shifted):
    with metal_context() as gpu:
        yield ArnoldiBasis(gpu, rows, shifted)


def solve_port_modes(lhs, rhs, transverse, target, count, tolerance, half_loss=0, *, nearest=False):
    """Solve a mixed port pencil using the Apple Metal device."""
    return solve_transverse(
        _basis, lhs, rhs, transverse, target, count, tolerance, half_loss, nearest=nearest
    )
