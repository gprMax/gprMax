"""Shared FP32 storage and binary64 rate arithmetic for standalone Metal DGTD.

Apple GPUs have no native double type. The mixed solver evaluates the planar
sparse rows, affine volume, direct RK faces and explicit integration on the
GPU with integer significands. OpenMP handles mapped faces, dynamic walls,
sources and diagnostics. Synchronize at every host/device dependency.
"""

import numpy as np

from gprMax.grid.metal_grid import MetalBufferView

from .backends import OpenMP
from .mapped import mapped_maxwell


def _scalar64(value):
    return np.float64(value).tobytes()


def _coefficients(phase, stride):
    t = (phase + 0.5) / stride
    t2 = (phase * (phase + 1) + 1 / 3) / stride**2
    return _scalar64(t), _scalar64(0.5 * (t2 + t))


class MixedMetal(OpenMP):
    """Use host views of coherent MTLBuffers for the shared OpenMP operators."""

    mapped_affine = True
    direct_mixed_fields = True

    def __init__(self, metal, threads):
        super().__init__(threads)
        self.metal = metal
        self._storage = {}
        self._tables = {}

    def sync(self):
        self.metal.submit()
        self.metal.queue.synchronise()

    def _allocate(self, size, dtype):
        size = int(size)
        words = np.dtype(dtype).itemsize // 4
        field = self.metal.zeros(size * words)
        array = field.get().view(dtype)
        if size:
            self._storage[array.ctypes.data] = field
        return array

    def zeros(self, size):
        return self._allocate(size, np.float64)

    def mixed_fields(self, size):
        return self._allocate(size, np.float32)

    def view(self, array):
        """Resolve a contiguous host array or a slice to its Metal binding."""
        if not array.flags.c_contiguous:
            raise ValueError("Mixed Metal DGTD requires contiguous shared arrays")
        ptr = array.ctypes.data
        if ptr in self._storage:
            return self._storage[ptr]
        for start, field in self._storage.items():
            if start <= ptr and ptr + array.nbytes <= start + field.size * 4:
                return MetalBufferView(field.buffer, ptr - start)
        raise ValueError("Missing shared storage for a mixed Metal DGTD operator")

    def table(self, array):
        """Upload immutable double coefficients as their exact binary64 bits."""
        key = id(array)
        if key not in self._tables:
            bits = np.ascontiguousarray(array, dtype=np.float64).view(np.uint64)
            self._tables[key] = (array, self.metal.buffer(bits))
        return self._tables[key][1]

    def fused_affine(self, op):
        return None

    def maxwell(self, op, state, drive, flux, rhs, wall_storage=None):
        if wall_storage is None:
            wall_storage = [self.zeros(max(1, op.history_size)) for _ in range(2)]
        return mapped_maxwell(self, op, state, drive, rhs, flux, wall_storage)

    def ab_kernel(self, name, count, signature, *fixed, block_size=128):
        # The indexed_faces ABI puts the field view after the wall coefficients.
        # A binary32 view means mixed_volume selected static, direct RK traces.
        if name == "indexed_faces" and fixed[9].dtype == np.float32:
            from .metal_mixed_volume import bind_faces

            return bind_faces(self, count, *fixed)
        if name == "ab_volume":
            from .metal_mixed_volume import bind_volume

            return bind_volume(self, count, *fixed)
        return super().ab_kernel(name, count, signature, *fixed, block_size=block_size)

    def mixed_rows(self, matrix, fields, rhs, bias):
        """Read binary32 donor values directly in the triangular operator."""
        return self._sparse("mixed_rows64", matrix, fields, rhs, bias)

    def _sparse(self, name, matrix, fields, rhs, bias):
        if max(matrix.nnz, *matrix.shape) > np.iinfo(np.int32).max:
            raise ValueError("Mixed Metal planar operator exceeds int32 range")
        dispatch = self.metal.kernel(
            name, matrix.shape[0], self.metal.buffer(matrix.indptr),
            self.metal.buffer(matrix.indices), self.table(matrix.data), self.view(fields),
            self.view(rhs if bias is None else bias), self.view(rhs), int(bias is not None),
        )

        def evaluate():
            dispatch()
            self.sync()

        return evaluate

    def mixed_rk(self, fields, rhs, working):
        dispatch = self.metal.kernel(
            "mixed_stage64", fields.size, self.view(fields), self.metal.zeros(fields.size),
            self.view(rhs), self.view(rhs if working is None else working), int(working is not None),
        )

        def update(a, b, dt):
            dispatch(_scalar64(a), _scalar64(b), _scalar64(dt))
            self.sync()

        return update

    def mixed_ab(self, ids, fields, rhs, stride):
        dispatch = self.metal.kernel(
            "mixed_planar_ab64", ids.size, self.metal.buffer(ids), self.view(fields),
            self.view(rhs), self.metal.zeros(2 * ids.size), self.metal.zeros(2 * ids.size),
        )

        def update(phase, dt):
            dispatch(*_coefficients(phase, stride), _scalar64(dt), int(phase == stride - 1))
            self.sync()

        return update

    def predict(self, history, ids, ratio):
        # A skipped binary64 binding must still have the full 64-bit extent.
        # Reuse an inactive rate or mean array instead of a second state.
        working = history.state is not history.fields
        state = history.state if working else history.rhs
        dispatch = self.metal.kernel(
            "mixed_predict64", ids.size, self.metal.buffer(ids), self.view(state),
            self.view(history.previous), self.view(history.older), self.view(history.mean),
            self.view(history.fields), int(working),
        )

        def predict(phase):
            dispatch(*_coefficients(phase, ratio))
            self.sync()

        return predict

    def advance(self, history, ids):
        working = history.state is not history.fields
        state = history.state if working else history.mean
        dispatch = self.metal.kernel(
            "mixed_advance64", ids.size, self.metal.buffer(ids), self.view(state),
            self.view(history.fields), self.view(history.previous), self.view(history.older),
            self.view(history.rhs), int(working),
        )

        def update(dt):
            dispatch(_scalar64(dt))
            self.sync()

        return update


class HybridMetal(MixedMetal):
    """Use the same binary64 spatial operators with double field storage."""

    output_name = "Metal+OpenMP"

    def integrator(self, state, residual, rhs):
        dispatch = self.metal.kernel(
            "dgtd_stage64", state.size, self.view(state), self.view(residual), self.view(rhs)
        )

        def update(a, b, dt):
            dispatch(_scalar64(a), _scalar64(b), _scalar64(dt))
            self.sync()

        return update

    def matrix(self, matrix, src, dst, bias=None):
        # Host-only vectors include small terminal loads and port projections.
        if (
            not hasattr(matrix, "indptr") or matrix.format != "csr"
            or not dst.size or not src.size or np.shares_memory(src, dst)
            or any(
                a.dtype != np.float64 or not a.flags.c_contiguous
                or not self._shared(a)
                for a in (src, dst, bias) if a is not None
            )
        ):
            return super().matrix(matrix, src, dst, bias)
        return self._sparse("dgtd_rows64", matrix, src, dst, bias)

    def _shared(self, array):
        ptr = array.ctypes.data
        return ptr in self._storage or any(
            start <= ptr and ptr + array.nbytes <= start + field.size * 4
            for start, field in self._storage.items()
        )
