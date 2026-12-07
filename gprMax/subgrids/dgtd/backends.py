"""Resident DG fields, surface transfers and time integration on OpenMP or CUDA."""

from functools import partial
from pathlib import Path

import numpy as np


class OpenMP:
    def __init__(self, threads):
        from gprMax.cython import dgtd

        self.kernels = dgtd
        self.threads = threads

    @staticmethod
    def zeros(size):
        return np.zeros(size, dtype=np.float64)

    @staticmethod
    def buffer(array):
        return np.ascontiguousarray(array).ravel()

    def ab_kernel(self, name, count, signature, *fixed):
        return partial(getattr(self.kernels, name), self.threads, *fixed)

    def maxwell(self, op, state, drive, flux, rhs, wall_storage=None):
        if wall_storage is None:
            wall_storage = [self.zeros(max(1, op.history_size)) for _ in range(2)]
        faces = (
            self.threads,
            op.n,
            op.nf,
            op.ref.faces.ravel(),
            op.plus.ravel(),
            op.faces.ravel(),
            op.medium.ravel(),
            op.wall.ravel(),
            op.wall_coeff,
            state,
            drive,
            flux,
            *wall_storage,
        )
        volume = (
            self.threads,
            op.n,
            op.nf,
            op.ref.derivative.ravel(),
            op.ref.lift.ravel(),
            op.inverse.ravel(),
            op.medium.ravel(),
            state,
            flux,
            rhs,
        )

        def evaluate(stage=0):
            self.kernels.faces(*faces, stage)
            if stage != 5:
                self.kernels.volume(*volume)

        return evaluate

    def integrator(self, state, residual, rhs):
        def update(a, b, dt):
            self.kernels.stage(self.threads, a, b, dt, state, residual, rhs)

        return update

    @staticmethod
    def matrix(matrix, src, dst, bias=None):
        def multiply():
            dst[:] = matrix @ src
            if bias is not None:
                dst[:] += bias

        return multiply

    @staticmethod
    def fields(grid, prefix, ids, buffer, *, store):
        groups = []
        for component, axis in enumerate("xyz"):
            values = getattr(grid, prefix + axis).reshape(-1)
            rows = np.flatnonzero(ids // values.size == component)
            groups.append((values, rows, ids[rows] % values.size))

        def transfer():
            for values, rows, offsets in groups:
                if store:
                    values[offsets] = buffer[rows]
                else:
                    buffer[rows] = values[offsets]

        return transfer


class CUDA:
    def __init__(self, updater):
        import gprMax.config as config

        self.gpuarray = updater.grid.gpuarray
        here = Path(__file__).parent
        source = (
            (here / "maxwell.h").read_text(encoding="utf-8")
            + "\n"
            + (here / "kernels.cu").read_text()
        )
        real = "float" if updater.grid.Ex.dtype == np.float32 else "double"
        self.module = updater.source_module(
            source.replace("YEE_REAL", real), options=config.sim_config.devices["nvcc_opts"]
        )
        self.functions = {}

    def zeros(self, size):
        return self.gpuarray.zeros(size, dtype=np.float64)

    def _upload(self, array):
        return self.gpuarray.to_gpu(np.ascontiguousarray(array).ravel()).gpudata

    def _launch(self, name, count, signature, *fixed):
        if not count:
            return lambda *args: None
        if name not in self.functions:
            fun = self.module.get_function(name)
            fun.prepare("i" + signature)
            self.functions[name] = fun
        fun = self.functions[name]
        block = (128, 1, 1)
        grid = ((int(count) + block[0] - 1) // block[0], 1, 1)

        def run(*args):
            fun.prepared_call(grid, block, int(count), *fixed, *args)

        return run

    def buffer(self, array):
        return self.gpuarray.to_gpu(np.ascontiguousarray(array).ravel())

    def ab_kernel(self, name, count, signature, *fixed):
        return self._launch(name, count, signature, *(getattr(x, "gpudata", x) for x in fixed))

    def maxwell(self, op, state, drive, flux, rhs, wall_storage=None):
        if wall_storage is None:
            wall_storage = [self.zeros(max(1, op.history_size)) for _ in range(2)]
        medium = self._upload(op.medium)
        faces = self._launch(
            "face_rhs",
            op.k * 4 * op.nf,
            "ii" + "P" * 11 + "i",
            op.n,
            op.nf,
            self._upload(op.ref.faces),
            self._upload(op.plus),
            self._upload(op.faces),
            medium,
            self._upload(op.wall),
            self._upload(op.wall_coeff),
            state.gpudata,
            drive.gpudata,
            flux.gpudata,
            *(a.gpudata for a in wall_storage),
        )
        volume = self._launch(
            "volume_rhs",
            op.k * op.n,
            "ii" + "P" * 7,
            op.n,
            op.nf,
            self._upload(op.ref.derivative),
            self._upload(op.ref.lift),
            self._upload(op.inverse),
            medium,
            state.gpudata,
            flux.gpudata,
            rhs.gpudata,
        )

        def evaluate(stage=0):
            faces(stage)
            if stage != 5:
                volume()

        return evaluate

    def integrator(self, state, residual, rhs):
        return self._launch(
            "rk_stage", state.size, "PPPddd", state.gpudata, residual.gpudata, rhs.gpudata
        )

    def matrix(self, matrix, src, dst, bias=None):
        if matrix.nnz > np.iinfo(np.int32).max:
            raise ValueError("DGTD coupling matrix exceeds CUDA index range")
        return self._launch(
            "csr",
            matrix.shape[0],
            "PPPPPP",
            self._upload(matrix.indptr.astype(np.int32)),
            self._upload(matrix.indices.astype(np.int32)),
            self._upload(matrix.data),
            src.gpudata,
            dst.gpudata,
            bias.gpudata if bias is not None else 0,
        )

    def fields(self, grid, prefix, ids, buffer, *, store):
        arrays = [getattr(grid, prefix + axis + "_dev") for axis in "xyz"]
        return self._launch(
            "yee_transfer",
            len(ids),
            "qPPPPPi",
            int(arrays[0].size),
            self._upload(ids),
            *(array.gpudata for array in arrays),
            buffer.gpudata,
            int(store)
        )
