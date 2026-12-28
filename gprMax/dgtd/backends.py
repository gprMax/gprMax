"""Resident DG fields, surface transfers and time integration on OpenMP or CUDA."""

from functools import partial
from pathlib import Path

import numpy as np

from .cuda_graph import GraphDriver
from .mapped import mapped_maxwell


def field_precision(backend):
    """DG field precision is independent of the Yee storage type."""
    return "single" if backend == "Metal" else "double"


class OpenMP:
    def __init__(self, threads):
        from gprMax.cython import dgtd

        self.kernels = dgtd
        self._mapped = {}
        self.threads = threads

    @staticmethod
    def zeros(size):
        return np.zeros(size, dtype=np.float64)

    @staticmethod
    def buffer(array):
        return np.ascontiguousarray(array).ravel()

    def ab_kernel(self, name, count, signature, *fixed, block_size=128):
        return partial(getattr(self.kernels, name), self.threads, *fixed)

    def maxwell(self, op, state, drive, flux, rhs, wall_storage=None):
        if wall_storage is None:
            wall_storage = [self.zeros(max(1, op.history_size)) for _ in range(2)]
        if op.curved is not None:
            return mapped_maxwell(self, op, state, drive, rhs, flux, wall_storage)
        faces = (
            self.threads,
            op.n,
            op.nf,
            op.ref.faces.ravel(),
            op.plus.ravel(),
            op.faces.ravel(),
            # MPI faces can read the impedance of a neighbouring rank's elements.
            getattr(op, "face_medium", op.medium).ravel(),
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

    def verlet_stage(self, state, rhs, volume_size):
        return partial(self.kernels.verlet_stage, self.threads, state, rhs, volume_size)

    @staticmethod
    def matrix(matrix, src, dst, bias=None):
        def multiply():
            product = matrix @ src
            if bias is not None:
                product += bias
            dst[:] = product

        return multiply

    @staticmethod
    def add_edge_impulse(edges, impulse):
        return partial(np.add, edges, impulse, out=edges)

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


class CUDAKernels:
    """Prepared launches and storage shared by the solver and standalone monitors."""

    def __init__(self, gpuarray):
        self.gpuarray = gpuarray
        self.module = None
        self.extra_modules = {}
        self.functions = {}
        self.capture_stream = None
        self.drive_table = None

    def zeros(self, size):
        return self.gpuarray.zeros(size, dtype=np.float64)

    def _upload(self, array):
        return self.gpuarray.to_gpu(np.ascontiguousarray(array).ravel()).gpudata

    def _launch(self, name, count, signature, *fixed, block_size=128):
        # The leading work count is an int even when a pointer offset or
        # recording length is 64-bit. Larger data sets must use tiled calls.
        if not 0 <= count <= 2**31 - 1:
            raise ValueError(f"DGTD CUDA launch count out of range for {name}: {count}")
        if not count:
            return lambda *args: None
        drive_slots = {"native_port_lift": 1, "native_network_midpoint": 2}.get(name, 0)
        if drive_slots:
            signature += "PPi"
        if name not in self.functions:
            module = self.module
            if name.startswith(("observe_", "tri2d_")):
                source = "observations.cu" if name.startswith("observe_") else "cuda2d.cu"
                if source not in self.extra_modules:
                    from pycuda.compiler import SourceModule

                    self.extra_modules[source] = SourceModule(
                        Path(__file__).with_name(source).read_text()
                    )
                module = self.extra_modules[source]
            fun = module.get_function(name)
            fun.prepare("i" + signature)
            self.functions[name] = fun
        fun = self.functions[name]
        block = (block_size, 1, 1)
        grid = ((int(count) + block[0] - 1) // block[0], 1, 1)

        def run(*args):
            if drive_slots:
                table = self.drive_table
                args += table.bind(drive_slots) if table is not None else (0, 0, 0)
            if self.capture_stream is None:
                fun.prepared_call(grid, block, int(count), *fixed, *args)
            else:
                self.capture_count += 1
                if self.capture_count > 8192:
                    return  # The incomplete graph is discarded before instantiation.
                fun.prepared_async_call(grid, block, self.capture_stream, int(count), *fixed, *args)

        return run

    def buffer(self, array):
        return self.gpuarray.to_gpu(np.ascontiguousarray(array).ravel())

    def ab_kernel(self, name, count, signature, *fixed, block_size=128):
        return self._launch(
            name,
            count,
            signature,
            *(getattr(x, "gpudata", x) for x in fixed),
            block_size=block_size,
        )


class CUDA(CUDAKernels):
    group_bulk_components = True

    def ab_tier(self, op, group, state, past1, past2, mean, rhs):
        width = 6 * op.n
        size = width * len(group)
        if size < 65536:
            from .lts import _components

            args = self.buffer(_components(group, width)), state, past1, past2
            return (
                self.ab_kernel("ab_mean", size, "PPPPPii", *args, mean, 1),
                self.ab_kernel("ab_advance", size, "PPPPPd", *args, rhs),
            )

        # Full-tier predictions always span one local step. Cross-tier
        # predictions and registers still use their individual DOF lists.
        args = self.buffer(group), width, state, past1, past2
        predict = self.ab_kernel("tier_mean", size, "PiPPPP", *args, mean)
        advance = self.ab_kernel("tier_step", size, "PiPPPPd", *args, rhs)
        return lambda phase: predict(), advance

    def __init__(self, updater):
        import gprMax.config as config

        super().__init__(updater.grid.gpuarray)
        here = Path(__file__).parent
        source = (
            (here / "maxwell.h").read_text(encoding="utf-8")
            + "\n"
            + (here / "maxwell_tile.h").read_text(encoding="utf-8")
            + "\n"
            + (here / "kernels.cu").read_text()
        )
        real = "float" if updater.grid.Ex.dtype == np.float32 else "double"
        geometry = getattr(updater.grid, "dgtd_geometry", None)
        if geometry is not None:
            source = f"#define DG_TILE_NODES {geometry.op.n}\n" + source
            if getattr(getattr(geometry.op, "spec", None), "precision", None) == "mixed":
                source = "#define DG_MIXED 1\n" + source
        self.module = updater.source_module(
            source.replace("YEE_REAL", real), options=config.sim_config.devices["nvcc_opts"]
        )
        self._tables = {}
        self._mapped = {}
        self._csr = {}
        self.graph_driver = GraphDriver.available()

    def tile_tables(self, op):
        if op not in self._tables:
            # Both impedance weights include the surface-to-volume Jacobian.
            other = np.maximum(op.plus[:, :, 0], 0) // op.n
            other_z = op.medium[other, 4]
            scale = op.faces[:, :, 3] / (op.medium[:, None, 4] + other_z)
            self._tables[op] = {
                key: self.buffer(array)
                for key, array in (
                    ("nodes", op.ref.faces),
                    ("geometry", op.faces),
                    ("plus", op.plus),
                    ("weights", np.stack((scale, scale * other_z), axis=-1)),
                    ("medium", op.medium),
                    ("wall", op.wall),
                    ("diff", op.ref.derivative.transpose(0, 2, 1)),
                    ("lift", op.ref.lift.transpose(0, 2, 1)),
                    ("inverse", op.inverse),
                )
            }
        return self._tables[op]

    def tiled_maxwell(self, op, state, drive, rhs, wall_storage, *, elements=None):
        """One warp or one block per tetrahedron, optionally restricted to a time tier."""
        tables = self.tile_tables(op)
        coeff = self.buffer(op.wall_coeff)
        # Match dg_tile in kernels.cu. At P5 and P6 each field vector has
        # at least 336 entries per cell, so 256*K fits the same index bound.
        threads = 256 if op.n > 35 else 32
        tile = self.ab_kernel(
            ("mixed_tile_" if state.dtype == np.float32 else "maxwell_tile_") + str(op.n),
            threads * (op.k if elements is None else elements.size),
            "P" * 16 + "i",
            0 if elements is None else elements,
            tables["nodes"],
            tables["plus"],
            tables["geometry"],
            tables["weights"],
            tables["medium"],
            tables["wall"],
            coeff,
            tables["diff"],
            tables["lift"],
            tables["inverse"],
            state,
            drive,
            rhs,
            *wall_storage,
            block_size=max(128, threads),
        )
        face_ids = np.flatnonzero(np.repeat(op.wall[:, :, 1].ravel() > 0, op.nf)).astype(np.int32)
        finish = None
        if face_ids.size:
            finish = self.ab_kernel(
                "rk_wall_finish",
                len(face_ids),
                "ii" + "P" * 11,
                op.n,
                op.nf,
                self.buffer(face_ids),
                tables["nodes"],
                tables["plus"],
                tables["geometry"],
                tables["medium"],
                tables["wall"],
                coeff,
                state,
                drive,
                *wall_storage,
            )

        def evaluate(stage=0):
            if stage != 5:
                tile(stage)
            elif finish is not None:
                finish()

        return evaluate

    def maxwell(self, op, state, drive, flux, rhs, wall_storage=None):
        if wall_storage is None:
            wall_storage = [self.zeros(max(1, op.history_size)) for _ in range(2)]
        if op.curved is not None:
            return mapped_maxwell(self, op, state, drive, rhs, flux, wall_storage)
        if flux is None:
            return self.tiled_maxwell(op, state, drive, rhs, wall_storage)
        # The face flux also needs the impedance on the far side of MPI cuts.
        medium = self._upload(getattr(op, "face_medium", op.medium))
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

    def csr_buffers(self, matrix):
        key = id(matrix)
        if key not in self._csr:
            if max(matrix.nnz, *matrix.shape) > np.iinfo(np.int32).max:
                raise ValueError("DGTD coupling matrix exceeds CUDA index range")
            buffers = (
                self._upload(matrix.indptr.astype(np.int32, copy=False)),
                self._upload(matrix.indices.astype(np.int32, copy=False)),
                self._upload(matrix.data),
            )
            self._csr[key] = matrix, buffers  # Keep the identity valid for this solver's lifetime.
        return self._csr[key][1]

    def verlet_stage(self, state, rhs, volume_size):
        return self._launch(
            "verlet_stage", state.size, "PPiid", state.gpudata, rhs.gpudata, volume_size
        )

    def matrix(self, matrix, src, dst, bias=None):
        rows = matrix.shape[0]
        if src.dtype == np.float32:
            return self._launch(
                "mixed_csr", rows, "PPPPPP", *self.csr_buffers(matrix), src.gpudata,
                dst.gpudata, bias.gpudata if bias is not None else 0,
            )
        # Long reductions pay for the warp shuffle. Keep small projections
        # and the single-row port path in their original summation order.
        warp = 32 <= rows <= np.iinfo(np.int32).max // 32 and matrix.nnz >= 64 * rows
        return self._launch(
            "csr_warp" if warp else "csr",
            rows * 32 if warp else rows,
            "PPPPPP",
            *self.csr_buffers(matrix),
            src.gpudata,
            dst.gpudata,
            bias.gpudata if bias is not None else 0,
        )

    def add_edge_impulse(self, edges, impulse):
        return self.ab_kernel("add_edge_impulse", edges.size, "PP", edges, impulse)

    def fields(self, grid, prefix, ids, buffer, *, store):
        arrays = [getattr(grid, prefix + axis + "_dev") for axis in "xyz"]
        return self._launch(
            "yee_transfer",
            len(ids),
            "qPPPPPi",
            int(arrays[0].size),
            self._upload(np.asarray(ids, dtype=np.int64)),
            *(array.gpudata for array in arrays),
            buffer.gpudata,
            int(store),
        )
