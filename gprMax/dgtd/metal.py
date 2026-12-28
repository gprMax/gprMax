"""Single-precision Metal execution for standalone and Yee-coupled DGTD."""

import ctypes
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from gprMax.grid.metal_grid import MetalBufferView

from .mapped import _lifts, mapped_maxwell
from .runtime import DGTDRuntime

# On small meshes PyObjC dispatch dominates. Above this many volume nodes,
# ordinary serial encoding avoids the extra indirect-command barriers.
_INDIRECT_NODE_LIMIT = 8192

# (tetrahedra, threads) per threadgroup for the affine flux + lift.
# Keep most lanes active during both the 4*nf face and np volume sweeps.
_AFFINE_TILES = {
    4: (8, 32),
    10: (3, 32),
    20: (3, 64),
    35: (5, 192),
    56: (2, 128),
    84: (2, 192),
}


@lru_cache(maxsize=1)
def _shader_sources():
    """Index packaged kernels so unused shader libraries need no compilation."""
    sources = {}
    folder = Path(__file__).parent
    for path in (*folder.glob("*.metal"), *(folder.parent / "updates").glob("*64.metal")):
        source = path.read_text(encoding="utf-8")
        if '#include "soft64.h"' in source:
            header = (folder / "soft64.h").read_text(encoding="utf-8")
            source = source.replace('#include "soft64.h"', header)
        for name in re.findall(r"\bkernel\s+void\s+(\w+)\s*\(", source):
            if name in sources:
                raise ValueError(f"Duplicate DGTD Metal kernel {name}")
            sources[name] = path.name, source
    return sources


def _sliced_rows(matrix, *, index_dtype=np.int32):
    """Pack a short-row CSR projection into column-major slices of 32 rows.

    Sorting by length limits padding and keeps neighbouring lanes reading
    adjacent entries. The original summation order within each row is unchanged.
    """
    width = 32
    lengths = np.diff(matrix.indptr)
    order = np.argsort(-lengths, kind="stable")
    counts = lengths[order]
    # The longest row in each slice determines its storage.
    offsets = width * np.r_[0, np.cumsum(counts[::width], dtype=np.int64)]
    if offsets[-1] + width > np.iinfo(np.int32).max:
        raise ValueError("Sliced DGTD projection exceeds Metal index range")
    position = np.arange(len(order))
    start = offsets[position // width] + position % width
    rows = np.column_stack((order, start, start + width * counts))
    # Map each original CSR entry to its slot without a Python loop over faces.
    base = np.empty_like(start)
    base[order] = start
    # The temporary linear stride can exceed the final slice offsets.
    # Use 32-bit work arrays when both fit, even on a 64-bit host.
    dtype = np.int32 if matrix.nnz <= np.iinfo(np.int32).max // width else np.int64
    delta = base - width * matrix.indptr[:-1].astype(np.int64)
    slots = np.arange(matrix.nnz, dtype=dtype)
    slots *= width
    slots += np.repeat(delta.astype(dtype), lengths)
    indices = np.zeros(offsets[-1], index_dtype)
    values = np.zeros(offsets[-1], np.float32)
    indices[slots] = matrix.indices
    values[slots] = matrix.data
    return rows, indices, values


def _planar_slices(matrix):
    """Pack a sorted planar operator with one 16-bit column per coefficient.

    In a row of sorted 17-bit indices, the high bit changes at most once.
    Store that transition in the row table and keep full float32 weights.
    Small or very uneven rows use the general matrix path.
    """
    n, columns = matrix.shape
    if (
        n < 1024
        or max(n, columns) > 2**17
        or matrix.nnz < 8 * n
        or np.diff(matrix.indptr).max() > 128
        or (columns > 2**16 and not matrix.has_sorted_indices)
    ):
        return None
    rows, indices, values = _sliced_rows(matrix, index_dtype=np.uint16)
    split = rows[:, 2].copy()
    if columns > 2**16:
        # Prefix counts also cover empty rows and trailing unused columns.
        high = np.empty(matrix.nnz + 1, np.int32)
        high[0] = 0
        np.greater_equal(matrix.indices, 2**16, out=high[1:])
        np.cumsum(high, dtype=np.int32, out=high)
        split -= 32 * np.diff(high[matrix.indptr])[rows[:, 0]]
    # Metal.buffer uploads 32-bit words. Every slice has 32 lanes, so no
    # padding is needed to transfer two unsigned shorts per word.
    return np.column_stack((rows, split)), indices.view(np.int32), values


class _Field(MetalBufferView):
    """Contiguous device array or a first-axis slice of one shared Metal buffer."""

    def __init__(self, backend, buffer, shape, offset=0, dtype=np.float32):
        super().__init__(buffer, offset)
        self.backend, self.shape = backend, shape
        self.size = int(np.prod(shape))
        self.dtype = np.dtype(dtype)

    def __getitem__(self, key):
        start, stop, step = key.indices(self.shape[0])
        if step != 1:
            raise ValueError("DGTD device views require a contiguous slice")
        offset = self.offset + self.dtype.itemsize * start * int(np.prod(self.shape[1:]))
        return _Field(self.backend, self.buffer, (max(0, stop - start), *self.shape[1:]), offset, self.dtype)

    def reshape(self, shape):
        if np.prod(shape) != self.size:
            raise ValueError("Inconsistent DGTD field dimensions")
        return _Field(self.backend, self.buffer, shape, self.offset, self.dtype)

    def get(self):
        """Synchronise and return a live view. Copy before submitting more GPU work."""
        self.backend.submit()
        self.backend.queue.synchronise()
        if not self.size:
            return np.empty(self.shape, self.dtype)
        # PyObjC exposes the raw pointer without retaining its MTLBuffer.
        # A NumPy slice may outlive a temporary projection or an entire grid.
        # Keep the allocation alive through the array's buffer exporter.
        length = self.size * self.dtype.itemsize
        data = self.buffer.contents().as_buffer(self.offset + length)
        storage = (ctypes.c_ubyte * length).from_buffer(data, self.offset)
        storage.owner = self.buffer
        return np.frombuffer(storage, self.dtype).reshape(self.shape)

    def set(self, values):
        """Replace a completed device array from the host."""
        self.get()[...] = np.asarray(values).reshape(self.shape)

    def __array__(self, dtype=None, copy=None):
        values = self.get()
        return values.astype(dtype or values.dtype, copy=bool(copy))

    def interpolate_snapshot(self, cells, weights, components, *, stride=6):
        from .metal_observations import snapshot

        return snapshot(self, cells, weights, components, stride)

    def bind_pilot(self, pilot, impedance):
        from .metal_observations import pilot_indicator

        return pilot_indicator(self.backend, pilot, impedance)

    def bind_surface_dft(self, indices, frequencies):
        from .metal_observations import SurfaceSpectrum

        return SurfaceSpectrum(self.backend, indices, frequencies)

    def trace_dft(self, width, frequencies, dt, start, stop):
        from .metal_observations import trace_dft

        return trace_dft(self, width, frequencies, dt, start, stop)


class _CenteredCurl:
    """Bind affine face/volume kernels and the integrated curved lift once per mesh."""

    def __init__(self, backend, op, state, trace, rhs, strides):
        self.op, self.backend = op, backend
        self.state, self.trace, self.rhs = state, trace, rhs
        self.flux = backend.zeros(op.k * 4 * op.nf * 3)
        upload = backend.buffer
        self.strides = upload(np.ones(op.k, np.int32) if strides is None else strides)
        self.nodes, self.plus, self.medium = map(upload, (op.ref.faces, op.plus, op.medium))
        self.geometry = upload(op.faces)
        # Adjacent threads gather a column of each reference matrix.
        self.volume = (
            upload(op.ref.derivative.transpose(0, 2, 1)),
            upload(op.ref.lift.transpose(0, 2, 1)),
            upload(op.inverse),
        )
        if op.curved is None:
            # Unused arguments still require valid Metal bindings.
            self.gradient = self.lift = self.volume[-1]
        else:
            self.gradient = upload(op.curved.derivative.transpose(0, 3, 2, 1))
            self.lift = upload(_lifts(op))

    def bind(self, e_ids, h_ids, stride):
        """Restrict Faraday's E inputs by stride. Ampère always reads the full H."""
        return self._shear(h_ids, stride), self._shear(e_ids, 0)

    def _shear(self, group, tier):
        op, backend = self.op, self.backend
        # Keep affine and mapped elements adjacent within a dispatch so only
        # one SIMD group needs to evaluate both geometry branches.
        rows = op.curved.lookup[group] if op.curved is not None else np.full_like(group, -1)
        elements = np.column_stack((group, rows))
        if op.curved is not None:
            elements = elements[np.argsort(rows >= 0, kind="stable")]
        cells = backend.buffer(elements)
        return [
            backend.kernel(
                "faces",
                len(group) * 4 * op.nf,
                cells,
                self.nodes,
                self.plus,
                self.geometry,
                self.medium,
                self.state,
                self.trace,
                self.flux,
                self.strides,
                tier,
            ),
            backend.kernel(
                "volume",
                len(group) * op.n,
                cells,
                *self.volume,
                self.gradient,
                self.lift,
                self.medium,
                self.state,
                self.flux,
                self.rhs,
                self.strides,
                tier,
            ),
        ]


class Metal:
    """Keep mesh tables, integration tiers and coupling operators resident on the GPU."""

    # Share the indexed Maxwell tables between RK startup and every AB or
    # backing tier, including meshes with no curvilinear elements.
    mapped_affine = True
    group_bulk_components = True

    def __init__(self, op, device, queue, storage, options):
        import Metal as metal

        self.device, self.queue = device, queue
        self.metal, self.storage = metal, storage
        self.indirect = op is not None and op.k * op.n <= _INDIRECT_NODE_LIMIT
        self.options = options
        if op is None:
            self.constants = ""
        elif getattr(op, "mode", None) is not None:
            self.constants = f"constant int np = {op.n}, nf = {op.ref.order + 1};\n"
        else:
            self.tile_cells, self.tile_threads = _AFFINE_TILES[op.n]
            self.constants = (
                f"constant int np = {op.n}, nf = {op.nf};\n"
                f"constant int tile_cells = {self.tile_cells}, tile_threads = {self.tile_threads};\n"
            )
        self.libraries, self.pipelines, self._mapped = {}, {}, {}
        self.incident_tables, self.modal_tables = {}, {}
        self.encoder = self.recording = self.drive_table = None

    @classmethod
    def standalone(cls, op, device):
        """Create a queue owned by a standalone solve, including refinement pilots."""
        import Metal as metal

        from gprMax.updates.metal_updates import MetalCommandQueue

        queue = MetalCommandQueue(device.newCommandQueue())
        return cls(op, device, queue, metal.MTLResourceStorageModeShared, metal.MTLCompileOptions.new())

    def _function(self, name):
        if name == "deposit_time_domain_ntff":
            from gprMax.cuda_opencl.knl_ntff import build_time_domain_ntff_kernel_source

            filename = name
            source = build_time_domain_ntff_kernel_source("float", "metal")
        elif name == "deposit_layered_equivalent_current_time":
            from gprMax.cuda_opencl.knl_ntff import build_layered_equivalent_current_time_kernel_source

            filename = name
            source = build_layered_equivalent_current_time_kernel_source("float", "metal", collocated=True)
        else:
            filename, source = _shader_sources()[name]
        if filename not in self.libraries:
            options = self.options
            if filename in ("spectrum.metal", "time_ntff.metal"):
                # Compensated summation requires the two rounding operations
                # in (sum - previous) - increment to remain distinct.
                options = self.metal.MTLCompileOptions.new()
                options.setFastMathEnabled_(False)
            library, error = self.device.newLibraryWithSource_options_error_(self.constants + source, options, None)
            if library is None:
                raise RuntimeError(f"Failed to compile DGTD {filename}: {error}")
            self.libraries[filename] = library
        return self.libraries[filename].newFunctionWithName_(name)

    def zeros(self, size):
        # Metal zero-initialises new allocations. Empty CSR/edge sets need a
        # valid binding even when none of their entries will be dereferenced.
        buffer = self.device.newBufferWithLength_options_(max(1, int(size)) * 4, self.storage)
        if buffer is None:
            raise MemoryError(f"Cannot allocate {size} Metal DGTD field values")
        return _Field(self, buffer, (size,))

    def buffer(self, array):
        """Upload a fixed table, preserving explicit uint64 indices or binary64 bits."""
        dtype = np.float32 if array.dtype.kind == "f" else np.int32
        if array.dtype == np.uint64:
            dtype = np.uint64
        with np.errstate(over="raise"):
            values = np.ascontiguousarray(array, dtype=dtype).ravel()
        size = values.size
        if not values.size:
            values = np.zeros(1, dtype=dtype)
        buf = self.device.newBufferWithBytes_length_options_(values, values.nbytes, self.storage)
        if buf is None:
            raise MemoryError(f"Cannot upload {values.nbytes} bytes for a Metal DGTD table")
        return _Field(self, buf, (size,), dtype=dtype)

    def submit(self):
        """Publish a complete half-step before the next Yee command on the same queue."""
        if self.encoder is not None:
            self.encoder.endEncoding()
            self.encoder = None
            self.queue.submit(self.command)
            self.command = None

    def _encoder(self):
        if self.encoder is None:
            self.command = self.queue.commandBuffer()
            self.encoder = self.command.computeCommandEncoder()
        return self.encoder

    def capture(self, advance, ticks):
        """Pre-encode the repeated fine-clock work, including all nested tiers."""
        self.recording = []
        try:
            advance(ticks)
            dispatches = self.recording
        finally:
            self.recording = None
        descriptor = self.metal.MTLIndirectCommandBufferDescriptor.new()
        descriptor.setCommandTypes_(self.metal.MTLIndirectCommandTypeConcurrentDispatchThreads)
        descriptor.setInheritPipelineState_(False)
        descriptor.setInheritBuffers_(False)
        descriptor.setMaxKernelBufferBindCount_(max(len(d[-1]) for d in dispatches))
        count = len(dispatches)
        commands = self.device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options_(
            descriptor, count, self.storage
        )
        if commands is None:
            raise MemoryError(f"Cannot allocate {count} indirect Metal DGTD commands")
        constants, resources = {}, {}
        for i, (pipeline, extent, threads, args) in enumerate(dispatches):
            command = commands.indirectComputeCommandAtIndex_(i)
            command.setComputePipelineState_(pipeline)
            for index, arg in enumerate(args):
                if isinstance(arg, MetalBufferView):
                    buffer, offset = arg.buffer, arg.offset
                else:
                    data = _scalar(arg)
                    if data not in constants:
                        constants[data] = self.device.newBufferWithBytes_length_options_(data, len(data), self.storage)
                        if constants[data] is None:
                            raise MemoryError("Cannot allocate a Metal DGTD kernel argument")
                    buffer, offset = constants[data], 0
                resources[id(buffer)] = buffer
                command.setKernelBuffer_offset_atIndex_(buffer, offset, index)
            command.concurrentDispatchThreads_threadsPerThreadgroup_(extent, threads)
            # Indirect compute commands may overlap. Each Verlet shear must see
            # the previous curl, including flux and shared-edge scratch writes.
            command.setBarrier()
        resident = tuple(resources.values())
        usage = self.metal.MTLResourceUsageRead | self.metal.MTLResourceUsageWrite

        def replay():
            encoder = self._encoder()
            encoder.useResources_count_usage_(resident, len(resident), usage)
            encoder.executeCommandsInBuffer_withRange_(commands, (0, count))

        return replay

    def pipeline(self, name):
        """Build each specialised pipeline once per device and solve."""
        if name not in self.pipelines:
            descriptor = self.metal.MTLComputePipelineDescriptor.new()
            descriptor.setComputeFunction_(self._function(name))
            descriptor.setSupportIndirectCommandBuffers_(self.indirect)
            pipeline, *_, error = self.device.newComputePipelineStateWithDescriptor_options_reflection_error_(
                descriptor, 0, None, None
            )
            if pipeline is None:
                raise RuntimeError(f"Failed to build Metal DGTD {name}: {error}")
            self.pipelines[name] = pipeline
        return self.pipelines[name]

    def kernel(self, name, count, *fixed, block_size=None):
        """Prepare immutable buffer bindings and dispatch exactly the active rows."""
        if not count:
            return lambda *args: None
        pipeline = self.pipeline(name)
        if name == "csr_long":
            count *= pipeline.threadExecutionWidth()
        extent = self.metal.MTLSizeMake(int(count), 1, 1)
        maximum = pipeline.maxTotalThreadsPerThreadgroup()
        if block_size is not None and (block_size > maximum or count % block_size):
            raise ValueError(f"Invalid Metal thread group size {block_size} for {name} ({count} threads)")
        threads = self.metal.MTLSizeMake(int(block_size or min(64, maximum)), 1, 1)
        buffers, scalars = [], []
        for i, arg in enumerate(fixed):
            if isinstance(arg, MetalBufferView):
                buffers.append((arg.buffer, arg.offset, i))
            else:
                scalars.append((_scalar(arg), i))

        def run(*args):
            if self.recording is not None:
                if self.drive_table is not None:
                    args = self.drive_table.bind(name, args)
                self.recording.append((pipeline, extent, threads, fixed + args))
                return
            encoder = self._encoder()
            encoder.setComputePipelineState_(pipeline)
            for buffer, offset, index in buffers:
                encoder.setBuffer_offset_atIndex_(buffer, offset, index)
            for data, index in scalars:
                encoder.setBytes_length_atIndex_(data, len(data), index)
            for index, arg in enumerate(args, len(fixed)):
                if isinstance(arg, MetalBufferView):
                    encoder.setBuffer_offset_atIndex_(arg.buffer, arg.offset, index)
                    continue
                data = _scalar(arg)
                encoder.setBytes_length_atIndex_(data, len(data), index)
            encoder.dispatchThreads_threadsPerThreadgroup_(extent, threads)

        return run

    def ab_kernel(self, name, count, signature, *fixed, block_size=None):
        # Material histories are pole-major, so their stride is the active count.
        if name in ("bulk_verlet", "bulk_rk", "bulk_ab"):
            fixed = (count, *fixed)
        elif name in ("tier_mean", "tier_step"):
            # Each native-degree chunk contains whole E,H vector pairs.
            count, fixed = count // 3, (fixed[0], fixed[1] // 3, *fixed[2:])
        elif name == "hp_update":
            # CUDA uses null pointers for RK's absent tier and second
            # history. Metal needs valid buffers even on an inactive path.
            n, rules, table, state, cells, rhs, first, second = fixed
            ab = isinstance(second, MetalBufferView)
            fixed = (
                n, rules, table, state, cells if ab else rules, rhs, first,
                second if ab else first, int(ab),
            )
        elif name in ("indexed_faces", "ab_faces", "ab_volume", "mapped_face", "mapped_volume"):
            # The node counts are specialised at shader compile time.
            fixed = fixed[2:]
        elif name in ("verlet_indexed", "verlet_backing"):
            # One packed triple per node. The node count is a shader constant.
            count, fixed = count // 3, fixed[1:]
        elif name == "native_port_record":
            record = self.kernel(name, count, *fixed)
            return lambda offset: record(np.uint64(offset))
        return self.kernel(name, count, *fixed, block_size=block_size)

    def maxwell(self, op, state, drive, flux, rhs, wall_storage=None):
        if wall_storage is None:
            wall_storage = [self.zeros(max(1, op.history_size)) for _ in range(2)]
        return mapped_maxwell(self, op, state, drive, rhs, flux, wall_storage)

    def fused_affine(self, op):
        """Keep affine fluxes on chip, including incident traces and wall histories."""
        general = op.history_size or np.any(op.wall[..., 0]) or np.any(op.plus < -2)
        walls = self.buffer(op.wall) if general else None
        # Ghost traces on MPI cuts need the impedance of the donor cell.
        medium = getattr(op, "face_medium", op.medium)
        face = tuple(map(self.buffer, (op.ref.faces, op.plus, op.faces, medium)))
        volume = tuple(
            map(self.buffer, (op.ref.derivative.transpose(0, 2, 1), op.ref.lift.transpose(0, 2, 1), op.inverse))
        )

        def bind(group, fields, rhs, trace, storage, dt, history):
            groups = (len(group) + self.tile_cells - 1) // self.tile_cells
            extra = ()
            if general:
                law = op.ab_wall_coefficients(dt) if dt is not None else op.wall_coeff
                past = history if history is not None else (fields,) * 3
                extra = walls, self.buffer(law), trace, *storage, *past
            evaluate = self.kernel(
                "affine_boundary" if general else "affine_upwind",
                groups * self.tile_threads,
                self.buffer(group),
                *face,
                fields,
                *volume,
                rhs,
                len(group),
                *extra,
                block_size=self.tile_threads,
            )
            if general:
                return lambda index=0: evaluate(index if dt is None else 6)

            def stage(index=0):
                if index != 5:  # This path has no dynamic wall histories to commit.
                    evaluate()

            return stage

        return bind

    def ab_tier(self, op, group, state, past1, past2, mean, rhs):
        """Store just one index per element and update E or H as a triple."""
        size = 2 * op.n * len(group)
        args = (self.buffer(group), 2 * op.n, state, past1, past2)
        predict = self.kernel("tier_mean", size, *args, mean)
        advance = self.kernel("tier_step", size, *args, rhs)
        # Local predictions always cover a complete interval (ratio one).
        return lambda phase: predict(), advance

    def bind_energy(self, lookup, mass, weights):
        from .metal_observations import field_energy

        return field_energy(self, lookup, mass, weights)

    def integrator(self, state, residual, rhs):
        return self.kernel("rk_stage", state.size, state, residual, rhs)

    def verlet_curl(self, op, state, trace, rhs, strides):
        return _CenteredCurl(self, op, state, trace, rhs, strides)

    def verlet_stage(self, state, rhs, volume_size):
        return self.kernel("verlet_stage", state.size, state, rhs, volume_size)

    def planar_sources(self, op, rhs, sources, **options):
        from .metal2d import bind_sources

        return bind_sources(self, op, rhs, sources, **options)

    def planar_shear(self, matrix, state, step, materials):
        """Fuse a centered curl with its lossless or Ohmic midpoint update."""
        if any(poles for _, poles, _ in materials):
            return None
        writes = np.diff(matrix.indptr) != 0
        loss = np.zeros((len(writes), 2), np.float32)
        loss[:, 1] = 1
        for ids, _, params in materials:
            writes[ids] = True
            loss[ids] = params[1:3]
        # Kicks read E and write H, drifts do the reverse. Enforce this
        # invariant before using the same buffer as both source and target.
        if writes[matrix.indices].any():
            return None
        rows, indices, values = _sliced_rows(matrix)
        rows = rows[writes[rows[:, 0]]]
        advance = self.kernel(
            "planar_shear",
            len(rows),
            self.buffer(rows),
            self.buffer(indices),
            self.buffer(values),
            self.buffer(loss[rows[:, 0]]),
            state,
            step,
        )

        def shear(midpoint):
            advance()

        return shear

    def planar_matrix(self, matrix, src, dst):
        """Bind one standalone triangle tier, including any auxiliary rows."""
        tables = _planar_slices(matrix)
        if tables is None:
            return self.matrix(matrix, src, dst)
        return self.kernel("planar_sliced", matrix.shape[0], *map(self.buffer, tables), src, dst)

    def matrix(self, matrix, src, dst, bias=None):
        if max(matrix.nnz, *matrix.shape) > np.iinfo(np.int32).max:
            raise ValueError("DGTD coupling matrix exceeds Metal index range")
        n = matrix.shape[0]
        # The Yee-to-DG trace has many short, irregular rows. Tiny operators
        # and long feedback rows favour plain CSR and SIMD reduction respectively.
        if bias is None and n >= 1024 and 4 * n <= matrix.nnz <= 32 * n:
            if np.diff(matrix.indptr).max() <= 64:
                tables = map(self.buffer, _sliced_rows(matrix))
                return self.kernel("sliced", n, *tables, src, dst)
        kernel = "csr_long" if matrix.nnz > 32 * n else "csr"
        return self.kernel(
            kernel,
            n,
            self.buffer(matrix.indptr),
            self.buffer(matrix.indices),
            self.buffer(matrix.data),
            src,
            dst,
            dst if bias is None else bias,
            int(bias is not None),
        )

    def add_edge_impulse(self, edges, impulse):
        return self.kernel("add_edge_impulse", edges.size, edges, impulse)

    def fields(self, grid, prefix, ids, buffer, *, store):
        fields = [MetalBufferView(getattr(grid, prefix + axis + "_dev")) for axis in "xyz"]
        return self.kernel(
            "yee_transfer",
            len(ids),
            np.uint64(grid.Ex.size),
            self.buffer(np.asarray(ids, dtype=np.uint64)),
            *fields,
            buffer,
            int(store),
        )


def _scalar(value):
    if isinstance(value, bytes):
        return value
    if isinstance(value, np.uint64):
        return value.tobytes()
    if isinstance(value, (int, np.integer)):
        return np.int32(value).tobytes()
    return np.float32(value).tobytes()


class MetalRuntime(DGTDRuntime):
    """Encode one ordered batch per Yee half-step, sharing the host's command queue."""

    def __init__(self, updates):
        grid = updates.grid
        self.backend = Metal(grid.dgtd_geometry.op, updates.dev, updates.cmdqueue, grid.storage, updates.opts)
        super().__init__(grid, self.backend)
        # All tiers now own their bindings. Release the table cache's references.
        self.backend._mapped.clear()
        self.backend.submit()  # Gather initial H before the first Yee update.

    def magnetic(self):
        super().magnetic()
        self.backend.submit()

    def electric(self):
        super().electric()
        self.backend.submit()
