"""Single-precision DGTD subgrids on the Metal queue of the owning Yee grid."""

from pathlib import Path

import numpy as np

from gprMax.grid.metal_grid import MetalBufferView

from .mapped import _lifts
from .runtime import DGTDRuntime

# On small meshes PyObjC dispatch dominates. Above this many volume nodes,
# ordinary serial encoding avoids the extra indirect-command barriers.
_INDIRECT_NODE_LIMIT = 8192


def _sliced_rows(matrix):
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
    slots = np.repeat(base - width * matrix.indptr[:-1].astype(np.int64), lengths)
    slots += width * np.arange(matrix.nnz)
    indices = np.zeros(offsets[-1], np.int32)
    values = np.zeros(offsets[-1], np.float32)
    indices[slots] = matrix.indices
    values[slots] = matrix.data
    return rows, indices, values


class _Field(MetalBufferView):
    """Contiguous float32 state or a first-axis slice of one shared Metal buffer."""

    def __init__(self, backend, buffer, shape, offset=0):
        super().__init__(buffer, offset)
        self.backend, self.shape = backend, shape
        self.size = int(np.prod(shape))

    def __getitem__(self, key):
        start, stop, step = key.indices(self.shape[0])
        if step != 1:
            raise ValueError("DGTD device views require a contiguous slice")
        offset = self.offset + 4 * start * int(np.prod(self.shape[1:]))
        return _Field(self.backend, self.buffer, (stop - start, *self.shape[1:]), offset)

    def reshape(self, shape):
        if np.prod(shape) != self.size:
            raise ValueError("Inconsistent DGTD field dimensions")
        return _Field(self.backend, self.buffer, shape, self.offset)

    def get(self):
        """Synchronise and return a live view. Copy before submitting more GPU work."""
        self.backend.submit()
        self.backend.queue.synchronise()
        data = self.buffer.contents().as_buffer(self.offset + self.size * 4)
        return np.frombuffer(data, np.float32, self.size, self.offset).reshape(self.shape)

    def __array__(self, dtype=None, copy=None):
        values = self.get()
        return values.astype(dtype or values.dtype, copy=bool(copy))

    def bind_surface_dft(self, indices, frequencies):
        return _SurfaceSpectrum(self.backend, indices, frequencies)


class _SurfaceSpectrum:
    """Gather only the surface nodes and keep complex DFT sums on the device."""

    def __init__(self, backend, indices, frequencies):
        self.sums = backend.zeros(2 * indices.size * frequencies)
        self.accumulate = backend.kernel("surface_dft", indices.size, backend.buffer(indices), self.sums, indices.size)

    def record(self, fields, coeff):
        # Pass a tile of complex weights by value, well within setBytes' 4 KiB limit.
        for first in range(0, len(coeff), 64):
            weights = coeff[first : first + 64].astype(np.complex64)
            self.accumulate(fields, first, len(weights), weights.tobytes())

    def get(self):
        return self.sums.get().view(np.complex64)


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
    """Keep the mesh, coupling operators and every Verlet tier resident on the GPU."""

    def __init__(self, updates):
        self.device, self.queue = updates.dev, updates.cmdqueue
        self.metal, self.storage = updates.metal, updates.grid.storage
        op = updates.grid.dgtd_geometry.op
        self.indirect = op.k * op.n <= _INDIRECT_NODE_LIMIT
        # Each run has a single polynomial degree. Constant dimensions let Metal
        # simplify the node indexing and unroll the small reference operators.
        source = f"constant int np = {op.n}, nf = {op.nf};\n"
        source += Path(__file__).with_name("subgrid.metal").read_text(encoding="utf-8")
        self.library, error = self.device.newLibraryWithSource_options_error_(source, updates.opts, None)
        if self.library is None:
            raise RuntimeError(f"Failed to compile Metal DGTD kernels: {error}")
        self.pipelines = {}
        self.encoder = None
        self.recording = None

    def zeros(self, size):
        # Metal zero-initialises new allocations. Empty CSR/edge sets need a
        # valid binding even when none of their entries will be dereferenced.
        buffer = self.device.newBufferWithLength_options_(max(1, int(size)) * 4, self.storage)
        if buffer is None:
            raise MemoryError(f"Cannot allocate {size} Metal DGTD field values")
        return _Field(self, buffer, (size,))

    def buffer(self, array):
        """Upload a fixed table, using 64-bit indices only for the surrounding Yee grid."""
        dtype = np.float32 if array.dtype.kind == "f" else np.int32
        if array.dtype == np.uint64:
            dtype = np.uint64
        with np.errstate(over="raise"):
            values = np.ascontiguousarray(array, dtype=dtype).ravel()
        if not values.size:
            values = np.zeros(1, dtype=dtype)
        buf = self.device.newBufferWithBytes_length_options_(values, values.nbytes, self.storage)
        if buf is None:
            raise MemoryError(f"Cannot upload {values.nbytes} bytes for a Metal DGTD table")
        return MetalBufferView(buf)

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

    def kernel(self, name, count, *fixed):
        """Prepare immutable buffer bindings and dispatch exactly the active rows."""
        if not count:
            return lambda *args: None
        if name not in self.pipelines:
            descriptor = self.metal.MTLComputePipelineDescriptor.new()
            descriptor.setComputeFunction_(self.library.newFunctionWithName_(name))
            descriptor.setSupportIndirectCommandBuffers_(self.indirect)
            pipeline, *_, error = self.device.newComputePipelineStateWithDescriptor_options_reflection_error_(
                descriptor, 0, None, None
            )
            if pipeline is None:
                raise RuntimeError(f"Failed to build Metal DGTD {name}: {error}")
            self.pipelines[name] = pipeline
        pipeline = self.pipelines[name]
        if name == "csr_long":
            count *= pipeline.threadExecutionWidth()
        extent = self.metal.MTLSizeMake(int(count), 1, 1)
        threads = self.metal.MTLSizeMake(min(64, pipeline.maxTotalThreadsPerThreadgroup()), 1, 1)
        buffers, scalars = [], []
        for i, arg in enumerate(fixed):
            if isinstance(arg, MetalBufferView):
                buffers.append((arg.buffer, arg.offset, i))
            else:
                scalars.append((_scalar(arg), i))

        def run(*args):
            if self.recording is not None:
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

    def ab_kernel(self, name, count, signature, *fixed):
        # Material histories are pole-major, so their stride is the active count.
        if name == "bulk_verlet":
            fixed = (count, *fixed)
        elif name == "verlet_indexed":
            # One packed triple per node. The node count is a shader constant.
            count, fixed = count // 3, fixed[1:]
        elif name == "native_port_record":
            record = self.kernel(name, count, *fixed)
            return lambda offset: record(np.uint64(offset))
        return self.kernel(name, count, *fixed)

    def verlet_curl(self, op, state, trace, rhs, strides):
        return _CenteredCurl(self, op, state, trace, rhs, strides)

    def verlet_stage(self, state, rhs, volume_size):
        return self.kernel("verlet_stage", state.size, state, rhs, volume_size)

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
        from gprMax.user_objects import cmds_multiuse as multi
        from gprMax.user_objects import cmds_output as output

        grid = updates.grid
        supported = (
            multi.Rx,
            multi.RxArray,
            output.Snapshot,
            output.NTFFSurface,
            output.NTFFFrequencyTransform,
            output.NTFFFarField,
            output.NTFFFarFieldArray,
        )
        for obj in getattr(grid, "dgtd_case_children", grid.dgtd_region.runtime_children):
            if not isinstance(obj, supported):
                raise ValueError(
                    f"Metal DGTD does not support {type(obj).__name__} inside the subgrid. "
                    "Place sources on the Yee grid or use CPU or CUDA."
                )
        if len(grid.dgtd_geometry.op.wall_coeff) > 1:
            raise ValueError("Metal DGTD supports PEC and PMC walls. Use CPU or CUDA for impedance walls.")
        self.backend = Metal(updates)
        super().__init__(grid, self.backend)
        self.backend.submit()  # Gather initial H before the first Yee update.
        if self.backend.indirect:
            # Bound command storage on fine meshes and never split a nested block.
            ticks = self.ticks_per_half
            batch = max(n for n in range(1, min(ticks, 16) + 1) if ticks % n == 0)
            self.graph = self.backend.capture(self._advance, batch)
            self.repeats = ticks // batch

    def magnetic(self):
        super().magnetic()
        self.backend.submit()

    def electric(self):
        super().electric()
        self.backend.submit()
