"""Device-resident surface impedance for 2D and 3D Metal FDTD grids."""

from pathlib import Path

import numpy as np

from .impedance_packing import _pack_edges, _scratch_rows, _split_traces


def upload(updates, array):
    """Copy a contiguous table into shared storage owned by the Metal device."""
    data = np.ascontiguousarray(array)
    if not data.nbytes:
        raise ValueError("Cannot bind an empty Metal impedance table")
    buffer = updates.dev.newBufferWithBytes_length_options_(
        data, data.nbytes, updates.metal.MTLResourceStorageModeShared
    )
    if buffer is None:
        raise MemoryError(f"Cannot allocate {data.nbytes} bytes for a Metal impedance table")
    return buffer


def library(updates, source, *, precise=False):
    options = updates.opts
    if precise:
        # Preserve the residuals of the compensated split curl.
        options = updates.metal.MTLCompileOptions.new()
        options.setFastMathEnabled_(False)
    lib, error = updates.dev.newLibraryWithSource_options_error_(source, options, None)
    if lib is None:
        raise RuntimeError(f"Failed to compile Metal impedance kernels: {error}")
    return lib


def pipeline(updates, lib, name):
    function = lib.newFunctionWithName_(name)
    if function is None:
        raise RuntimeError(f"Missing Metal impedance kernel {name}")
    state, error = updates.dev.newComputePipelineStateWithFunction_error_(function, None)
    if state is None:
        raise RuntimeError(f"Failed to build Metal {name} pipeline: {error}")
    return state


def _bind(updates, lib, name, count, *buffers):
    """Prepare the immutable dispatch once. All grids share the same ordered queue."""
    queue = updates.cmdqueue
    kernel = pipeline(updates, lib, name)
    extent = updates.metal.MTLSizeMake(int(count), 1, 1)
    group = updates.metal.MTLSizeMake(min(128, kernel.maxTotalThreadsPerThreadgroup()), 1, 1)
    bindings = tuple(enumerate(buffers))

    def dispatch():
        command = queue.commandBuffer()
        encoder = command.computeCommandEncoder()
        encoder.setComputePipelineState_(kernel)
        for index, buffer in bindings:
            encoder.setBuffer_offset_atIndex_(buffer, 0, index)
        encoder.dispatchThreads_threadsPerThreadgroup_(extent, group)
        encoder.endEncoding()
        queue.submit(command)

    return dispatch


def _view(buffer, count):
    """Read shared storage after the owner's final queue synchronization."""
    return np.frombuffer(buffer.contents().as_buffer(count * 4), np.float32, count)


class MetalSplitOutputs:
    """Gather native side fields without draining the shared command queue."""

    def __init__(self, updates, plan):
        grid, wall = updates.grid, updates.impedance
        self.kernel = pipeline(updates, wall.split_library, "sample_split_fields")
        self.first_h = np.uint64(6 * grid.Ex.size + wall.system.split.extra_e.size)
        fields = [getattr(grid, name + "_dev") for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
        self._buffers = []

        def bind(batch):
            sources = upload(updates, np.asarray(batch.sources, dtype=np.int64))
            values = upload(updates, batch.values)
            self._buffers.append((batch, values))
            return batch.sources.size, (sources, values, *fields, wall._extra_e, wall._extra_h)

        self.receivers = bind(plan.receivers) if plan.receivers is not None else None
        self.snapshots = {i: bind(batch) for i, batch in plan.snapshots.items()}

    def store(self, updates, iteration):
        if self.receivers is not None:
            count, buffers = self.receivers
            updates._dispatch_1d(
                self.kernel, (np.uint64(iteration * count), self.first_h), buffers, count
            )
        snapshot = self.snapshots.get(iteration)
        if snapshot is not None:
            count, buffers = snapshot
            updates._dispatch_1d(self.kernel, (np.uint64(0), self.first_h), buffers, count)

    def download(self):
        for batch, values in self._buffers:
            batch.values[:] = _view(values, batch.values.size).reshape(batch.values.shape)

    def download_receivers(self, start, stop):
        """Read the requested rows after the convergence check synchronizes the queue."""
        if self.receivers is not None and start < stop:
            batch, values = self._buffers[0]
            shared = _view(values, batch.values.size).reshape(batch.values.shape)
            batch.values[start:stop] = shared[start:stop]


class MetalImpedance:
    """Solve each owned tangential E edge and its Foster and bulk states together."""

    def __init__(self, updates, *, driven=()):
        grid = updates.grid
        self.system = system = grid.impedance_surfaces
        self._pml = self._advance = self.delta_e = None
        self.magnetic = None
        if system is None or (not system.edge_count and getattr(grid, "split_outputs", None) is None):
            return
        if grid.Ex.dtype != np.float32 or system.edge_runtime.dtype != np.float32:
            raise ValueError("Metal impedance boundaries require single precision")
        stencils, schedule, cells, rows, self._y_map, self._p_map = _pack_edges(
            system, grid.Ex.shape, driven
        )
        pml = _scratch_rows(stencils, stencils["pml_scale"] != 0, "start_pml")
        self.delta_rows = rows[_scratch_rows(stencils, stencils["start_delta"] == 0, "start_delta")]
        wide = grid.Ex.size > np.iinfo(np.uint32).max
        split = getattr(system, "split", None)
        # Compile out unused states and their buffer bindings. A static wall
        # outside the PML requires just the packed geometry and six Yee fields.
        defines = {
            "STENCIL_BYTES": stencils.dtype.itemsize,
            "CELL_INDEX": "ulong" if wide else "uint",
            "FOSTER_PORTS": (1 + int(stencils["order"][:, 1].any())) if self._y_map.size else 0,
            "BULK_POLES": self._p_map.size,
            "PML_EDGES": int(bool(pml.size)),
            "DRIVEN_EDGES": int(bool(self.delta_rows.size)),
            "FROZEN_EDGES": int(stencils["frozen"].any()),
            "SPLIT": int(split is not None),
            "H_TERMS": stencils["h_component"].shape[1],
            "FIELD_STRIDE": f"{grid.Ex.size}ul",
        }
        header = "".join(f"#define {key} {value}\n" for key, value in defines.items())
        source = Path(__file__).with_suffix(".metal").read_text(encoding="utf-8")
        lib = library(updates, header + source, precise=split is not None)
        fields = [getattr(grid, name + "_dev") for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
        if split is not None:
            self.split_library = lib
            # A split may own only electric or only magnetic samples, but
            # Metal requires a nonempty buffer at every declared binding.
            dummy = np.zeros(1, dtype=np.float32)
            self._extra_e = upload(updates, split.extra_e if split.extra_e.size else dummy)
            self._extra_h = upload(updates, split.extra_h if split.extra_h.size else dummy)
            # A PEC-covered sheet can retain normal H output while every
            # sparse E update is clamped. Other, ordinary walls may remain.
            if not system.edge_count:
                return
            traces = _split_traces(system, stencils, rows)
            traces = upload(updates, traces if traces.size else np.zeros(1, dtype=np.int32))
            plan = split.magnetic_plan(grid)
            if len(plan[0]):
                self.magnetic = _bind(
                    updates, lib, "split_magnetic", len(plan[0]),
                    *(upload(updates, a) for a in plan), self._extra_e, self._extra_h, *fields
                )
        positions = upload(updates, cells.astype(np.uint64 if wide else np.uint32))
        args = [upload(updates, schedule), upload(updates, stencils.view(np.uint8)), positions]
        if self._y_map.size:
            self._y = upload(updates, system.state_y[self._y_map])
            args.extend(
                (upload(updates, np.column_stack((system.model_f, system.model_q))), self._y)
            )
        if self._p_map.size:
            # Each complex pair occupies one float2. Lay out the three sets of
            # coefficients in the same pole-major order as the live states.
            coeff = system.pole_coeffs[self._p_map].reshape(-1, 3, 2).transpose(1, 0, 2)
            self._p = upload(updates, system.state_p[self._p_map])
            args.extend((upload(updates, coeff), self._p))
        if pml.size:
            pairs = np.column_stack((pml, system.edge_info[rows[pml], 0]))
            self._old = upload(updates, np.zeros(pml.size, np.float32))
            self._pml = _bind(
                updates,
                lib,
                "save_pml",
                pml.size,
                upload(updates, pairs),
                positions,
                self._old,
                *fields[:3],
            )
            args.append(self._old)
        if self.delta_rows.size:
            self.delta_e = upload(updates, np.zeros(len(self.delta_rows), np.float32))
            args.append(self.delta_e)
        if split is not None:
            args.extend((traces, self._extra_e, self._extra_h))
        self._advance = _bind(updates, lib, "advance", 32 * len(schedule), *args, *fields)

    def before_pml(self):
        if self._pml is not None:
            self._pml()

    def update(self):
        if self._advance is not None:
            self._advance()

    def convergence_state(self, values):
        """Find the packed live state. Its squared norm is permutation invariant."""
        if self._advance is None or not values.size:
            return None
        if values is self.system.state_y:
            return self._y if self._y_map.size else None
        if values is self.system.state_p:
            return self._p if self._p_map.size else None
        if self.system.split is not None:
            if values is self.system.split.extra_e:
                return self._extra_e
            if values is self.system.split.extra_h:
                return self._extra_h
        raise ValueError("Unknown surface-impedance state")

    def download(self):
        """Restore CPU model order once the main and auxiliary grids have completed."""
        if self._advance is None:
            return
        if self._y_map.size:
            self.system.state_y[self._y_map] = _view(self._y, self._y_map.size)
        if self._p_map.size:
            self.system.state_p[self._p_map] = _view(self._p, 2 * self._p_map.size).reshape(-1, 2)
        split = getattr(self.system, "split", None)
        if split is not None:
            if split.extra_e.size:
                split.extra_e[:] = _view(self._extra_e, split.extra_e.size)
            if split.extra_h.size:
                split.extra_h[:] = _view(self._extra_h, split.extra_h.size)
