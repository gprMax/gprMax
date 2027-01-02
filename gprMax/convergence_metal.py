"""Metal reductions of live Yee energy, wall histories and surface spectra."""

import logging
from functools import partial
from pathlib import Path
from weakref import proxy

import numpy as np

from .updates.metal_impedance import pipeline, upload

logger = logging.getLogger(__name__)


def _region_dtype(real):
    return np.dtype([
        ("count", "u8"), ("start", "u8"), ("strides", "u8", 3), ("id_start", "u8"),
        ("ny", "u4"), ("nz", "u4"), ("kind", "u4"), ("first", "u4"), ("blocks", "u4"),
        ("impedance", real), ("threshold", real),
    ], align=True)


def _scratch(updates, count):
    """Allocate zero-initialised float4 rows in shared storage."""
    buffer = updates.dev.newBufferWithLength_options_(int(count) * 16, 0)
    if buffer is None:
        raise MemoryError(f"Cannot allocate {count} Metal convergence rows")
    return buffer


def _read(buffer):
    """Read only the final scaled sums after queue synchronisation."""
    data = buffer.contents().as_buffer(buffer.length())
    rows = np.frombuffer(data, np.float32).reshape(-1, 4).astype(np.float64)
    return rows[:, :3] * np.square(rows[:, 3:])


class _Reduction:
    """Combine consecutive SIMD-group sums into one result per region or bin."""

    def __init__(self, updates, lib, starts, walls=0):
        self.count = len(starts) - 1
        self.partials = _scratch(updates, starts[-1])
        self.result = _scratch(updates, self.count)
        self.peaks = _scratch(updates, max(1, walls))
        self.kernel = pipeline(updates, lib, "finish")
        self.scalars = (
            np.uint32(self.count - walls), np.float32(updates.grid.convergence.spec.energy_tolerance)
        )
        self.buffers = (
            upload(updates, np.array(starts, np.uint32)), self.partials, self.peaks, self.result
        )

    def dispatch(self, updates):
        width = self.kernel.threadExecutionWidth()
        updates._dispatch_1d(
            self.kernel, self.scalars, self.buffers, self.count * width, group_size=width
        )


def _surface_groups(updates):
    collector = updates.ntff_collector.frequency
    surface = updates.grid.convergence.ports
    records = {r.monitor._accumulators[r.component]: r for r in collector.records}
    incident = dict(collector.incident_records)
    for monitor in surface.monitors:
        if monitor in incident:
            yield 0, [(r, None) for r in incident[monitor]]
        for name, _, parts, weights in surface.groups(monitor):
            sign = 1 if name == "field" else -1
            yield sign, [(records[a], weights[a]) for a in parts]


class _SurfaceNorms:
    """Retain one weighted complex snapshot per NTFF channel on the device."""

    def __init__(self, updates, lib):
        self.kernel = pipeline(updates, lib, "surface_norms")
        self.width = width = self.kernel.threadExecutionWidth()
        groups = list(_surface_groups(updates))
        count = sum(r.nfrequencies for _, parts in groups for r, _ in parts)
        # Cap scratch at 8 MiB or one row per frequency and component.
        limit = max(1, min(128, (1 << 19) // count))
        self.calls = []
        self.slices = []
        starts = [0]
        for sign, parts in groups:
            frequencies = parts[0][0].nfrequencies
            largest = max(r.npatches for r, _ in parts)
            blocks = min(limit, (largest + width - 1) // width)
            for i, (record, weights) in enumerate(parts):
                buffers = tuple(
                    record.device[k] for k in ("inside_real", "inside_imag", "outside_real", "outside_imag")
                )
                weight = upload(updates, np.asarray(weights, np.float32)) if sign else buffers[0]
                previous = _scratch(updates, (record.total + 1) // 2)
                params = np.array([blocks, record.npatches, starts[-1] + i * blocks, len(parts)], np.uint32)
                self.calls.append((
                    (params, np.int32(sign)), (*buffers, weight, previous), frequencies * blocks * width
                ))
            base = len(starts) - 1
            self.slices.append(slice(base, base + frequencies))
            for _ in range(frequencies):
                starts.append(starts[-1] + len(parts) * blocks)
        self.reduce = _Reduction(updates, lib, starts)
        self.first = True

    def dispatch(self, updates):
        for scalars, buffers, count in self.calls:
            updates._dispatch_1d(
                self.kernel, scalars, (*buffers, self.reduce.partials), count, group_size=self.width
            )
        self.reduce.dispatch(updates)

    def __call__(self):
        norms = np.sqrt(_read(self.reduce.result))
        if not np.isfinite(norms).all():
            raise FloatingPointError("Nonfinite surface spectrum during convergence check")
        first, self.first = self.first, False
        return tuple((*norms[s].T[:, :, None], first) for s in self.slices)


class _Reduction64:
    """Bind both reduction passes of a shared-memory binary64 grid."""

    def __init__(self, device, width, calls, starts, wall_start, tolerance):
        partials = device.zeros(starts[-1])
        self.result = device.zeros(len(calls))
        self.peaks = device.zeros(max(1, len(calls) - wall_start))
        self.calls = [
            device.kernel(
                "integrate64", count, params.tobytes(), *buffers, partials, block_size=width
            )
            for params, buffers, count in calls
        ]
        self.calls.append(device.kernel(
            "finish64", width * len(calls), wall_start, np.float64(tolerance).tobytes(),
            device.buffer(np.array(starts, np.int32)), partials, self.peaks, self.result,
            block_size=width,
        ))

    def __call__(self):
        for call in self.calls:
            call()
        return self.result.get()


class MetalConvergence:
    """Bind the strided, sparse and packed regions once for each solve."""

    def __init__(self, updates):
        # The owner already retains this plan. Avoid retaining a complete
        # field grid and NTFF history between successive solves.
        self.updates = proxy(updates)
        self.hybrid = getattr(updates, "hybrid", None)
        self.real = np.float64 if self.hybrid else np.float32
        self.region = _region_dtype(self.real)
        self.calls = []
        self.starts = [0]
        self.scales = []
        self.surfaces = None
        if self.hybrid:
            self.width = self.hybrid.pipeline("integrate64").threadExecutionWidth()
            self.upload = self.hybrid.buffer
            self._bind(updates)
            self.reduce = _Reduction64(
                self.hybrid, self.width, self.calls, self.starts,
                self.wall_start, updates.grid.convergence.spec.energy_tolerance,
            )
            return

        options = updates.metal.MTLCompileOptions.new()
        # The kernels must detect nonfinite samples on the live plane.
        options.setFastMathEnabled_(False)
        source = Path(__file__).with_suffix(".metal").read_text(encoding="utf-8")
        lib, error = updates.dev.newLibraryWithSource_options_error_(source, options, None)
        if lib is None:
            raise RuntimeError(f"Failed to compile Metal convergence kernels: {error}")
        self.kernel = pipeline(updates, lib, "integrate")
        self.width = self.kernel.threadExecutionWidth()
        self.upload = partial(upload, self.updates)
        self._bind(updates)
        self.reduce = _Reduction(updates, lib, self.starts, len(self.calls) - self.wall_start)
        if updates.grid.ntff_monitors and updates.grid.convergence.spec.dft_tolerance is not None:
            try:
                self.surfaces = _SurfaceNorms(updates, lib)
            except MemoryError:
                logger.warning(
                    "Insufficient Metal memory for NTFF convergence history. "
                    "Using host surface comparisons for this run."
                )

    def _bind(self, updates):
        grid = updates.grid
        monitor = grid.convergence
        histories = []
        owners = [updates, *(guide.aux_updates for guide in grid.virtual_waveguides)]
        for integral, owner in zip(monitor.integrals, owners, strict=True):
            wall = owner.hybrid.wall if self.hybrid else owner.impedance
            self._energy(integral, wall)
            if wall is not None:
                for values, _ in integral.wall_states:
                    state = wall.convergence_state(values)
                    if state is not None:
                        histories.append(state)
        for wave, first, stop, threshold in monitor.lines:
            lines = [("E_fields", stop, 1.0), ("H_fields", stop, wave.materialZ)]
            if wave.axial:
                end = wave.origin_axial + 1
                lines.extend((("E_fields_s", end, 1.0), ("H_fields_s", end, wave.materialZ)))
            for name, end, scale in lines:
                host = getattr(wave, name)
                if self.hybrid:
                    # The OpenMP line update and Metal reduction share the
                    # same live array from the first checkpoint onward.
                    field = self.upload(host)
                    setattr(wave, name, field.get().reshape(host.shape))
                    setattr(wave, name + "_storage", field.buffer)
                else:
                    field = getattr(wave, name + "_dev").buffer
                self._add(
                    field, host=host, view=host[None, :, first:end], impedance=scale, threshold=threshold,
                )
        self.wall_start = len(self.calls)
        for state in histories:
            self._add(state)

    def _energy(self, integral, wall):
        grid = integral.grid
        volume = 0.5 * integral.volume
        tables = {}

        def field(name):
            return grid.metal64.fields[name] if self.hybrid else getattr(grid, name + "_dev")

        for name, region, scale, coefficient in integral.terms:
            host = getattr(grid, name)
            device = field(name)
            ids = weights = None
            id_start = 0
            if np.isscalar(coefficient):
                scale *= coefficient
            else:
                if id(coefficient) not in tables:
                    tables[id(coefficient)] = self.upload(np.asarray(coefficient, self.real))
                weights = tables[id(coefficient)]
                ids = grid.metal64.ids if self.hybrid else grid.ID_dev
                id_start = grid.IDlookup[name] * grid.ID.strides[0] // grid.ID.itemsize
            self._add(
                device, volume * scale, ids=ids, weights=weights, id_start=id_start,
                host=host, view=host[region],
            )
        for name, coords, weights in integral.boundary_terms:
            if weights.size:
                indices = np.ravel_multi_index(coords, getattr(grid, name).shape)
                self._add(
                    field(name), volume, offsets=self.upload(indices.astype(np.uint64)),
                    weights=self.upload(weights.astype(self.real, copy=False)),
                )
        if wall is not None:
            for values, weights in integral.split_terms:
                state = wall.convergence_state(values)
                if state is not None:
                    self._add(state, volume, weights=self.upload(weights.astype(self.real, copy=False)))

    def _add(
        self, field, scale=None, *, host=None, view=None, weights=None, ids=None,
        id_start=0, offsets=None, impedance=1.0, threshold=None,
    ):
        size = field.size if self.hybrid else field.length() // 4
        start = ny = nz = kind = 0
        strides = (0, 0, 0)
        if view is not None:
            size = view.size
            start = (view.ctypes.data - host.ctypes.data) // host.itemsize
            strides = tuple(s // host.itemsize for s in view.strides)
            ny, nz = view.shape[1:]
        if offsets is not None:
            size = offsets.size if self.hybrid else offsets.length() // 8
            kind = 2
        elif ids is not None:
            kind = 1
        elif weights is not None:
            kind = 3
        elif threshold is not None:
            kind = 4
        if not size:
            return
        if scale is not None:
            self.scales.append(scale)
        blocks = min(1024, (size + self.width - 1) // self.width)
        params = np.array([(
            size, start, strides, id_start, ny, nz, kind, self.starts[-1], blocks,
            impedance, threshold or 0,
        )], self.region)
        # Metal requires a valid resource at unused read-only bindings too.
        buffers = (field, ids or field, weights or field, offsets or field)
        self.calls.append((params, buffers, blocks * self.width))
        self.starts.append(self.starts[-1] + blocks)

    def _native(self):
        for params, buffers, count in self.calls:
            self.updates._dispatch_1d(
                self.kernel, (params,), (*buffers, self.reduce.partials), count, group_size=self.width
            )
        self.reduce.dispatch(self.updates)
        if self.surfaces is not None:
            self.surfaces.dispatch(self.updates)
        self.updates.cmdqueue.synchronise()
        return _read(self.reduce.result)[:, 0]

    def __call__(self):
        values = self.reduce() if self.hybrid else self._native()
        n = len(self.scales)
        if not np.isfinite(values[n:self.wall_start]).all():
            raise FloatingPointError("Nonfinite FDTD plane-wave field during convergence check")
        if not np.isfinite(values[self.wall_start:]).all():
            raise FloatingPointError("Nonfinite FDTD surface-impedance state during convergence check")
        # Apply SI volume factors in double precision to the reduced regional sums.
        return float(np.dot(values[:n], self.scales)), bool(values[n:].any())
