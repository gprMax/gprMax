"""Single-precision Metal Huygens surface coupling on the main Yee command queue.

Compile the same staggered face tables and precursor slices as CUDA into
address maps at setup. Each fine step then needs only device data and the
time interpolation weights. Serial dispatch preserves the two contributions
to an edge common to adjacent faces.
"""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from gprMax.grid.metal_grid import MetalGrid
from gprMax.updates.metal_updates import MetalUpdates

from .cuda_precursor_nodes import _axis_weights, _descriptor, _spline_axis_weights
from .cuda_subgrid_interface import IS_ELECTRIC, IS_MAGNETIC, OS_ELECTRIC, OS_MAGNETIC
from .precursor_nodes import (
    PrecursorNodes,
    PrecursorNodesEqualResolution,
    PrecursorNodesFiltered,
    calculate_weighting_coefficients,
)
from .subgrid_hsg import SubGridHSG
from .updates import HSGPhases


class _Kernels:
    """Share a Metal library and pipelines across this model's HSG regions."""

    def __init__(self, updates):
        self.device, self.queue = updates.dev, updates.cmdqueue
        self.size = updates.metal.MTLSizeMake
        text = Path(__file__).with_suffix(".metal").read_text(encoding="utf-8")
        library, error = self.device.newLibraryWithSource_options_error_(text, updates.opts, None)
        if library is None:
            raise RuntimeError(f"Cannot compile Metal HSG kernels: {error}")
        self.pipelines = {}
        for name in ("gather_taps", "resample_axis", "correct_face"):
            function = library.newFunctionWithName_(name)
            pipeline, error = self.device.newComputePipelineStateWithFunction_error_(function, None)
            if pipeline is None:
                raise RuntimeError(f"Cannot build Metal HSG pipeline {name}: {error}")
            self.pipelines[name] = pipeline

    def upload(self, data, dtype=np.float32):
        values = np.ascontiguousarray(data, dtype)
        buf = self.device.newBufferWithBytes_length_options_(values, values.nbytes, 0)
        if buf is None:
            raise MemoryError(f"Cannot upload {values.nbytes} bytes for Metal HSG")
        return buf

    def zeros(self, count):
        buf = self.device.newBufferWithLength_options_(4 * int(count), 0)
        if buf is None:
            raise MemoryError(f"Cannot allocate {count} Metal HSG samples")
        return buf

    @contextmanager
    def commands(self):
        command = self.queue.commandBuffer()
        encoder = command.computeCommandEncoder()

        def dispatch(name, count, *buffers):
            encoder.setComputePipelineState_(self.pipelines[name])
            for i, value in enumerate(buffers):
                if isinstance(value, bytes):
                    encoder.setBytes_length_atIndex_(value, len(value), i)
                else:
                    encoder.setBuffer_offset_atIndex_(value, 0, i)
            encoder.dispatchThreads_threadsPerThreadgroup_(
                self.size(int(count), 1, 1), self.size(128, 1, 1)
            )

        try:
            yield dispatch
        finally:
            encoder.endEncoding()
        self.queue.submit(command)


def _axis(gpu, source, target, order, width, step, rows):
    if order == 1:
        first, fraction = _axis_weights(source, target)
        weights = np.column_stack((1 - fraction, fraction))
    else:
        first = np.zeros(len(target), np.uint32)
        weights = _spline_axis_weights(source, target, order)
    shape = np.array([width, weights.shape[1], step, rows], np.uint32).tobytes()
    return shape, gpu.upload(first, np.uint32), gpu.upload(weights)


class _Slice:
    """Two time levels of one tangential component on one inner face."""

    def __init__(self, gpu, nodes, spec, magnetic):
        name, coords, *taps, field = spec
        if magnetic:
            lower = any(face in name for face in ("left", "front", "bottom"))
            distance = nodes.l_weight if lower else nodes.r_weight
            weights = calculate_weighting_coefficients(distance, nodes.ratio)
        else:
            weights = (1.0,)
        if nodes.sub_grid.filter:
            # Fold the symmetric FIR into the staggered H interpolation.
            weights = np.convolve(weights, (0.25, 0.5, 0.25))
        taps = [_descriptor(field.shape, selection) for selection in taps]
        if any(t[1:] != taps[0][1:] for t in taps) or len(taps) != len(weights):
            raise ValueError(f"Inconsistent HSG tap layout on {name}")
        _, sa, sb, a, b = taps[0]
        bases = [t[0] for t in taps] + [taps[0][0]] * (4 - len(taps))
        self.gather = (
            np.array([*bases, sa, sb, b], np.int64).tobytes(),
            np.array([*weights, *([0] * (4 - len(weights)))], np.float32).tobytes(),
            getattr(nodes.G, name[:2].capitalize() + "_dev"),
        )
        shape = getattr(nodes, name).shape
        self.count = int(np.prod(shape))
        self.previous, self.current = gpu.zeros(self.count), gpu.zeros(self.count)
        self.coarse = None
        if coords is None:
            if shape != (a, b):
                raise ValueError(f"Invalid equal-resolution HSG slice {name}")
            return
        x, z, u, v = coords
        if (a, b) != (len(x), len(z)) or shape != (len(u), len(v)):
            raise ValueError(f"Invalid HSG interpolation dimensions for {name}")
        self.coarse_size, self.mid_size = a * b, len(u) * b
        self.coarse, self.mid = gpu.zeros(self.coarse_size), gpu.zeros(self.mid_size)
        self.rows = _axis(gpu, x, u, nodes.interpolation, b, b, True)
        self.columns = _axis(gpu, z, v, nodes.interpolation, len(v), b, False)

    def sample(self, dispatch):
        self.previous, self.current = self.current, self.previous
        if self.coarse is None:
            dispatch("gather_taps", self.count, *self.gather, self.current)
        else:
            dispatch("gather_taps", self.coarse_size, *self.gather, self.coarse)
            dispatch("resample_axis", self.mid_size, *self.rows, self.coarse, self.mid)
            dispatch("resample_axis", self.count, *self.columns, self.mid, self.current)


def _indices(grid, face, l, m, n):
    """Flatten tangential (l,m) and normal n indices on z, x or y faces."""
    coords = ((l, m, n), (n, l, m), (l, n, m))[face - 1]
    return np.ravel_multi_index(coords, (grid.nx + 1, grid.ny + 1, grid.nz + 1)).ravel()


def _correction(gpu, grid, field, destination, source, sign, column):
    ids = grid.ID[grid.IDlookup[field]].ravel()[destination]
    coefficients = grid.updatecoeffsE if field[0] == "E" else grid.updatecoeffsH
    return (
        len(destination),
        gpu.upload(np.column_stack((destination, source)), np.uint64),
        gpu.upload(sign * coefficients[ids, column]),
        getattr(grid, field + "_dev"),
    )


def _inner_faces(gpu, sg, slices, electric):
    """Correct fine E or H with time-interpolated tangential coarse samples."""
    size = (sg.nwx, sg.nwy, sg.nwz)
    pad = sg.n_boundary_cells
    for field, lo, hi, _, nl, nm, face, sl, su, co in IS_ELECTRIC if electric else IS_MAGNETIC:
        l, m = np.ogrid[: nl(*size), : nm(*size)]
        far = pad + (sg.nwz, sg.nwx, sg.nwy)[face - 1]
        for name, sign, n in ((lo, sl, pad if electric else pad - 1), (hi, su, far)):
            destination = _indices(sg, face, pad + l, pad + m, n)
            samples = slices[name]
            args = _correction(gpu, sg, field, destination, np.arange(samples.count), sign, co)
            yield args, samples


def _outer_faces(gpu, sg, main, electric):
    """Map fine-grid fields to coarse edges with the H half-cell offset."""
    r, s, pad = sg.ratio, sg.is_os_sep, sg.n_boundary_cells
    origin = pad - r * s
    size = dict(x=sg.nwx, y=sg.nwy, z=sg.nwz)
    bounds = {}
    for coord in "ijk":
        lo, hi = getattr(sg, coord + "0") - s, getattr(sg, coord + "1") + s
        bounds.update(
            {coord + "_l": lo, coord + "_u": hi, coord + "_l-1": lo - 1, coord + "_u+1": hi + 1}
        )
    table = OS_ELECTRIC if electric else OS_MAGNETIC
    for face, names, axis, field, incident, co, sl, su, mid in table:
        l0, l1, m0, m1, n0, n1 = (bounds[name] for name in names)
        l, m = np.ogrid[: l1 - l0, : m1 - m0]
        u = origin + l * r + mid * (r // 2)
        v = origin + m * r + (1 - mid) * (r // 2)
        near = origin - r + r // 2 if electric else origin
        far = pad + size[axis] + s * r + (r // 2 if electric else 0)
        for n, fine_n, sign in ((n0, near, sl), (n1, far, su)):
            destination = _indices(main, face, l0 + l, m0 + m, n)
            source = _indices(sg, face, u, v, fine_n)
            args = _correction(gpu, main, field, destination, source, sign, co)
            yield args, getattr(sg, incident + "_dev")


_EXACT = np.array([0, 1], np.float32).tobytes()


class _Interface:
    def __init__(self, gpu, main, sg):
        self.gpu, self.ratio = gpu, sg.ratio
        cls = PrecursorNodesFiltered if sg.filter else PrecursorNodes
        if sg.equal_resolution:
            cls = PrecursorNodesEqualResolution
        nodes = cls(main, sg)
        self.inner, self.outer, self.samples = {}, {}, {}
        # Each correction uses the other field family on the opposite grid.
        for electric, specs in ((True, nodes.electric_slices), (False, nodes.magnetic_slices)):
            slices = {row[0][:-2]: _Slice(gpu, nodes, row, magnetic=not electric) for row in specs}
            self.samples[electric] = tuple(slices.values())
            self.inner[not electric] = tuple(_inner_faces(gpu, sg, slices, not electric))
            self.outer[electric] = tuple(_outer_faces(gpu, sg, main, electric))

    def _sample(self, electric):
        with self.gpu.commands() as dispatch:
            for samples in self.samples[electric]:
                samples.sample(dispatch)

    def update_electric(self):
        self._sample(True)

    def update_magnetic(self):
        self._sample(False)

    def interpolate_electric_in_time(self, m):
        self.blend = np.array(calculate_weighting_coefficients(m, self.ratio), np.float32).tobytes()

    interpolate_magnetic_in_time = interpolate_electric_in_time

    def calc_exact_electric_in_time(self):
        self.blend = _EXACT

    calc_exact_magnetic_in_time = calc_exact_electric_in_time

    def correct_inner(self, electric):
        with self.gpu.commands() as dispatch:
            for args, samples in self.inner[electric]:
                dispatch("correct_face", *args, samples.previous, samples.current, self.blend)

    def correct_outer(self, electric):
        with self.gpu.commands() as dispatch:
            for args, field in self.outer[electric]:
                dispatch("correct_face", *args, field, field, _EXACT)


class MetalSubGridHSG(SubGridHSG, MetalGrid):
    """Fine Yee grid using the parent's Metal device and serial command queue."""

    def update_magnetic_is(self, precursors):
        precursors.correct_inner(False)

    def update_electric_is(self, precursors):
        precursors.correct_inner(True)

    def update_magnetic_os(self, main_grid):
        self.interface.correct_outer(False)

    def update_electric_os(self, main_grid):
        self.interface.correct_outer(True)


class _FineUpdates(HSGPhases, MetalUpdates):
    def __init__(self, sg, parent, kernels):
        super().__init__(sg, shared=parent)
        self.G, self.iteration = parent.grid, 0
        self.precursors = sg.interface = _Interface(kernels, self.G, sg)
        # Seed E(0), which may be nonzero for a hard source.
        self.precursors.update_electric()


class MetalSubgridUpdates(MetalUpdates):
    """Advance and download the main and fine grids, including local port banks."""

    def __init__(self, model):
        if any(not isinstance(sg, MetalSubGridHSG) for sg in model.subgrids):
            raise ValueError("Metal HSG requires a Metal subgrid for each fine region")
        self.updaters = []
        super().__init__(model.G)
        try:
            kernels = _Kernels(self)
            for sg in model.subgrids:
                self.updaters.append(_FineUpdates(sg, self, kernels))
        except BaseException:
            self.cleanup()
            raise

    def hsg_1(self):
        for child in self.updaters:
            child.hsg_1()

    def hsg_2(self):
        for child in self.updaters:
            child.hsg_2()

    def finalise(self):
        super().finalise()
        for child in self.updaters:
            child.finalise()

    def cleanup(self):
        super().cleanup()
        for child in self.updaters:
            child.grid.interface = None
