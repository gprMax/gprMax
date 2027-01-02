"""CUDA reductions of the live Yee grids at FDTD convergence checkpoints."""

import logging
from functools import partial
from string import Template

import numpy as np

from . import config

logger = logging.getLogger(__name__)


# One row per strided Yee region, sparse boundary correction, split field,
# incident line or wall history. Pointers refer to the current solve's context.
_REGION = np.dtype([
    ("field", "u8"), ("ids", "u8"), ("weights", "u8"), ("offsets", "u8"),
    ("scale", "f8"), ("threshold", "f8"), ("size", "u8"), ("strides", "u8", 3),
    ("ny", "u4"), ("nz", "u4"), ("first", "u4"), ("blocks", "u4"),
], align=True)
_THREADS = 256

_KERNEL = Template(
    r"""
typedef $REAL real;
struct Region {
    const real *field;
    const unsigned *ids;
    const double *weights;
    const size_t *offsets;
    double scale, threshold;
    size_t size, strides[3];
    unsigned ny, nz, first, blocks;
};
static_assert(sizeof(Region) == $BYTES, "Unexpected CUDA convergence region layout");

__device__ __forceinline__ double block_sum(double value) {
    __shared__ double warps[32];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = 16; i; i >>= 1) value += __shfl_down_sync(0xffffffff, value, i);
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < blockDim.x / 32 ? warps[lane] : 0;
        for (int i = 16; i; i >>= 1) value += __shfl_down_sync(0xffffffff, value, i);
    }
    __syncthreads();
    return value;
}

__global__ void integrate(const Region *regions, const unsigned *schedule, double *partials) {
    const Region &r = regions[schedule[blockIdx.x]];
    const size_t begin = (size_t)(blockIdx.x - r.first) * blockDim.x + threadIdx.x;
    double sum = 0;
    for (size_t i = begin; i < r.size; i += (size_t)r.blocks * blockDim.x) {
        size_t j = i;
        if (r.nz) {
            // Strided regions select only the supported component extent,
            // including the separated outer half cells and the live 2-D plane.
            const $INDEX index = i, row = index / r.nz;
            j = (row / r.ny) * r.strides[0] + (row % r.ny) * r.strides[1]
                + (index % r.nz) * r.strides[2];
        } else if (r.offsets) {
            j = r.offsets[i];
        }
        const double value = r.field[j];
        if (r.threshold >= 0) {
            // A sum of indicators implements the incident-line peak test.
            // Propagate nonfinite samples instead of masking them in a max.
            sum += isfinite(value) ? (r.scale * fabs(value) > r.threshold) : value;
        } else {
            const double w = r.weights ? r.weights[r.ids ? r.ids[j] : i] : 1.0;
            sum += w * (value * value);
        }
    }
    sum = block_sum(sum);
    if (!threadIdx.x) partials[blockIdx.x] = r.threshold >= 0 ? sum : sum * r.scale;
}

__global__ void finish(const double *partials, const unsigned *starts,
                       double tolerance, double *peaks, double *result) {
    // Group 0 is energy on all grids, 1 is incident-line activity. The
    // remaining groups track individual wall histories with different units.
    const unsigned group = blockIdx.x;
    double sum = 0;
    for (unsigned i = starts[group] + threadIdx.x; i < starts[group + 1]; i += blockDim.x)
        sum += partials[i];
    sum = block_sum(sum);
    if (!threadIdx.x) {
        if (group >= 2 && isfinite(sum)) {
            peaks[group] = fmax(peaks[group], sum);
            sum = sum > tolerance * peaks[group];
        }
        result[group] = sum;
    }
}
"""
)


_SURFACE_KERNEL = r"""
struct Trace {
    const real *ir, *ii, *orr, *oi, *weights;
    real *previous;
    size_t count;
};
static_assert(sizeof(Trace) == 7 * sizeof(size_t), "Unexpected CUDA surface trace layout");

__global__ void surface_norms(size_t base, int components, int sign,
                              const Trace *traces, double *partials) {
    // One vector per (monitor, E or H, field or derivative, frequency).
    // For an incident reference only the inside DFT exists (sign == 0).
    double current = 0, old = 0, delta = 0;
    for (int c = 0; c < components; ++c) {
        const Trace &r = traces[c];
        for (size_t p = blockIdx.y * blockDim.x + threadIdx.x;
             p < r.count; p += gridDim.y * blockDim.x) {
            const size_t i = blockIdx.x * r.count + p;
            real x = r.ir[i], y = r.ii[i];
            if (sign) {
                x = (r.orr[i] + sign * x) * r.weights[p];
                y = (r.oi[i] + sign * y) * r.weights[p];
            }
            const double a = r.previous[2*i], b = r.previous[2*i+1];
            const double dx = x - a, dy = y - b;
            current += (double)x*x + (double)y*y;
            old += a*a + b*b;
            delta += dx*dx + dy*dy;
            r.previous[2*i] = x;
            r.previous[2*i+1] = y;
        }
    }
    current = block_sum(current);
    old = block_sum(old);
    delta = block_sum(delta);
    if (!threadIdx.x) {
        double *out = partials + 3 * ((base + blockIdx.x) * gridDim.y + blockIdx.y);
        out[0] = current;
        out[1] = old;
        out[2] = delta;
    }
}

__global__ void finish_norms(unsigned blocks, const double *partials, double *result) {
    const size_t i = blockIdx.x;
    double sum = 0;
    for (unsigned j = threadIdx.x; j < blocks; j += blockDim.x)
        sum += partials[3 * (i / 3 * blocks + j) + i % 3];
    sum = block_sum(sum);
    if (!threadIdx.x) result[i] = sqrt(sum);
}
"""


class _SurfaceNorms:
    """Keep one previous weighted complex snapshot for each NTFF channel."""

    def __init__(self, updates, module):
        gpu = updates.grid.gpuarray
        collector = updates.ntff_collector.frequency
        surface = updates.grid.convergence.ports
        records = {r.monitor._accumulators[r.component]: r for r in collector.records}
        incident = dict(collector.incident_records)
        groups = []
        for monitor in surface.monitors:
            if monitor in incident:
                groups.append((0, [(r, None) for r in incident[monitor]]))
            for name, _, parts, weights in surface.groups(monitor):
                sign = 1 if name == "field" else -1
                groups.append((sign, [(records[a], weights[a]) for a in parts]))

        integrate = module.get_function("surface_norms")
        integrate.prepare("QiiPP")
        finish = module.get_function("finish_norms")
        finish.prepare("IPP")
        self._buffers = []
        self._calls = []
        self._slices = []
        count = sum(parts[0][0].nfrequencies for _, parts in groups)
        largest = max(r.npatches for r in collector.records)
        # Cap scratch space at about 12 MiB or one triplet per frequency.
        blocks = max(1, min(128, (largest + _THREADS - 1) // _THREADS, (1 << 19) // count))
        self.partials = gpu.empty((count, blocks, 3), np.float64)
        self.result = gpu.empty((count, 3), np.float64)
        start = 0
        for sign, parts in groups:
            rows = []
            for record, weights in parts:
                raw = [
                    int(record.device[k].gpudata)
                    for k in ("inside_real", "inside_imag", "outside_real", "outside_imag")
                ]
                weight = 0
                if weights is not None:
                    device = gpu.to_gpu(np.ascontiguousarray(weights, dtype=collector.real_dtype))
                    self._buffers.append(device)
                    weight = int(device.gpudata)
                previous = gpu.zeros(2 * record.total, collector.real_dtype)
                self._buffers.append(previous)
                rows.append((*raw, weight, int(previous.gpudata), record.npatches))
            descriptors = gpu.to_gpu(np.asarray(rows, np.uint64))
            self._buffers.append(descriptors)
            frequencies = parts[0][0].nfrequencies
            self._calls.append(partial(
                integrate.prepared_call, (frequencies, blocks), (_THREADS, 1, 1),
                start, len(parts), sign, descriptors.gpudata, self.partials.gpudata,
            ))
            self._slices.append(slice(start, start + frequencies))
            start += frequencies
        self._finish = partial(
            finish.prepared_call, (3 * count, 1), (128, 1, 1),
            blocks, self.partials.gpudata, self.result.gpudata,
        )
        self._first = True

    def __call__(self):
        for call in self._calls:
            call()
        self._finish()
        norms = self.result.get()
        if not np.isfinite(norms).all():
            raise FloatingPointError("Nonfinite surface spectrum during convergence check")
        first, self._first = self._first, False
        return tuple((*norms[s].T[:, :, None], first) for s in self._slices)


class CUDAConvergence:
    """Bind a compact two-stage reduction once, then read only scalar results."""

    def __init__(self, updates):
        grid = updates.grid
        monitor = grid.convergence
        gpu = grid.gpuarray
        # Keep the descriptor targets alive for the duration of this solve.
        self._buffers = []

        def upload(values, dtype):
            device = gpu.to_gpu(np.ascontiguousarray(values, dtype=dtype))
            self._buffers.append(device)
            return int(device.gpudata)

        regions = []
        schedule = []

        def add(
            device, scale=1.0, *, ids=0, weights=0, offsets=0, threshold=-1.0,
            host=None, view=None, size=None,
        ):
            address = int(device.gpudata)
            strides, ny, nz = (0, 0, 0), 0, 0
            if view is not None:
                size = view.size
                start = (view.ctypes.data - host.ctypes.data) // host.itemsize
                address += start * host.itemsize
                if ids:
                    ids += start * np.dtype(np.uint32).itemsize
                strides = tuple(s // host.itemsize for s in view.strides)
                ny, nz = view.shape[1:]
            if size is None:
                size = device.size
            if not size:
                return
            blocks = min(1024, (size + _THREADS - 1) // _THREADS)
            regions.append((
                address, ids, weights, offsets, scale, threshold, size, strides,
                ny, nz, len(schedule), blocks,
            ))
            schedule.extend([len(regions) - 1] * blocks)

        histories = []
        owners = [updates, *(guide.aux_updates for guide in grid.virtual_waveguides)]
        for integral, owner in zip(monitor.integrals, owners, strict=True):
            mesh = integral.grid
            volume = 0.5 * integral.volume
            tables = {}
            for name, region, scale, coefficient in integral.terms:
                host = getattr(mesh, name)
                device = getattr(mesh, name + "_dev")
                ids = weights = 0
                if np.isscalar(coefficient):
                    scale *= coefficient
                else:
                    # Share material tables between all faces and components.
                    if id(coefficient) not in tables:
                        tables[id(coefficient)] = upload(coefficient, np.float64)
                    weights = tables[id(coefficient)]
                    ids = int(mesh.ID_dev.gpudata) + mesh.IDlookup[name] * mesh.ID.strides[0]
                add(device, volume * scale, ids=ids, weights=weights, host=host, view=host[region])
            for name, coords, weights in integral.boundary_terms:
                if weights.size:
                    device = getattr(mesh, name + "_dev")
                    indices = np.ravel_multi_index(coords, device.shape)
                    add(
                        device, volume, size=weights.size, offsets=upload(indices, np.uint64),
                        weights=upload(weights, np.float64),
                    )
            if owner.impedance is not None:
                for values, weights in integral.split_terms:
                    device = owner.impedance.convergence_state(values)
                    if device is not None:
                        add(device, volume, weights=upload(weights, np.float64))
                for values, _ in integral.wall_states:
                    device = owner.impedance.convergence_state(values)
                    if device is not None:
                        histories.append(device)

        starts = [0, len(schedule)]
        for wave, first, stop, threshold in monitor.lines:
            lines = [("E_fields", stop, 1.0), ("H_fields", stop, wave.materialZ)]
            if wave.axial:
                end = wave.origin_axial + 1
                lines.extend((("E_fields_s", end, 1.0), ("H_fields_s", end, wave.materialZ)))
            for name, end, scale in lines:
                host = getattr(wave, name)
                add(
                    getattr(wave, name + "_dev"), scale, threshold=threshold,
                    host=host, view=host[None, :, first:end],
                )
        starts.append(len(schedule))
        for device in histories:
            add(device)
            starts.append(len(schedule))

        regions = np.asarray(regions, dtype=_REGION)
        source = _KERNEL.substitute(
            REAL="float" if grid.Ex.dtype == np.float32 else "double",
            INDEX="size_t" if regions["size"].max() > np.iinfo(np.uint32).max else "unsigned",
            BYTES=_REGION.itemsize,
        )
        check_surfaces = grid.ntff_monitors and monitor.spec.dft_tolerance is not None
        if check_surfaces:
            source += _SURFACE_KERNEL
        module = updates.source_module(source, options=config.sim_config.devices["nvcc_opts"])
        integrate, finish = (module.get_function(name) for name in ("integrate", "finish"))
        integrate.prepare("PPP")
        finish.prepare("PPdPP")
        groups = len(starts) - 1
        self.partials = gpu.empty(len(schedule), np.float64)
        self.peaks = gpu.zeros(groups, np.float64)
        self.result = gpu.empty(groups, np.float64)
        self._integrate = partial(
            integrate.prepared_call, (len(schedule), 1), (_THREADS, 1, 1),
            upload(regions, _REGION), upload(schedule, np.uint32), self.partials.gpudata,
        )
        self._finish = partial(
            finish.prepared_call, (groups, 1), (_THREADS, 1, 1), self.partials.gpudata,
            upload(starts, np.uint32), monitor.spec.energy_tolerance,
            self.peaks.gpudata, self.result.gpudata,
        )
        self.surfaces = None
        if check_surfaces:
            # Select the path before the first snapshot and keep it for the
            # entire solve. The CPU fallback needs every previous spectrum.
            try:
                self.surfaces = _SurfaceNorms(updates, module)
            except updates.drv.MemoryError:
                logger.warning(
                    "Insufficient CUDA memory for NTFF convergence history. "
                    "Using host surface comparisons for this run."
                )

    def __call__(self):
        self._integrate()
        self._finish()
        result = self.result.get()
        if not np.isfinite(result[1]):
            raise FloatingPointError("Nonfinite FDTD plane-wave field during convergence check")
        if not np.isfinite(result[2:]).all():
            raise FloatingPointError("Nonfinite FDTD surface-impedance state during convergence check")
        return float(result[0]), bool(result[1:].any())
