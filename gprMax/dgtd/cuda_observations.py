"""Solver-local FP64 observations. No PyCUDA import on other platforms."""

import numpy as np

from .convergence import terminal_spectrum

# Keep the original CUDA entry point for the shared terminal calculation.
__all__ = ["snapshot", "bind_pilot", "finite", "trace_dft", "terminal_spectrum", "SurfaceSpectrum"]


def snapshot(backend, fields, cells, weights, components):
    output = np.empty((len(components), len(cells)), dtype=np.float64)
    ids = backend.buffer(np.asarray(components, np.int32))
    for start in range(0, len(cells), 65536):
        tile = slice(start, start + 65536)
        size = len(cells[tile])
        out = backend.zeros(size * len(components))
        launch = backend.ab_kernel(
            "observe_snapshot",
            out.size,
            "PPPPPii",
            fields,
            backend.buffer(np.asarray(cells[tile], np.int32)),
            backend.buffer(np.asarray(weights[tile], np.float64)),
            ids,
            out,
            size,
            weights.shape[1],
        )
        launch()
        output[:, tile] = out.get().reshape(len(components), size)
    return output


def bind_pilot(backend, pilot, impedance):
    if not len(pilot.ids):
        return lambda fields: None
    rows = np.full(len(pilot.ids), -1, np.int32)
    grad = mass = 0
    if pilot.curved is not None and len(pilot.mapped):
        rows[pilot.mapped] = np.arange(len(pilot.mapped))
        grad, mass = backend.buffer(pilot.gradient), backend.buffer(pilot.weights)
    sums = backend.zeros(len(rows))
    launch = backend.ab_kernel(
        "observe_pilot",
        len(rows),
        "PPPPPdiP",
        backend.buffer(np.column_stack((pilot.ids, rows)).astype(np.int32)),
        backend.buffer(pilot.inverse),
        grad,
        mass,
        sums,
        impedance,
        int(pilot.method == "divergence"),
    )

    def sample(fields):
        launch(fields.gpudata)
        if pilot.count + 1 == len(pilot.indices):
            sums.get(ary=pilot.accumulated)

    return sample


def finite(backend, arrays):
    bad = backend.buffer(np.zeros(1, np.int32))
    for field in arrays:
        if field is not None and field.size:
            count = min(65536, ((field.size + 127) // 128) * 128)
            backend.ab_kernel("observe_finite", count, "PPQ", field, bad, int(field.size))()
    return not bad.get()[0]


def trace_dft(backend, history, width, frequencies, dt, start, stop, drive=None, divisor=1.0):
    """No frequency-by-time matrix. A NaN derivative marks an inactive constraint."""
    start, stop = int(start), int(stop)
    if not 0 <= start <= stop <= history.size // width:
        raise ValueError("Invalid DG trace interval")
    result = np.zeros((len(frequencies), width), complex)
    if start == stop or not result.size:
        return result
    signals = 0 if drive is None else backend.buffer(np.asarray(drive, np.float64))
    batch = max(1, (1 << 20) // width)
    for first in range(0, len(result), batch):
        block = result[first : first + batch]
        if block.size > (2**31 - 1) // 32:
            raise ValueError("DG spectrum exceeds CUDA launch range")
        out = backend.gpuarray.empty(block.shape, np.complex128)
        freq = backend.buffer(np.asarray(frequencies[first : first + len(block)], np.float64))
        backend.ab_kernel(
            "observe_trace",
            block.size * 32,
            "PPPiQQdPd",
            history,
            freq,
            out,
            int(width),
            start,
            stop,
            dt,
            signals,
            divisor,
        )()
        out.get(ary=block)
    return result


def flux_dft(flux, frequencies, field_dtype):
    """Accumulate tangential currents or 2D contour fields from resident trace pairs."""
    from pycuda import gpuarray as ga
    from pycuda.compiler import SourceModule

    width = len(flux.codes)
    if max(width, frequencies, flux.penalty.size) > np.iinfo(np.int32).max:
        raise ValueError("DGTD upwind DFT exceeds the CUDA index range")
    indices = ga.to_gpu(flux.indices)
    codes = ga.to_gpu(flux.codes)
    penalty = ga.to_gpu(np.ascontiguousarray(flux.penalty, np.complex128))
    total = ga.zeros((frequencies, width), np.complex128)
    stride = 0 if len(flux.penalty) == 1 else flux.penalty.shape[1]
    batch = 64
    module = SourceModule(
        """
        struct Weights { double values[2 * BINS]; };
        __global__ void upwind_dft(const int4 *ids, const int *codes, const double2 *penalty,
                                   const DG_FIELD *field, double2 *total, int width, int stride,
                                   int first, int count, const Weights weights) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= width) return;
            int4 q = ids[i];
            int code = codes[i];
            double mean = (code > 0 ? 0.5 : -0.5) * ((double)field[q.x] + field[q.y]);
            double jump = (double)field[q.z] - field[q.w];
            for (int bin = 0; bin < count; ++bin) {
                double2 z = penalty[(first + bin) * stride + abs(code) - 1];
                double2 c = make_double2(weights.values[2 * bin], weights.values[2 * bin + 1]);
                size_t j = (size_t)(first + bin) * width + i;
                double re = mean + z.x * jump, im = z.y * jump;
                double2 v = total[j];
                v.x += c.x * re - c.y * im;
                v.y += c.y * re + c.x * im;
                total[j] = v;
            }
        }
        """,
        options=[f"-DBINS={batch}", "-DDG_FIELD=" + ("float" if field_dtype == np.float32 else "double")],
    )
    kernel = module.get_function("upwind_dft")
    kernel.prepare(f"PPPPPiiii{batch * np.dtype(np.complex128).itemsize}s")

    def record(fields, coeff):
        for first in range(0, frequencies, batch):
            weights = coeff[first : first + batch]
            kernel.prepared_call(
                ((width + 255) // 256, 1), (256, 1, 1),
                indices.gpudata, codes.gpudata, penalty.gpudata, fields.gpudata, total.gpudata,
                width, stride, first, len(weights), weights.tobytes(),
            )

    return total, record


class SurfaceSpectrum:
    """Resident nodal DFT with a bounded cache of projected Love currents."""

    # Two simultaneous FP64 complex six-vectors need at most 48 MiB.
    capacity = 1 << 18

    def __init__(self, indices, frequencies, *, flux=None, field_dtype=np.float64):
        from pycuda import gpuarray

        from .backends import CUDAKernels
        from .native_ntff import _cuda_surface_dft

        self.backend = CUDAKernels(gpuarray)
        self.sums, self.accumulate = (
            _cuda_surface_dft(indices, frequencies, field_dtype=field_dtype)
            if flux is None else flux_dft(flux, frequencies, field_dtype)
        )
        self.previous = self.geometry = self.cached = None
        self.checked = False

    def record(self, fields, coeff):
        self.accumulate(fields, coeff)
        self.checked = False
        self.cached = None

    def validate(self):
        if not self.checked:
            if not finite(self.backend, [self.sums.view(np.float64)]):
                raise FloatingPointError("Nonfinite DGTD NTFF field spectrum")
            self.checked = True

    def tiles(self, surface):
        self.validate()
        b = self.backend
        if self.geometry is None:
            self.geometry = (
                b.buffer(np.asarray(surface.rows, np.int32)),
                b.buffer(np.asarray(surface.basis, float)),
                b.buffer(np.asarray(surface.normals, float)),
                b.buffer(np.column_stack((surface.xyz - surface.origin, surface.area))),
            )
        points = len(surface.xyz)
        for p in range(0, points, self.capacity):
            n = min(self.capacity, points - p)
            batch = self.capacity // n
            for f in range(0, len(surface.frequencies), batch):
                nf = min(batch, len(surface.frequencies) - f)
                yield f, nf, p, n

    def project(self, surface, tile, previous=False):
        f, nf, p, n = tile
        if not previous and self.cached is not None and tile == self.cached[0]:
            return self.cached[1]
        src = self.previous if previous else self.sums
        result = self.backend.gpuarray.empty((nf, n, 6), np.complex128)
        self.backend.ab_kernel(
            "observe_love",
            n * nf,
            "PPPPPiiii",
            src[f:],
            *self.geometry[:3],
            result,
            int(surface.n),
            int(src.shape[1]),
            n,
            p,
        )()
        if not previous:
            self.cached = tile, result
        return result

    def currents(self, surface):
        from gprMax.ntff.equivalent_currents import EquivalentCurrentPhasors

        data = np.empty((len(surface.frequencies), len(surface.xyz), 6), complex)
        for tile in self.tiles(surface):
            f, nf, p, n = tile
            data[f : f + nf, p : p + n] = self.project(surface, tile).get()
        if not np.isfinite(data).all():
            raise FloatingPointError("Nonfinite DGTD surface currents")
        return EquivalentCurrentPhasors(
            surface.xyz, surface.normals, surface.area,
            np.ascontiguousarray(data[:, :, :3]), np.ascontiguousarray(data[:, :, 3:])
        )

    def evaluate(self, surface, directions):
        b = self.backend
        k = 2 * np.pi * surface.frequencies / surface.speed
        output = np.zeros((len(k), len(directions), 3), complex)
        for tile in self.tiles(surface):
            f, nf, p, n = tile
            values = self.project(surface, tile)
            wave = b.buffer(k[f : f + nf])
            batch = max(1, (1 << 18) // nf)
            for start in range(0, len(directions), batch):
                rays = directions[start : start + batch]
                part = b.gpuarray.empty((nf, len(rays), 3), np.complex128)
                b.ab_kernel(
                    "observe_radiation",
                    nf * len(rays) * 128,
                    "PPPPPdii",
                    values,
                    self.geometry[3][4 * p :],
                    wave,
                    b.buffer(np.asarray(rays, float)),
                    part,
                    float(surface.impedance),
                    n,
                    len(rays),
                )()
                output[f : f + nf, start : start + len(rays)] += part.get()
        return output

    def norms(self, surface):
        """Return per-frequency J and M norms and direct complex difference norms."""
        first = self.previous is None
        stats = np.zeros((len(surface.frequencies), 2, 3))
        for tile in self.tiles(surface):
            f, nf, p, n = tile
            current = self.project(surface, tile)
            old = current if first else self.project(surface, tile, True)
            part = self.backend.gpuarray.empty((nf, 2, 3), np.float64)
            self.backend.ab_kernel(
                "observe_norms", nf * 128, "PPPPi", current, old, self.geometry[3][4 * p :], part, n
            )()
            stats[f : f + nf] += part.get()
        if not np.isfinite(stats).all():
            raise FloatingPointError("Nonfinite DGTD surface spectrum during convergence check")
        if first:
            self.previous = self.sums.copy()
        else:
            from pycuda.driver import memcpy_dtod

            memcpy_dtod(self.previous.gpudata, self.sums.gpudata, self.sums.nbytes)
        return np.sqrt(stats), first
