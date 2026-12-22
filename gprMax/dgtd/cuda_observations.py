"""Solver-local FP64 observations. No PyCUDA import on other platforms."""

import numpy as np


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


def terminal_spectrum(port, frequencies, dt, start, stop):
    result = np.zeros((len(frequencies), 2), complex)
    result[:, 0] = port.projection.spectrum(frequencies, dt, start, stop)[:, 0]
    for first in range(start, stop, 16384):
        end = min(first + 16384, stop)
        if port.R:
            history, divisor = port.projection, port.R
            drive = np.array([port.voltage(t) for t in np.arange(first, end) * dt])
            if port.tl:
                drive *= 2
            if not np.isfinite(drive).all():
                raise FloatingPointError("Nonfinite DGTD terminal drive")
        else:
            history, divisor = port.free, port.beta
            drive = port.drive_derivatives[first:end]
        result[:, 1] += trace_dft(
            history.backend, history.history, 1, frequencies, dt, first, end, drive, divisor
        )[:, 0]
    return result


class SurfaceSpectrum:
    """Resident nodal DFT with a bounded cache of projected Love currents."""

    # Two simultaneous FP64 complex six-vectors need at most 48 MiB.
    capacity = 1 << 18

    def __init__(self, indices, frequencies):
        from pycuda import gpuarray

        from .backends import CUDAKernels
        from .native_ntff import _cuda_surface_dft

        self.backend = CUDAKernels(gpuarray)
        self.sums, self.accumulate = _cuda_surface_dft(indices, frequencies)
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
            surface.xyz, surface.normals, surface.area, data[:, :, :3], data[:, :, 3:]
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
