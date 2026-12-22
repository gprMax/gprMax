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
    bad = backend.gpuarray.zeros(1, np.int32)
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
