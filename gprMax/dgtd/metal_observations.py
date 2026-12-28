"""Metal bindings for DGTD field diagnostics and radiation integrals."""

import numpy as np


def snapshot(fields, cells, weights, components, stride):
    """Interpolate all requested components with a single readback."""
    backend = fields.backend
    values = backend.zeros(len(cells) * len(components))
    backend.kernel(
        "snapshot",
        values.size,
        fields,
        backend.buffer(cells),
        backend.buffer(weights),
        backend.buffer(np.asarray(components)),
        values,
        len(cells),
        stride,
    )()
    return values.get().reshape(len(components), -1).copy()


def pilot_indicator(backend, pilot, impedance):
    """Bind the P1 geometry once. Read scores only after the last pilot sample."""
    rows = np.full(len(pilot.ids), -1, np.int32)
    if pilot.curved is not None and len(pilot.mapped):
        rows[pilot.mapped] = np.arange(len(pilot.mapped))
        gradient = backend.buffer(pilot.gradient)
        mass = backend.buffer(pilot.weights)
    else:
        gradient = mass = backend.zeros(4)
    sums = backend.zeros(len(rows))
    sample = backend.kernel(
        "pilot_indicator",
        len(rows),
        backend.buffer(np.column_stack((pilot.ids, rows))),
        backend.buffer(pilot.inverse),
        gradient,
        mass,
        sums,
        impedance,
        int(pilot.method == "divergence"),
    )
    return sums, sample


def planar_pilot_indicator(state, pilot):
    """Bind P1 triangles once and accumulate a peak per triangle on the device."""
    backend, op = state.backend, pilot.op
    if op.n != 3 or state.size < op.size:
        raise ValueError("A planar refinement pilot requires three field nodes per triangle")
    # Absorb the characteristic length into the inverse Jacobian before
    # rounding to float32, so the transform is dimensionless at every scale.
    transform = pilot.length[:, None, None] * pilot.transform
    scores = backend.zeros(op.k)
    sample = backend.kernel(
        "planar_pilot_indicator",
        op.k,
        state,
        backend.buffer(transform),
        backend.buffer(1 / np.sqrt(op.inverse_mass)),
        scores,
        op.vector[0] if pilot.method == "divergence" else -1,
    )
    return scores, sample


def field_energy(backend, lookup, mass, weights):
    """Compute physical field energy with the affine or mapped mass of each cell."""
    # Scale the SI weights before upload to retain weak fields late in a run.
    scale = np.max(weights)
    width = backend.pipeline("field_energy").threadExecutionWidth()
    partial = backend.zeros((weights.size + width - 1) // width)
    evaluate = backend.kernel(
        "field_energy",
        weights.size,
        backend.buffer(lookup),
        backend.buffer(mass),
        backend.buffer(weights / scale),
        partial,
        weights.shape[1],
    )

    def energy(fields):
        evaluate(fields)
        return float(scale * np.sum(partial.get(), dtype=np.float64))

    return energy


def trace_dft(history, channels, frequencies, dt, start, stop):
    """Transform resident port or probe histories with bounded phase storage.

    Factor each phasor into a time-tile origin and a local sample offset.
    Evaluate both arguments in double precision so long runs retain phase at
    spectral nulls. Only partial spectra are read back for the final sum.
    """
    backend = history.backend
    n = stop - start
    result = np.zeros((len(frequencies), channels), dtype=complex)
    if not n:
        return result
    size = min(n, 512)
    tiles = (n + size - 1) // size
    offsets = dt * np.arange(size)
    origins = dt * (start + size * np.arange(tiles))
    width = backend.pipeline("trace_dft").threadExecutionWidth()
    # Limit the frequency batch to about 32 MiB of local phases and tile sums.
    batch = min(len(result), max(1, (32 << 20) // (8 * (size + tiles * channels))))
    partial = backend.zeros(2 * batch * tiles * channels)
    for first in range(0, len(result), batch):
        omega = -2j * np.pi * np.asarray(frequencies[first : first + batch], float)[:, None]
        phases = np.exp(omega * offsets).astype(np.complex64)
        count = len(omega) * tiles * channels
        backend.kernel(
            "trace_dft",
            count * width,
            history,
            backend.buffer(phases.view(np.float32)),
            partial,
            channels,
            start,
            n,
            size,
            tiles,
        )()
        block = partial.get()[: 2 * count].view(np.complex64).reshape(len(omega), tiles, channels)
        result[first : first + len(omega)] = dt * np.einsum("ft,ftc->fc", np.exp(omega * origins), block)
    return result


class SurfaceSpectrum:
    """Compensated DFT and collocated Love-current radiation on the Metal queue."""

    def __init__(self, backend, indices, frequencies):
        self.backend = backend
        self.width = indices.size
        self.sums = backend.zeros(2 * self.width * frequencies)
        self.accumulate = backend.kernel(
            "surface_dft",
            self.width,
            backend.buffer(indices),
            self.sums,
            backend.zeros(self.sums.size),
            self.width,
        )
        self.project = None
        self.dirty = True

    def record(self, fields, coeff):
        # A small tile of weights fits in Metal's inline argument storage.
        for first in range(0, len(coeff), 64):
            weights = coeff[first : first + 64].astype(np.complex64)
            self.accumulate(fields, first, len(weights), weights.tobytes())
        self.dirty = True

    def _project(self, surface):
        if self.project is None:
            backend = self.backend
            n = len(surface.xyz) * len(surface.frequencies)
            self.traces = backend.zeros(12 * n)
            self.project = backend.kernel(
                "love_currents",
                n,
                self.sums,
                backend.buffer(surface.rows),
                backend.buffer(surface.basis),
                backend.buffer(surface.normals),
                self.traces,
                len(surface.xyz),
                self.width,
            )
        if self.dirty:
            self.project()
            self.dirty = False

    def currents(self, surface):
        """Materialise the spectra for HDF5 or a convergence checkpoint."""
        from gprMax.ntff.equivalent_currents import EquivalentCurrentPhasors

        self._project(surface)
        data = self.traces.get().reshape(len(surface.frequencies), -1, 4, 3)
        if not np.isfinite(data).all():
            raise FloatingPointError("Nonfinite DGTD field spectrum")
        return EquivalentCurrentPhasors(
            surface.xyz,
            surface.normals,
            surface.area,
            data[:, :, 0] + 1j * data[:, :, 1],
            data[:, :, 2] + 1j * data[:, :, 3],
        )

    def evaluate(self, surface, directions):
        """Integrate rays in bounded batches and combine tile sums in double precision."""
        self._project(surface)
        backend = self.backend
        points, rays = len(surface.xyz), len(directions)
        k = 2 * np.pi * surface.frequencies / surface.speed
        output = np.empty((len(k) * rays, 3), dtype=complex)
        if not output.size:
            return output.reshape(len(k), rays, 3)
        size = 1024
        tiles = (points + size - 1) // size
        width = backend.pipeline("radiation_integral").threadExecutionWidth()
        # Retain at most 32 MiB of partial sums, independently of angular resolution.
        batch = min(len(output), max(1, (32 << 20) // (24 * tiles)))
        partial = backend.zeros(6 * batch * tiles)
        fixed = (
            self.traces,
            backend.buffer(np.column_stack((surface.xyz - surface.origin, surface.area))),
            backend.buffer(k),
            backend.buffer(directions),
            partial,
            surface.impedance,
            points,
            rays,
            tiles,
            size,
        )
        for first in range(0, len(output), batch):
            count = min(batch, len(output) - first)
            backend.kernel("radiation_integral", count * tiles * width, *fixed, first)()
            values = partial.get()[: 6 * count * tiles].reshape(count, tiles, 2, 3)
            sums = values.sum(axis=1, dtype=np.float64)
            output[first : first + count] = sums[:, 0] + 1j * sums[:, 1]
        return output.reshape(len(k), rays, 3)
