"""Metal bindings for DGTD field diagnostics and radiation integrals."""

import numpy as np


def snapshot(fields, cells, weights, components, stride):
    """Interpolate in bounded batches, including excluded and inactive samples."""
    backend = fields.backend
    output = np.empty((len(components), len(cells)), np.float32)
    ids = backend.buffer(np.asarray(components))
    for first in range(0, len(cells), 65536):
        tile = slice(first, first + 65536)
        count = len(cells[tile])
        values = backend.zeros(count * len(components))
        backend.kernel(
            "snapshot", values.size, fields, backend.buffer(cells[tile]),
            backend.buffer(weights[tile]), ids, values, count, stride,
        )()
        output[:, tile] = values.get().reshape(len(components), count)
    return output


def finite(backend, fields):
    """Return a single flag, even when checking many history arrays."""
    invalid = backend.buffer(np.zeros(1, np.int32))
    for field in fields:
        if field is not None and field.size:
            backend.kernel("check_finite", field.size, field, invalid)()
    return not invalid.get()[0]


def _reduction(backend, partial, rows, tiles, channels):
    width = backend.pipeline("finish_tiles").threadExecutionWidth()
    result = backend.zeros(rows * channels)
    finish = backend.kernel(
        "finish_tiles", result.size * width, partial, result, tiles, channels
    )

    def reduce():
        finish()
        return result.get().copy()

    return reduce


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

    reduce = _reduction(backend, partial, 1, partial.size, 1)

    def energy(fields):
        evaluate(fields)
        return float(scale * reduce()[0])

    return energy


def trace_dft(history, channels, frequencies, dt, start, stop, drive=None, divisor=0.0):
    """Transform resident port or probe histories with bounded phase storage.

    Factor each phasor into a time-tile origin and a local sample offset.
    Evaluate both arguments in double precision so long runs retain phase at
    spectral nulls. Only the final spectra cross the queue boundary.
    """
    backend = history.backend
    n = stop - start
    result = np.zeros((len(frequencies), channels), dtype=complex)
    if not n or not result.size:
        return result
    size = min(n, 512)
    tiles = (n + size - 1) // size
    offsets = dt * np.arange(size)
    origins = dt * (start + size * np.arange(tiles))
    width = backend.pipeline("trace_dft").threadExecutionWidth()
    # Limit the frequency batch to about 32 MiB of local phases and tile sums.
    batch = min(len(result), max(1, (32 << 20) // (8 * (size + tiles * channels))))
    partial = backend.zeros(2 * batch * tiles * channels)
    sums = backend.zeros(2 * batch * channels)
    values = history if drive is None else backend.buffer(drive)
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
            values,
            float(divisor),
        )()
        absolute = np.exp(omega * origins).astype(np.complex64)
        backend.kernel(
            "finish_trace", len(omega) * channels * width, partial,
            backend.buffer(absolute.view(np.float32)), sums, channels, tiles,
        )()
        result[first : first + len(omega)] = sums.get().view(np.complex64).reshape(batch, channels)[:len(omega)]
    return dt * result


class SurfaceSpectrum:
    """Compensated DFT and collocated Love-current radiation on the Metal queue."""

    capacity = 1 << 18

    def __init__(self, backend, indices, frequencies, *, flux=None):
        self.backend = backend
        self.width = indices.size if flux is None else len(flux.codes)
        self.sums = backend.zeros(2 * self.width * frequencies)
        if flux is None:
            name = "surface_dft"
            tables = (backend.buffer(indices),)
        else:
            name = "upwind_dft"
            penalty = np.ascontiguousarray(flux.penalty, dtype=np.complex64)
            tables = (
                backend.buffer(flux.indices),
                backend.buffer(flux.codes),
                backend.buffer(penalty.view(np.float32)),
                0 if len(penalty) == 1 else penalty.shape[1],
            )
        self.accumulate = backend.kernel(
            name, self.width, *tables, self.sums, backend.zeros(self.sums.size), self.width
        )
        self.previous = self.cached = self.geometry = None
        self.checked = False

    def record(self, fields, coeff):
        # A small tile of weights fits in Metal's inline argument storage.
        for first in range(0, len(coeff), 64):
            weights = coeff[first : first + 64].astype(np.complex64)
            self.accumulate(fields, first, len(weights), weights.tobytes())
        self.checked = False
        self.cached = None

    def validate(self):
        """Validate the accumulated nodal DFT before any consumer reads it."""
        if not self.checked:
            if not finite(self.backend, [self.sums]):
                raise FloatingPointError("Nonfinite DGTD field spectrum")
            self.checked = True

    def tiles(self, surface):
        """Bound the projected current cache independently of the surface size."""
        self.validate()
        if self.geometry is None:
            self.nodes = surface.n
            self.geometry = tuple(map(self.backend.buffer, (
                surface.rows, surface.basis, surface.normals,
                np.column_stack((surface.xyz - surface.origin, surface.area)),
            )))
        points = len(surface.xyz)
        for p in range(0, points, self.capacity):
            n = min(self.capacity, points - p)
            batch = self.capacity // n
            for f in range(0, len(surface.frequencies), batch):
                yield f, min(batch, len(surface.frequencies) - f), p, n

    def project(self, tile, previous=False):
        if not previous and self.cached is not None and self.cached[0] == tile:
            return self.cached[1]
        f, nf, p, n = tile
        src = self.previous if previous else self.sums
        values = self.backend.zeros(12 * nf * n)
        self.backend.kernel(
            "love_currents", nf * n, src[2 * f * self.width :], *self.geometry[:3],
            values, n, self.width, p, self.nodes,
        )()
        if not previous:
            self.cached = tile, values
        return values

    def norms(self, surface):
        """Compute area-weighted J, M and complex changes on the device."""
        first = self.previous is None
        stats = np.zeros((len(surface.frequencies), 2, 3))
        b = self.backend
        width = b.pipeline("current_norms").threadExecutionWidth()
        for tile in self.tiles(surface):
            f, nf, p, n = tile
            now = self.project(tile)
            old = now if first else self.project(tile, True)
            part = b.zeros(nf * 6)
            b.kernel(
                "current_norms", nf * 2 * width, now, old, self.geometry[3][4 * p :], part, n
            )()
            stats[f : f + nf] += part.get().reshape(nf, 2, 3)
        if not np.isfinite(stats).all():
            raise FloatingPointError("Nonfinite DGTD surface spectrum during convergence check")
        if first:
            self.previous = b.zeros(self.sums.size)
        b.kernel("copy_spectrum", self.sums.size, self.sums, self.previous)()
        return np.sqrt(stats) * 2**-24, first

    def currents(self, surface):
        """Materialise the spectra for HDF5 or a convergence checkpoint."""
        from gprMax.ntff.equivalent_currents import EquivalentCurrentPhasors

        # Host layered transforms use the same precision as saved-surface
        # replay. Convert only the bounded projected tile, never the volume.
        data = np.empty((len(surface.frequencies), len(surface.xyz), 2, 3), complex)
        for tile in self.tiles(surface):
            f, nf, p, n = tile
            values = self.project(tile).get().reshape(nf, n, 2, 2, 3)
            view = data[f : f + nf, p : p + n]
            view.real, view.imag = values[:, :, :, 0], values[:, :, :, 1]
        if not np.isfinite(data).all():
            raise FloatingPointError("Nonfinite DGTD field spectrum")
        return EquivalentCurrentPhasors(
            surface.xyz, surface.normals, surface.area,
            np.ascontiguousarray(data[:, :, 0]), np.ascontiguousarray(data[:, :, 1])
        )

    def evaluate(self, surface, directions):
        """Integrate bounded ray and surface batches. Reduce each ray on Metal."""
        b = self.backend
        rays = len(directions)
        k = 2 * np.pi * surface.frequencies / surface.speed
        output = np.zeros((len(k), rays, 3), dtype=complex)
        if not output.size:
            return output
        size = 1024
        width = b.pipeline("radiation_integral").threadExecutionWidth()
        vectors = b.buffer(np.asarray(directions, float))
        for tile in self.tiles(surface):
            f, nf, p, n = tile
            tiles = (n + size - 1) // size
            batch = min(nf * rays, max(1, (32 << 20) // (24 * tiles)))
            partial = b.zeros(6 * batch * tiles)
            fixed = (
                self.project(tile), self.geometry[3][4 * p :], b.buffer(k[f : f + nf]),
                vectors, partial, surface.impedance, n, rays, tiles, size,
            )
            dest = output[f : f + nf].reshape(-1, 3)
            for first in range(0, len(dest), batch):
                count = min(batch, len(dest) - first)
                b.kernel("radiation_integral", count * tiles * width, *fixed, first)()
                sums = _reduction(b, partial, count, tiles, 6)().reshape(count, 2, 3)
                dest[first : first + count] += sums[:, 0] + 1j * sums[:, 1]
        return output
