"""Joint field-energy and complex DFT stopping criterion for a standalone DG solve."""

from math import isfinite

import numpy as np

from ..convergence import TransientMonitor
from .rk4 import RK_C


def _modal_envelope(port):
    """Norm of the applied launch sheet, independent of its factorisation.

    For B.T = Q R the norm of B.T @ signals is that of R @ signals.
    Fold only the active spatial columns and stream blocks of time steps.
    Forming the Gram matrix instead would square the condition number.
    """
    from scipy import sparse

    rows = sparse.vstack(port.lift_basis, format="csr")
    basis = rows[:, np.unique(rows.indices)].toarray()
    r = np.linalg.qr(basis.T, mode="r")
    envelope = np.empty(len(port.time))
    for start in range(0, len(envelope), 16384):
        block = slice(start, start + 16384)
        signals = np.stack([signal[block] for _, signal in port.lifts])
        envelope[block] = np.linalg.norm(r @ signals, axis=0)
    return envelope


def _drive_end(ports, waves, times, tolerance, dipoles=(), *, ab_startup=None):
    """Latest significant prescribed sample, including propagation across the TF/SF box."""
    def inactive(wave):
        # A disabled study drive keeps its original gate and a zero gain.
        return wave is None or getattr(wave, "amp", 1.0) == 0

    def last(times, values):
        envelope = np.abs(values)
        if not np.isfinite(envelope).all():
            raise ValueError("Nonfinite DGTD drive in convergence check")
        active = np.flatnonzero(envelope > tolerance * envelope.max(initial=0))
        return times[active[-1]] if active.size else 0.0

    def applied(h, stage, interval, *, startup_endpoint=False):
        """End of the last significant fine interval, including RK startup."""
        if len(times) < 2:
            return 0.0
        ticks = round(times[1] / h)
        index = 0
        peak = finish = 0.0
        # Match standalone._advance and its CUDA graph table exactly. Each
        # output resets the time origin, then the fine loop accumulates h.
        for time in times[:-1]:
            for _ in range(ticks):
                if ab_startup is None or index < ab_startup:
                    value = max(abs(stage(time + c * h)) for c in RK_C)
                    if startup_endpoint and ab_startup is not None:
                        # ABStepper projects a hard gap after each RK tick.
                        # Its final startup endpoint need not be recorded.
                        value = max(value, abs(interval(time, h)))
                else:
                    value = abs(interval(time, h))
                if not isfinite(value):
                    raise ValueError("Nonfinite DGTD drive in convergence check")
                time += h
                index += 1
                # A new peak always replaces the last significant interval.
                # No history of all the fine drive samples is needed.
                peak = max(peak, value)
                if value > tolerance * peak:
                    finish = time
        return finish

    def terminal_end(port):
        if inactive(port.drive):
            return 0.0
        if np.isfinite(port.stop):
            return port.stop
        h = port.integration_dt
        if port.R:
            driven = applied(h, port.stage_drive, port.interval_drive)
            return max(driven, last(times, [port.voltage(t) for t in times]))

        # Hard gaps impose voltage and slope at RK stages, then only
        # the endpoint voltage in the AB recurrence.
        def stage(t):
            return max(abs(port.voltage(t)), h * abs(port.voltage_rate(t)))

        driven = applied(h, stage, lambda t, dt: port.voltage(t + dt), startup_endpoint=True)
        return max(driven, last(times, [stage(t) for t in times]))

    def network_end(port):
        if inactive(port.wave):
            return 0.0
        if np.isfinite(port.stop):
            return port.stop

        def stage(t):
            return max(abs(port.source(t)), port.h * abs(port.source_rate(t)))

        def interval(t, dt):
            voltage, rate = port.interval_drive(t, dt)
            return max(abs(voltage), dt * abs(rate))

        driven = applied(port.h, stage, interval)
        if port.output:
            # Recorded network currents also see the instantaneous slope.
            driven = max(driven, last(times, [stage(t) for t in times]))
        return driven

    end = 0.0
    for port in ports.modal:
        if hasattr(port, "lift_basis") and len(port.drives) == 1:
            end = max(end, last(port.time, _modal_envelope(port)))
            continue
        for _, values in port.lifts:
            end = max(end, last(port.time, values))
    for port in ports.lumped:
        end = max(end, terminal_end(port))
    for port in ports.networks:
        end = max(end, network_end(port))
    for source in dipoles:
        if inactive(source.wave):
            continue
        if np.isfinite(source.stop):
            end = max(end, source.stop)
        elif source.start <= times[-1]:
            end = max(end, applied(source.dt, source.value, source.drive))
    for wave in waves:
        if getattr(wave, "profile", None) is not None:
            end = max(end, wave.profile.drive_end(tolerance))
            continue
        local = np.arange(len(wave.table)) * wave.dt
        travel = np.dot(wave.hi - wave.lo, abs(wave.direction)) / wave.speed
        end = max(end, last(local, np.where(local <= wave.stop - wave.start, wave.table, 0)) + wave.start + travel)
    return end


def terminal_spectrum(port, frequencies, dt, start, stop):
    """Use the resident time traces and stream only a bounded block of inputs."""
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
        if hasattr(history.history, "trace_dft"):
            from .metal_observations import trace_dft

            current = trace_dft(history.history, 1, frequencies, dt, first, end, drive, divisor)
        else:
            from .cuda_observations import trace_dft

            current = trace_dft(
                history.backend, history.history, 1, frequencies, dt, first, end, drive, divisor
            )
        result[:, 1] += current[:, 0]
    return result


def _device_current_norms(surface):
    return (
        not getattr(surface, "ksir", False)
        and not getattr(getattr(surface, "images", None), "active", False)
        and hasattr(getattr(surface, "total", None), "norms")
    )


class ConvergenceMonitor(TransientMonitor):

    def __init__(
        self, spec, op, backend, ports, waves, ntff, probes, dt, steps, dipoles=(), *, ab_startup=None
    ):
        self.spec, self.dt = spec, dt
        self.surfaces = list(ntff.monitors.values())
        self.modal = ports.modal
        self.lumped = ports.lumped
        self.traces = [p.voltage for p in ports.networks if p.output]
        self.traces.extend(p.record for p in ports.networks if p.output)
        if probes.projection is not None:
            self.traces.append(probes.projection)
        bands = [m.frequencies for m in self.surfaces] + [p.band.dft_frequencies for p in self.modal]
        inferred = np.unique(np.concatenate(bands)) if bands else ()
        self.trace_frequencies = np.asarray(spec.frequencies or inferred, dtype=float)
        has_traces = bool(self.traces or self.lumped)
        if not (bands or (has_traces and self.trace_frequencies.size)):
            raise ValueError("DGTD convergence needs an NTFF transform, eigenmode port, or a receiver/terminal with frequencies")
        if spec.frequencies and not has_traces:
            raise ValueError("Explicit convergence frequencies require a receiver or a recorded terminal")
        monitored = np.unique(np.concatenate([*bands, self.trace_frequencies]))
        if monitored.max() >= 0.5 / dt:
            raise ValueError("DGTD convergence frequencies must be below Nyquist")
        positive = monitored[monitored > 0]
        if spec.interval is None and not positive.size:
            raise ValueError("Supply a DGTD convergence interval for a DC-only monitor")
        interval = spec.interval or 1 / positive.min()
        self.stride = max(1, int(np.ceil(interval / dt)))
        times = np.arange(steps) * dt
        tolerance = 0.1 * min(spec.dft_tolerance, np.sqrt(spec.energy_tolerance))
        # Direct retarded-time outputs need a full history across the box.
        minimum = max(
            (observer.minimum_samples for observer in getattr(ntff, "time_monitors", ())),
            default=1,
        )
        self.eligible = max(
            spec.min_time,
            (minimum - 1) * dt,
            max(probes.snapshots, default=0) * dt,
            _drive_end(ports, waves, times, tolerance, dipoles, ab_startup=ab_startup),
        )
        self.mass = op.ref.mass
        det = np.abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
        self.curved = getattr(op, "curved", None)
        if self.curved is not None:
            # Affine cells share M_ref and put |J| in the weight. On a curved
            # cell the volume metric is already integrated into its own mass.
            self.physical_mass = self.curved.mass
            det[self.curved.ids] = 1
        self.weights = 0.5 * det[:, None] / op.bulk.inverse_mass(np.arange(op.k))
        self.device_energy = None
        if hasattr(backend, "gpuarray") or hasattr(backend, "bind_energy"):
            # Table 0 is the common reference mass, 1 ... nc are mapped blocks.
            if self.curved is None:
                lookup = np.zeros(op.k, np.int32)
            else:
                self.mass = np.concatenate((self.mass[None], self.physical_mass))
                lookup = np.asarray(self.curved.lookup + 1, np.int32)
            if hasattr(backend, "bind_energy"):
                self.device_energy = backend.bind_energy(lookup, self.mass, self.weights)
            else:
                self.mass = backend.buffer(self.mass)
                self.weights = backend.buffer(self.weights)
                self.terms = backend.zeros(op.k * 6)
                self.device_sum = backend.gpuarray.sum
                self.device_energy = backend.ab_kernel(
                    "dg_field_energy",
                    op.k * 6,
                    "iPPPPP",
                    op.n,
                    backend.buffer(lookup),
                    self.mass,
                    self.weights,
                    self.terms,
                )
        self.peak_energy = 0.0
        self.previous = {}
        self.accumulated = {}
        self.start = self.streak = 0
        self.history = []
        self.frequencies = monitored

    def energy(self, fields):
        if self.device_energy:
            if not hasattr(fields, "gpudata"):
                return self.device_energy(fields)
            self.device_energy(fields.gpudata)
            return self.device_sum(self.terms).get().item()
        product = self.mass @ fields
        if self.curved is not None:
            product[self.curved.ids] = self.physical_mass @ fields[self.curved.ids]
        return float(np.sum(np.einsum("knc,knc->kc", fields, product) * self.weights))

    def spectra(self, stop):
        # Use complete samples through stop-1. A network current for sample
        # stop is first available when the Maxwell RHS has been evaluated.
        for i, p in enumerate(self.modal):
            f = p.band.dft_frequencies
            block = p.projection.spectrum(f, self.dt, self.start, stop)
            vi = np.einsum("fmvr,fr->fmv", p.coeff, block)
            for name, increment in (("a", (vi[:, :, 0] + vi[:, :, 1]) / 2),
                                    ("b", (vi[:, :, 0] - vi[:, :, 1]) / 2)):
                key = ("port", i, name)
                self.accumulated[key] = self.accumulated.get(key, 0) + increment
                yield key, self.accumulated[key][..., None]
        for i, projection in enumerate(self.traces):
            key = ("trace", i)
            block = projection.spectrum(self.trace_frequencies, self.dt, self.start, stop)
            self.accumulated[key] = self.accumulated.get(key, 0) + block
            yield key, self.accumulated[key][..., None]
        if self.lumped:
            for i, port in enumerate(self.lumped):
                key = ("terminal", i)
                history = port.projection.history
                if hasattr(history, "gpudata") or hasattr(history, "trace_dft"):
                    block = terminal_spectrum(port, self.trace_frequencies, self.dt, self.start, stop)
                else:
                    t = np.arange(self.start, stop) * self.dt
                    phase = self.dt * np.exp(-2j * np.pi * self.trace_frequencies[:, None] * t)
                    voltage = port.projection.read(self.start, stop)[0]
                    if port.R:
                        drive = np.array([port.voltage(ti) for ti in t])
                        current = port.terminal_current(drive, voltage)
                    else:
                        current = port.constraint_current(self.start, stop)
                    block = phase @ np.column_stack((voltage, current))
                self.accumulated[key] = self.accumulated.get(key, 0) + block
                yield key, self.accumulated[key][..., None]
        for i, surface in enumerate(self.surfaces):
            if getattr(surface, "ksir", False):
                from .ksir import trace_phasors

                # KSIR uses both traces independently, including normal field
                # components that are absent from equivalent surface currents.
                weight = np.sqrt(surface.area)[None, :]
                for name, values in zip(("field", "derivative"), trace_phasors(surface)):
                    for component in range(6):
                        yield ("surface", i, name, component), (
                            values[..., component] * weight
                        )[:, None, :]
                continue
            if _device_current_norms(surface):
                continue
            currents = surface.currents()
            w = np.sqrt(currents.area_weights)[:, None]
            for name, values in (("J", currents.electric_current), ("M", currents.magnetic_current)):
                yield ("surface", i, name), (values * w).reshape(len(values), 1, -1)

    def device_norms(self):
        """Read reduced surface norms instead of downloading each device phasor."""
        for surface in self.surfaces:
            if _device_current_norms(surface):
                norms, first = surface.total.norms(surface)
                yield (*norms.transpose(2, 0, 1), first)
