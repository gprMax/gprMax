"""Joint field-energy and complex DFT stopping criterion for a standalone DG solve."""

from math import isfinite

import numpy as np

from ..convergence import TransientMonitor
from .modal_drives import drive_signals
from .rk4 import RK_C


def launch_envelope(factor, signals):
    """Norm of the applied spatial lift, invariant under a change of row basis."""
    width = max(1, (1 << 18) // len(signals))
    result = np.empty(len(signals[0]))
    for start in range(0, len(result), width):
        block = slice(start, start + width)
        coefficients = np.stack([signal[block] for signal in signals])
        result[block] = np.linalg.norm(factor @ coefficients, axis=0)
    return result


def modal_envelopes(port, signals, dt):
    """Threshold each driven mode independently, even when they share lift rows."""
    if len(port.drives) == 1:
        yield launch_envelope(port.drive_factor, signals)
        return
    # Reconstruct only one drive at a time, and only for convergence runs.
    # A small late input can disappear in the norm of the combined source.
    samples, profiles = port.drive_profiles
    for i, drive in enumerate(port.drives):
        coeff = profiles[i :: len(port.drives)]
        frequencies = port.bank.drive_frequencies if hasattr(port, "bank") else port.tracking_frequencies
        separate = list(drive_signals(samples, dt, frequencies, coeff, [drive]))
        yield launch_envelope(port.drive_factor, separate)


def inactive(wave):
    """An omitted study source retains the passive terminal and its original gate."""
    return wave is None or getattr(wave, "amp", 1.0) == 0


def _drive_end(ports, waves, times, tolerance, dipoles=(), *, ab_startup=None):
    """Latest significant prescribed sample, including propagation across the TF/SF box."""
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
        if port.lifts:
            signals = [values for _, values in port.lifts]
            for envelope in modal_envelopes(port, signals, ports.dt):
                end = max(end, last(port.time, envelope))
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
    if getattr(port, "applied", None) is not None:
        drive = port.applied.spectrum(frequencies, start, stop)
        voltage = port.projection.spectrum(frequencies, dt, start, stop)[:, 0]
        if port.frill is not None:
            voltage = 2 * drive - voltage
        return np.column_stack((voltage, port.terminal_current(drive, voltage)))

    history = port.projection.history
    if not (hasattr(history, "gpudata") or hasattr(history, "trace_dft")):
        t = np.arange(start, stop) * dt
        phase = dt * np.exp(-2j * np.pi * frequencies[:, None] * t)
        voltage = port.projection.read(start, stop)[0]
        if port.R:
            drive = np.array([port.voltage(ti) for ti in t])
            current = port.terminal_current(drive, voltage)
        else:
            current = port.constraint_current(start, stop)
        return phase @ np.column_stack((voltage, current))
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


def modal_reference(ports):
    """Use the same isolated incident channel as the scattering column."""
    if getattr(ports, "additional_drive", True):
        return None
    sources = [(i, p, drive) for i, p in enumerate(ports.modal) for drive in p.drives]
    if len(sources) != 1:
        return None
    i, port, drive = sources[0]
    return ("port", i, "a"), port.indices.index(drive.mode)


def wall_pole_mask(op):
    """Select the dynamic states in each packed 3D impedance-wall record."""
    walls = op.wall.reshape(-1, 3)
    walls = walls[walls[:, 1] > 0]
    walls = walls[np.argsort(walls[:, 2])]
    mask = np.ones(op.history_size, dtype=bool)
    for (_, order, start), end in zip(walls, [*walls[1:, 2], op.history_size]):
        # Each node stores a three-component RK input followed by the
        # pole states. AB stepping leaves that startup input unchanged.
        mask[start:end].reshape(-1, order + 1, 3)[:, 0, :] = False
    return mask


class ConvergenceMonitor(TransientMonitor):

    def __init__(
        self, spec, op, backend, ports, waves, ntff, probes, dt, steps, dipoles=(), *, ab_startup=None
    ):
        self.spec, self.dt = spec, dt
        self.surfaces = list(ntff.monitors.values())
        self.modal = ports.modal
        self.modal_reference = modal_reference(ports) if spec.dft_tolerance is not None else None
        self.lumped = ports.lumped
        self.network_peaks = []
        for port in ports.networks:
            if port.model.allow_active:
                raise ValueError("DGTD convergence requires passive network terminals")
            size = len(port.poles) + int(bool(port.model.capacitance))
            if size:
                self.network_peaks.append((port, np.zeros(size)))
        self.traces = [p for p in ports.networks if p.output]
        self.receiver_projection = probes.projection
        self.receiver_mask = None
        if getattr(probes, "study_receivers", None):
            self.receiver_mask = np.asarray([
                probes.study_receivers.get(i, (None, True))[1]
                for i, (_, _, fields, _) in enumerate(probes.receivers) for _ in fields
            ], dtype=bool)
        if probes.projection is not None and (self.receiver_mask is None or self.receiver_mask.any()):
            self.traces.append(probes.projection)
        bands = [m.frequencies for m in self.surfaces] + [p.band.dft_frequencies for p in self.modal]
        inferred = np.unique(np.concatenate(bands)) if bands else ()
        self.trace_frequencies = np.asarray(spec.frequencies or inferred, dtype=float)
        has_traces = bool(self.traces or self.lumped)
        if spec.dft_tolerance is not None and not (bands or (has_traces and self.trace_frequencies.size)):
            raise ValueError("DGTD convergence needs an NTFF transform, eigenmode port, or a receiver/terminal with frequencies")
        if spec.dft_tolerance is not None and spec.frequencies and not has_traces:
            raise ValueError("Explicit convergence frequencies require a receiver or a recorded terminal")
        monitored = np.unique(np.concatenate([*bands, self.trace_frequencies]))
        if monitored.size and monitored.max() >= 0.5 / dt:
            raise ValueError("DGTD convergence frequencies must be below Nyquist")
        positive = monitored[monitored > 0]
        if spec.interval is None and not positive.size:
            raise ValueError("Supply a DGTD convergence interval for a DC-only monitor")
        interval = spec.interval or 1 / positive.min()
        self.stride = max(1, int(np.ceil(interval / dt)))
        times = np.arange(steps) * dt
        tolerance = spec.drive_tolerance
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

    def bind_histories(self, histories, *, wall=None, op=None):
        """Track each passive wall or dispersive block independently of field energy."""
        self.histories = tuple(histories)
        self.wall_mask = None
        if wall is not None:
            self.wall_mask = wall_pole_mask(op)
            self.histories = (wall, *self.histories)
        self.history_peaks = np.zeros(len(self.histories))

    def check(self, i, fields):
        for j, state in enumerate(getattr(self, "histories", ())):
            values = state.get() if hasattr(state, "get") else state
            if j == 0 and self.wall_mask is not None:
                values = values[self.wall_mask]
            norm = np.linalg.norm(np.asarray(values, dtype=float).ravel())
            if not np.isfinite(norm):
                raise FloatingPointError("Nonfinite DGTD material or wall state during convergence check")
            self.history_peaks[j] = max(self.history_peaks[j], norm)
            if norm > np.sqrt(self.spec.energy_tolerance) * self.history_peaks[j]:
                self.eligible = max(self.eligible, i * self.dt)
        # Individual pole currents can cancel at the port while energy remains
        # in the network. Check the small state vectors only at checkpoints.
        for port, peak in self.network_peaks:
            state = port.x
            if hasattr(state, "get"):
                pairs = state.get().reshape(-1, 2)[: len(port.poles)]
                amplitude = np.hypot(pairs[:, 0], pairs[:, 1])
            else:
                amplitude = np.abs(state)
            if port.model.capacitance:
                port.voltage.project()
                voltage = port.voltage.values
                if hasattr(voltage, "get"):
                    voltage = voltage.get()
                amplitude = np.append(amplitude, abs(voltage[0] - port.source(i * self.dt)))
            if not np.isfinite(amplitude).all():
                raise FloatingPointError("Nonfinite DGTD network state during convergence check")
            np.maximum(peak, amplitude, out=peak)
            if np.any(amplitude > np.sqrt(self.spec.energy_tolerance) * peak):
                self.eligible = max(self.eligible, i * self.dt)
        return super().check(i, fields)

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
            if projection is self.receiver_projection and self.receiver_mask is not None:
                block = block[:, self.receiver_mask]
            self.accumulated[key] = self.accumulated.get(key, 0) + block
            yield key, self.accumulated[key][..., None]
        if self.lumped:
            for i, port in enumerate(self.lumped):
                key = ("terminal", i)
                block = terminal_spectrum(port, self.trace_frequencies, self.dt, self.start, stop)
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
