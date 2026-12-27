"""Joint field-energy and complex DFT stopping criterion for a standalone DG solve."""

import numpy as np


def _drive_end(ports, waves, times, tolerance, dipoles=()):
    """Latest significant prescribed sample, including propagation across the TF/SF box."""
    def last(times, values):
        envelope = np.abs(values)
        if not np.isfinite(envelope).all():
            raise ValueError("Nonfinite DGTD drive in convergence check")
        active = np.flatnonzero(envelope > tolerance * envelope.max(initial=0))
        return times[active[-1]] if active.size else 0.0

    end = 0.0
    for port in ports.modal:
        for _, values in port.lifts:
            end = max(end, last(port.time, values))
    for port, drive in ([(p, p.voltage) for p in ports.lumped] +
                        [(p, p.source) for p in ports.networks if p.wave]):
        # Respect explicitly gated drives, including pulses between output samples.
        if np.isfinite(port.stop):
            end = max(end, port.stop)
        else:
            end = max(end, last(times, [drive(t) for t in times]))
    for source in dipoles:
        if np.isfinite(source.stop):
            end = max(end, source.stop)
        elif source.start <= times[-1]:
            fine = np.arange(source.start, times[-1] + source.dt / 2, source.dt)
            end = max(end, last(fine, [source.value(t) for t in fine]))
    for wave in waves:
        if getattr(wave, "profile", None) is not None:
            end = max(end, wave.profile.drive_end(tolerance))
            continue
        local = np.arange(len(wave.table)) * wave.dt
        travel = np.dot(wave.hi - wave.lo, abs(wave.direction)) / wave.speed
        end = max(end, last(local, np.where(local <= wave.stop - wave.start, wave.table, 0)) + wave.start + travel)
    return end


def _relative_change(norm, previous_norm, difference):
    # Each channel has its own floor at spectral nulls.
    scale = np.maximum(norm, previous_norm)
    floor = np.maximum(1e-12 * scale.max(axis=0), np.finfo(float).tiny)
    return float(np.max(difference / np.maximum(scale, floor)))


def _device_current_norms(surface):
    return (
        not getattr(surface, "ksir", False)
        and not getattr(getattr(surface, "images", None), "active", False)
        and hasattr(getattr(surface, "total", None), "norms")
    )


class ConvergenceMonitor:

    def __init__(self, spec, op, backend, ports, waves, ntff, probes, dt, steps, dipoles=()):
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
            _drive_end(ports, waves, times, tolerance, dipoles),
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
                if hasattr(port.projection.history, "gpudata"):
                    from .cuda_observations import terminal_spectrum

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

    def check(self, i, fields):
        energy = self.energy(fields)
        self.peak_energy = max(self.peak_energy, energy)
        residual = energy / self.peak_energy if self.peak_energy else 1.0
        change, excited = 0.0, False
        for key, current in self.spectra(i):
            old = self.previous.get(key)
            norm = np.linalg.norm(current, axis=-1)
            excited |= bool(norm.any())
            if old is None:
                change = np.inf
            else:
                delta = np.linalg.norm(current - old, axis=-1)
                change = max(change, _relative_change(norm, np.linalg.norm(old, axis=-1), delta))
            if not np.isfinite(current).all() or not np.isfinite(energy):
                raise FloatingPointError("Nonfinite DGTD field or spectrum during convergence check")
            self.previous[key] = current
        for surface in self.surfaces:
            if _device_current_norms(surface):
                norms, first = surface.total.norms(surface)
                norm, old_norm, delta = norms.transpose(2, 0, 1)
                excited |= bool(norm.any())
                if first:
                    change = np.inf
                else:
                    change = max(change, _relative_change(norm, old_norm, delta))
        if not np.isfinite(energy):
            raise FloatingPointError("Nonfinite DGTD field or spectrum during convergence check")
        passed = (self.start * self.dt >= self.eligible and excited and self.peak_energy > 0
                  and residual <= self.spec.energy_tolerance and change <= self.spec.dft_tolerance)
        self.streak = self.streak + 1 if passed else 0
        self.history.append((i * self.dt, energy, residual, change, self.streak))
        self.start = i
        return self.streak >= self.spec.consecutive

    def write(self, group, steps, count, converged):
        group.attrs.update(reason="converged" if converged else "time_window", requested_samples=steps,
                           completed_samples=count, eligible_after_s=self.eligible,
                           check_interval_s=self.stride * self.dt, consecutive=self.spec.consecutive,
                           energy_tolerance=self.spec.energy_tolerance, dft_tolerance=self.spec.dft_tolerance)
        group["frequencies_Hz"] = self.frequencies
        for j, name in enumerate(("time_s", "field_energy_J", "relative_energy", "relative_dft_change", "consecutive_passes")):
            group[name] = np.asarray([row[j] for row in self.history])
