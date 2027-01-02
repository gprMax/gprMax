"""Rational one-port admittances and line and sheet corrections in DGTD."""

from types import SimpleNamespace

import numpy as np

from gprMax.network_ports import RationalNetworkModel
from gprMax.ntff.interface import validate_identifier
from gprMax.ports import (
    RationalNetworkPortOutput,
    RationalNetworkPortResult,
)

from .drive_sampling import AppliedDrive, cut_interval, gated_value
from .native_ports import _History, _lift, _Projection, _terminal_rows
from .rk4 import RK_A, RK_B
from .study import scaled_waveform
from .terminal import terminal_correction, terminal_metadata
from .terminal_spectrum import terminal_spectrum


def _indexed(objects, field):
    result = {}
    for obj in objects:
        key = getattr(obj, field)
        validate_identifier(type(obj).__name__, key)
        if key in result:
            raise ValueError(f"Duplicate DGTD {type(obj).__name__} for {key!r}")
        result[key] = obj
    return result


def network_models(declarations):
    """Validate the coefficients before estimating or binding the load dynamics."""
    return {
        key: RationalNetworkModel(
            key, o.conductance, o.capacitance, o.poles, o.residues, o.allow_active
        )
        for key, o in _indexed(declarations, "ID").items()
    }


def bind_networks(
    objects,
    op,
    backend,
    state,
    rhs,
    waveforms,
    dt,
    iterations,
    h,
    host_models=None,
    *,
    verlet=False,
    layout=None,
):
    models = network_models(objects.get("RationalNetwork", ()))
    if host_models:
        if models.keys() & host_models.keys():
            raise ValueError("DGTD rational network model ID already exists on the host grid")
        models.update(host_models)
    terminals = _indexed(objects.get("NetworkTerminal", ()), "ID")
    drives = _indexed(objects.get("NetworkExcitation", ()), "terminal_id")
    outputs = _indexed(objects.get("NetworkPort", ()), "terminal_id")
    unknown = (drives.keys() | outputs.keys()) - terminals.keys()
    if unknown:
        raise ValueError(f"Unknown DGTD network terminals {sorted(unknown)}")
    ports = []
    for key, obj in terminals.items():
        if obj.network_id not in models:
            raise ValueError(f"Unknown DGTD rational network {obj.network_id!r}")
        ports.append(
            NetworkGap(
                obj,
                models[obj.network_id],
                drives.get(key),
                outputs.get(key),
                op,
                backend,
                state,
                rhs,
                waveforms,
                dt,
                iterations,
                h,
                verlet=verlet,
                layout=layout,
            )
        )
    return ports


def network_modes(model, beta):
    """Local gap/load eigenvalues after eliminating feed-through capacitance."""
    poles, residues = np.asarray(model.poles), np.asarray(model.residues)
    scale = 1 + beta * model.capacitance
    if scale <= 0:
        raise ValueError("DGTD network and gap have nonpositive combined capacitance")
    jac = np.zeros((len(poles) + 1, len(poles) + 1), dtype=complex)
    jac[0, 0] = -beta * model.conductance / scale
    jac[0, 1:] = -beta / scale
    jac[1:, 0] = residues
    jac[1:, 1:] = np.diag(poles)
    return np.linalg.eigvals(jac)


def _check_step(model, beta, h):
    """Check the actual low-storage RK amplification of the local gap/load ODE."""
    roots = h * network_modes(model, beta)
    stable = roots.real <= 1e-12
    z = np.ones(roots.shape, dtype=complex)
    residual = np.zeros_like(z)
    for a, b in zip(RK_A, RK_B):
        residual = a * residual + roots * z
        z += b * residual
    if np.any(np.abs(z[stable]) > 1 + 1e-9):
        raise ValueError(f"DGTD network {model.ID!r} requires a smaller Courant step")


class NetworkGap:
    def __init__(
        self,
        obj,
        model,
        drive,
        output,
        op,
        backend,
        state,
        rhs,
        waveforms,
        dt,
        steps,
        h,
        *,
        verlet=False,
        layout=None,
        line=None,
    ):
        self.line = line
        self.port_id = line.name.rsplit("/", 1)[-1] if line else obj.ID
        self.factor = 2 if line and line.tl else 1
        self.load = model
        correction = terminal_correction(op, obj)
        observation = None
        if correction:
            if not line:
                model.validate_passivity(np.fft.rfftfreq(steps, dt), tolerance=1e-12)
            model, observation = correction.combine(model)
        self.obj, self.model, self.output = obj, model, output
        self.geometry = terminal_metadata(op, obj)
        self.dt, self.h = dt, h
        self.elements, self.length, voltage, lift, self.beta = _terminal_rows(op, obj)
        if layout is not None:
            voltage, lift = layout.row(voltage), layout.row(lift, lift=True)
        self.voltage_row, self.lift = voltage, lift
        self.drive_id = drive.waveform_id if drive else ""
        if drive and self.drive_id not in waveforms:
            raise ValueError(f"Unknown DGTD network waveform {self.drive_id!r}")
        self.wave = scaled_waveform(drive, waveforms.get(self.drive_id))
        self.start = float(drive.start) if drive and drive.start is not None else 0.0
        self.stop = float(drive.stop) if drive and drive.stop is not None else np.inf
        if (
            not np.isfinite(self.start)
            or self.start < 0
            or self.stop <= self.start
            or np.isnan(self.stop)
        ):
            raise ValueError("Invalid DGTD NetworkExcitation time interval")
        self.applied = line.applied if line else None
        if not line and drive and output and (drive.start is not None or drive.stop is not None or h < dt):
            self.applied = AppliedDrive(drive, dt, h, steps)
        self.pending = None
        self.result = None
        if output:
            if not np.isfinite(output.reference_impedance) or output.reference_impedance <= 0:
                raise ValueError("NetworkPort reference_impedance must be finite and positive")
            output._monitor = None
        model.validate_passivity(np.fft.rfftfreq(steps, dt), tolerance=1e-12)
        if verlet:
            if 1 + self.beta * model.capacitance <= 0:
                raise ValueError("DGTD network and gap have nonpositive combined capacitance")
        else:
            _check_step(model, self.beta, h)
        self.voltage = _Projection(backend, state, [voltage], steps if output else 1)
        self.free = backend.zeros(1)
        self.free_voltage = backend.matrix(voltage, rhs, self.free)
        self.current = backend.zeros(1)
        self.inject = _lift(backend, rhs, lift, self.current, 1.0)
        if output:
            self.record = _History(backend, self.current, steps)
            self.op = op
        self.poles = np.array(model.poles, dtype=complex)
        self.residues = np.array(model.residues, dtype=complex)
        self.kernel = None
        if not isinstance(state, np.ndarray):
            coeff = np.column_stack(
                (self.poles.real, self.poles.imag, self.residues.real, self.residues.imag)
            )
            self.coeff = backend.buffer(coeff if coeff.size else np.zeros(4))
            self.x, self.r = (backend.zeros(2 * max(1, len(self.poles))) for _ in range(2))
            self.kernel = self._device_stage(backend, self.x)
        else:
            self.x = np.zeros_like(self.poles)
            self.r = np.zeros_like(self.x)
        self.observe_load = None
        if observation is not None and output:
            from .native_ports import _row

            self.direct_voltage, ratio = observation
            values = np.column_stack((ratio.real, -ratio.imag)).ravel()
            states = self.x if self.kernel is not None else self.x.view(np.float64)
            row = _row(np.arange(values.size), values, values.size)
            self.observe_load = _Projection(backend, states, [row], steps)

    def _device_stage(self, backend, state):
        return backend.ab_kernel(
            "native_network_stage",
            1,
            "PPPPPPi" + "d" * 8,
            self.voltage.values,
            self.free,
            self.coeff,
            state,
            self.r,
            self.current,
            np.int32(len(self.poles)),
            float(self.model.conductance),
            float(self.model.capacitance),
            self.beta,
        )

    def source(self, t):
        if self.wave and self.start <= t <= self.stop:
            return self.factor * self.wave.calculate_value(t - self.start, self.h)
        return 0.0

    def source_rate(self, t):
        if not self.model.capacitance or not self.wave or t < self.start or t > self.stop:
            return 0.0
        d = min(self.h * 1e-3, (self.stop - self.start) / 4.0)
        if t - d < self.start:
            return (-3 * self.source(t) + 4 * self.source(t + d) - self.source(t + 2 * d)) / (2 * d)
        if t + d > self.stop:
            return (3 * self.source(t) - 4 * self.source(t - d) + self.source(t - 2 * d)) / (2 * d)
        return (self.source(t + d) - self.source(t - d)) / (2 * d)

    def sample(self, index, time):
        if self.output:
            self.pending = index
            if self.observe_load is not None:
                self.observe_load.sample(index)

    def _evaluate(self, x, kernel, source, rate, a, b, h):
        if kernel is not None:
            kernel(float(source), float(rate), float(a), float(b), float(h))
        else:
            u = self.voltage.values[0] - source
            c = self.model.capacitance
            self.current[0] = (
                self.model.conductance * u + x.real.sum() + c * (self.free[0] - rate)
            ) / (1 + self.beta * c)
            if h:
                self.r *= a
                self.r += h * (self.poles * x + self.residues * u)
                x += b * self.r

    def stage(self, t, a, b, h, *, interval=None):
        self.voltage.project()
        self.free_voltage()
        clipped = self.wave and interval is not None and cut_interval(
            self.wave, self.start, self.stop, self.h, interval, h
        )
        if clipped and self.pending is not None:
            # Record the instantaneous current, independent of integration quadrature.
            self._evaluate(self.x, self.kernel, self.source(t), self.source_rate(t), 0, 0, 0)
            self.voltage.save(self.pending)
            self.record.save(self.pending)
            self.pending = None
        drive, rate = self.interval_drive(interval, h) if clipped else (self.source(t), self.source_rate(t))
        if self.applied is not None and interval is not None and b:
            self.applied.record(interval, drive / self.factor, a, b)
        self._evaluate(self.x, self.kernel, drive, rate, a, b, h)
        if self.pending is not None:
            self.voltage.save(self.pending)
            self.record.save(self.pending)
            self.pending = None
        self.inject(0.0)

    def bind_ab(self, backend, stepper):
        """Use the same fine-interval polynomial for the gap and its pole currents."""
        self.observe_mean = backend.matrix(self.voltage_row, stepper.mean, self.voltage.values)
        self.predict = None
        if not len(self.poles):
            return
        count = 2 * len(self.poles)
        device = self.kernel is not None
        ids = backend.buffer(np.arange(count, dtype=np.int32))
        x = self.x if device else self.x.view(np.float64)
        rate = self.r if device else self.r.view(np.float64)
        old, older, mean = (backend.zeros(count) for _ in range(3))
        self.predict = backend.ab_kernel("ab_mean", count, "PPPPPii", ids, x, old, older, mean, 1)
        self.advance = backend.ab_kernel("ab_advance", count, "PPPPPd", ids, x, old, older, rate)
        self.mean = mean if device else mean.view(np.complex128)
        self.mean_kernel = self._device_stage(backend, mean) if device else None
        previous = stepper.save_history[1]

        def save():
            previous()
            self.advance(0.0)

        stepper.save_history[1] = save

    def bind_verlet(self, backend, beta):
        """Eliminate the pole states and gap voltage in one midpoint solve.

        With V' = F - beta*I, each midpoint pole is a*x_old + b*(V_mid-S_mid).
        The coefficient of V' in the load law includes both the feed-through
        capacitance and the half-step contribution of the admittance.
        """
        half = self.h / 2
        a = 1 / (1 - half * self.poles)
        b = half * a * self.residues
        y = self.model.conductance + b.real.sum()
        c = self.model.capacitance
        d = c + half * y
        if not np.isfinite([y, d, beta]).all() or 1 + d * beta <= 0:
            raise ValueError(f"Invalid midpoint response for DGTD network {self.model.ID!r}")
        if self.kernel is not None:
            coeff = np.column_stack((a.real, a.imag, b.real, b.imag))
            self.midpoint = backend.ab_kernel(
                "native_network_midpoint",
                1,
                "PPPPPi" + "d" * 7,
                self.voltage.values,
                self.free,
                backend.buffer(coeff if coeff.size else np.zeros(4)),
                self.x,
                self.current,
                np.int32(len(a)),
                y,
                float(c),
                d,
                beta,
                half,
            )
        else:

            def midpoint(source, rate):
                u = self.voltage.values[0] - source
                memory = a * self.x
                self.current[0] = (y * u + memory.real.sum() + d * self.free[0] - c * rate) / (
                    1 + d * beta
                )
                u += half * (self.free[0] - beta * self.current[0])
                self.x[:] = 2 * (memory + b * u) - self.x

            self.midpoint = midpoint

    def verlet(self, start, end):
        self.voltage.project()
        self.free_voltage()
        self.midpoint(*self.midpoint_drive(start, end))

    def midpoint_drive(self, start, end):
        if self.line and self.line.applied is not None:
            return self.factor * self.line.midpoint_voltage((start + end) / 2, end - start), 0.
        if self.wave and (
            getattr(self.wave, "type", None) in ("impulse", "user")
            or cut_interval(self.wave, self.start, self.stop, self.h, start, end - start)
        ):
            drive, rate = self.interval_drive(start, end - start)
        else:
            s0, s1 = self.source(start), self.source(end)
            drive, rate = 0.5 * (s0 + s1), (s1 - s0) / self.h
        if self.applied is not None:
            self.applied.record(start, drive)
        return drive, rate

    def interval_drive(self, time, dt):
        """Mean voltage and capacitive drive rate on the AB interval."""
        if not self.wave:
            return 0.0, 0.0
        drive = gated_value(self.wave, self.start, self.stop, self.h, time, dt)
        rate = (self.source(time + dt) - self.source(time)) / dt if self.model.capacitance else 0.0
        return self.factor * drive, rate

    def interval(self, time, dt):
        self.observe_mean()
        self.free_voltage()
        drive, rate = self.interval_drive(time, dt)
        if self.applied is not None:
            self.applied.record(time, drive / self.factor)
        if self.predict is not None:
            self.predict(0)
            # The RK residual with a=b=0 stores the interval derivative.
            self._evaluate(self.mean, self.mean_kernel, drive, rate, 0.0, 0.0, 1.0)
            self.advance(dt)
        else:
            self._evaluate(self.x, self.kernel, drive, rate, 0.0, 0.0, 0.0)
        self.inject(0.0)

    def _drive_gains(self):
        # Direct response of (terminal voltage, current into the field) to
        # a change in generator voltage. Pole histories already see the fine drive.
        current = self.model.conductance / (1 + self.beta * self.model.capacitance)
        voltage = 1 - self.direct_voltage if self.observe_load is not None else 0.0
        voltage += self.geometry.get("FeedFluxResistance", 0.0) * current
        return voltage, current

    def spectrum(self, frequencies, dt, start, stop):
        """Monitor the same physical voltage and current as the saved terminal."""
        current = self.record.spectrum(frequencies, dt, start, stop)
        if self.line and self.applied is not None:
            drive = self.factor * self.applied.spectrum(frequencies, start, stop)
            return np.hstack((drive[:, None] + self.line.R * current, -current))
        if self.line or self.observe_load is not None or self.applied is not None:
            from gprMax.ntff.conventions import engineering_dft

            generator = np.zeros_like(current)
            if self.wave:
                for first in range(start, stop, 16384):
                    times = np.arange(first, min(first + 16384, stop)) * dt
                    values = np.array([self.source(t) for t in times])
                    generator[:, 0] += engineering_dft(values, frequencies, dt, time_offset=first * dt)
        if self.line:
            # The network state stores current entering the load.
            return np.hstack((generator + self.line.R * current, -current))
        voltage = self.voltage.spectrum(frequencies, dt, start, stop)
        if self.observe_load is not None:
            load = self.observe_load.spectrum(frequencies, dt, start, stop)
            voltage = generator + self.direct_voltage * (voltage - generator) + load
        if "GapSheetGroup" in self.geometry:
            voltage -= self.geometry["FeedFluxResistance"] * current
        if self.applied is not None:
            delta = self.applied.spectrum(frequencies, start, stop)[:, None] - generator
            dv, di = self._drive_gains()
            voltage += dv * delta
            current -= di * delta
        return np.hstack((voltage, current))

    def write(self, h5, times):
        if self.output is None:
            return
        v, current = self.voltage.read(stop=len(times))[0], self.record.read(stop=len(times))[0]
        if self.line:
            self.line.write(h5, times, measured_current=-current)
            return
        generator = np.array([self.source(t) for t in times])
        if self.observe_load is not None:
            v = generator + self.direct_voltage * (v - generator) + self.observe_load.read(stop=len(times))[0]
        if "GapSheetGroup" in self.geometry:
            v = v - self.geometry["FeedFluxResistance"] * current
        if not np.isfinite([v, current, generator]).all():
            raise ValueError(f"Nonfinite DGTD network port trace at {self.obj.ID!r}")
        # Recorded current enters the load. Power waves use current into the EM domain.
        group = h5.create_group(f"ports/{self.obj.ID}")
        applied = self.applied.save(group, len(times)) if self.applied is not None else None
        gains = self._drive_gains()
        if applied is not None:
            group.attrs["GeneratorFeedthrough"] = gains
        zref = self.output.reference_impedance
        vs, its, inc, ref, result, metadata = terminal_spectrum(
            self.op, v, -current, self.dt, zref, self.output.spectrum_limit,
            port_id=self.obj.ID, network=True,
            driven=bool(np.any(generator if applied is None else applied)),
            applied_voltage=applied, applied_dt=self.h, network_drive=(generator, gains),
        )
        self.result = RationalNetworkPortResult(
            time=times,
            generator_voltage=generator,
            total_voltage=v,
            network_current=current,
            total_voltage_spectrum=vs,
            network_current_spectrum=-its,
            terminal_current_spectrum=its,
            incident_voltage_spectrum=inc,
            reflected_voltage_spectrum=ref,
            **result,
        )
        group.attrs.update(
            Name=self.obj.ID,
            PortMode="rational_network",
            SourceType="RationalNetworkTerminal",
            NetworkModelID=self.model.ID,
            Polarisation=self.obj.polarisation,
            **self.geometry,
            GapLength=self.length,
            GapVolumeGroup="" if "GapSheetGroup" in self.geometry else (self.obj.gap or ""),
            ReferenceImpedance=zref,
            WaveformID=self.drive_id,
            Conductance=self.load.conductance,
            Capacitance=self.load.capacitance,
            TimeSampleOffset=0.0,
            **metadata,
        )
        group["poles"], group["residues"] = np.asarray(self.load.poles, complex), np.asarray(self.load.residues, complex)
        RationalNetworkPortOutput.write_datasets(group, self.result)
        # A scene may outlive its device queue and all of the integration buffers.
        self.output._monitor = SimpleNamespace(result=self.result)
