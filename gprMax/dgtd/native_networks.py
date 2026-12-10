"""Rational one-port admittances coupled to power-conjugate DGTD volume gaps."""

import numpy as np
from scipy import sparse

from gprMax.dispersion import complex_relative_permeability, complex_relative_permittivity
from gprMax.network_ports import RationalNetworkModel
from gprMax.ntff.interface import validate_identifier
from gprMax.ports import (
    DEFAULT_INCIDENT_FLOOR_DB,
    RationalNetworkPortOutput,
    RationalNetworkPortResult,
    _safe_complex_divide,
)

from .native_ports import _Projection, _lift, _terminal_rows
from .rk4 import RK_A, RK_B


def _indexed(objects, field):
    result = {}
    for obj in objects:
        key = getattr(obj, field)
        validate_identifier(type(obj).__name__, key)
        if key in result:
            raise ValueError(f"Duplicate DGTD {type(obj).__name__} for {key!r}")
        result[key] = obj
    return result


def bind_networks(objects, op, backend, state, rhs, waveforms, dt, iterations, h, host_models=None):
    models = {
        key: RationalNetworkModel(key, o.conductance, o.capacitance, o.poles, o.residues, o.allow_active)
        for key, o in _indexed(objects.get("RationalNetwork", ()), "ID").items()
    }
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
            )
        )
    return ports


def _check_step(model, beta, h):
    """Check the actual low-storage RK amplification of the local gap/load ODE."""
    poles, residues = np.asarray(model.poles), np.asarray(model.residues)
    scale = 1 + beta * model.capacitance
    if scale <= 0:
        raise ValueError("DGTD network and gap have nonpositive combined capacitance")
    jac = np.zeros((len(poles) + 1, len(poles) + 1), dtype=complex)
    jac[0, 0] = -beta * model.conductance / scale
    jac[0, 1:] = -beta / scale
    jac[1:, 0] = residues
    jac[1:, 1:] = np.diag(poles)
    roots = h * np.linalg.eigvals(jac)
    stable = roots.real <= 1e-12
    z = np.ones(roots.shape, dtype=complex)
    residual = np.zeros_like(z)
    for a, b in zip(RK_A, RK_B):
        residual = a * residual + roots * z
        z += b * residual
    if np.any(np.abs(z[stable]) > 1 + 1e-9):
        raise ValueError(f"DGTD network {model.ID!r} requires a smaller Courant step")


class NetworkGap:
    def __init__(self, obj, model, drive, output, op, backend, state, rhs, waveforms, dt, steps, h):
        self.obj, self.model, self.output = obj, model, output
        self.dt, self.h = dt, h
        self.elements, self.length, voltage, lift, self.beta = _terminal_rows(op, obj)
        self.drive_id = drive.waveform_id if drive else ""
        if drive and self.drive_id not in waveforms:
            raise ValueError(f"Unknown DGTD network waveform {self.drive_id!r}")
        self.wave = waveforms.get(self.drive_id)
        self.start = float(drive.start) if drive and drive.start is not None else 0.0
        self.stop = float(drive.stop) if drive and drive.stop is not None else np.inf
        if not np.isfinite(self.start) or self.start < 0 or self.stop <= self.start or np.isnan(self.stop):
            raise ValueError("Invalid DGTD NetworkExcitation time interval")
        self.pending = None
        self.result = None
        if output:
            if not np.isfinite(output.reference_impedance) or output.reference_impedance <= 0:
                raise ValueError("NetworkPort reference_impedance must be finite and positive")
            output._monitor = self
        model.validate_passivity(np.fft.rfftfreq(steps, dt), tolerance=1e-12)
        _check_step(model, self.beta, h)
        self.voltage = _Projection(backend, state, [voltage], steps if output else 1)
        self.free = backend.zeros(1)
        self.free_voltage = backend.matrix(voltage, rhs, self.free)
        self.current = backend.zeros(1)
        self.inject = _lift(backend, rhs, lift, self.current, 1.0)
        if output:
            self.record = _Projection(backend, self.current, [sparse.eye(1, format="csr")], steps)
            edges = np.maximum.reduce(
                [np.linalg.norm(op.xyz[:, i] - op.xyz[:, j], axis=1) for i in range(4) for j in range(i)]
            )
            frequency = np.fft.rfftfreq(steps, dt)
            self.cells = np.full_like(frequency, np.inf)
            for group in np.unique(op.bulk.groups):
                axes = op.bulk.axes[group]
                edge = edges[op.bulk.groups == group].max()
                # Bound the shortest wavelength across principal directions.
                er = np.maximum.reduce(
                    [
                        (
                            abs(complex_relative_permittivity(m, frequency))
                            if m.se or getattr(m, "poles", 0)
                            else np.full_like(frequency, m.er)
                        )
                        for m in axes
                    ]
                )
                mr = np.maximum.reduce(
                    [
                        abs(complex_relative_permeability(m, frequency)) if m.sm else np.full_like(frequency, m.mr)
                        for m in axes
                    ]
                )
                self.cells[1:] = np.minimum(
                    self.cells[1:], 1 / (edge * frequency[1:] * np.sqrt(op.bulk.eps0 * op.bulk.mu0 * er[1:] * mr[1:]))
                )
        self.poles = np.array(model.poles, dtype=complex)
        self.residues = np.array(model.residues, dtype=complex)
        self.kernel = None
        if hasattr(state, "gpudata"):
            coeff = np.column_stack((self.poles.real, self.poles.imag, self.residues.real, self.residues.imag))
            self.coeff = backend.buffer(coeff if coeff.size else np.zeros(1))
            self.x, self.r = (backend.zeros(max(1, 2 * len(self.poles))) for _ in range(2))
            self.kernel = backend.ab_kernel(
                "native_network_stage",
                1,
                "PPPPPPi" + "d" * 8,
                self.voltage.values,
                self.free,
                self.coeff,
                self.x,
                self.r,
                self.current,
                np.int32(len(self.poles)),
                model.conductance,
                model.capacitance,
                self.beta,
            )
        else:
            self.x = np.zeros_like(self.poles)
            self.r = np.zeros_like(self.x)

    def source(self, t):
        if self.wave and self.start <= t <= self.stop:
            return self.wave.calculate_value(t - self.start, self.h)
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

    def stage(self, t, a, b, h):
        self.voltage.project()
        self.free_voltage()
        source, rate = self.source(t), self.source_rate(t)
        if self.kernel is not None:
            self.kernel(float(source), float(rate), a, b, h)
        else:
            u = self.voltage.values[0] - source
            c = self.model.capacitance
            self.current[0] = (self.model.conductance * u + self.x.real.sum() + c * (self.free[0] - rate)) / (
                1 + self.beta * c
            )
            if h:
                self.r *= a
                self.r += h * (self.poles * self.x + self.residues * u)
                self.x += b * self.r
        if self.pending is not None:
            self.voltage.save(self.pending)
            self.record.sample(self.pending)
            self.pending = None
        self.inject(0.0)

    def write(self, h5, times):
        if self.output is None:
            return
        v, current = self.voltage.read()[0], self.record.read()[0]
        generator = np.array([self.source(t) for t in times])
        if not np.isfinite([v, current, generator]).all():
            raise ValueError(f"Nonfinite DGTD network port trace at {self.obj.ID!r}")
        f = np.fft.rfftfreq(len(times), self.dt)
        cells = self.cells
        full_band = self.output.spectrum_limit == "nyquist"
        mesh_valid = cells >= (10.0 if full_band else self.output.spectrum_limit)
        first_unresolved = np.flatnonzero(~mesh_valid)
        stop = int(first_unresolved[0]) if len(first_unresolved) else len(f)
        mesh_limit = f[stop - 1]
        keep = slice(None) if full_band else slice(stop)
        f, cells, mesh_valid = f[keep], cells[keep], mesh_valid[keep]
        vs, ins, gs = (self.dt * np.fft.rfft(x)[keep] for x in (v, current, generator))
        # The network current points into the load; power waves use current into the EM domain.
        its = -ins
        zref = self.output.reference_impedance
        inc, ref = (vs + zref * its) / 2, (vs - zref * its) / 2
        s11, sok = _safe_complex_divide(ref, inc, complex)
        zin, zok = _safe_complex_divide(vs, its, complex)
        yin, yok = _safe_complex_divide(its, vs, complex)
        peak = np.max(abs(inc), initial=0.0)
        db = np.full_like(f, -np.inf)
        nonzero = abs(inc) > 0
        db[nonzero] = 20 * np.log10(abs(inc[nonzero]) / peak)
        srcok = (self.wave is not None) & (db >= DEFAULT_INCIDENT_FLOOR_DB)
        tail = np.max(np.abs(v[-max(1, len(v) // 20) :]))
        tail_db = 20 * np.log10(tail / np.max(np.abs(v))) if tail else -np.inf
        self.result = RationalNetworkPortResult(
            time=times,
            generator_voltage=generator,
            total_voltage=v,
            network_current=current,
            frequency=f,
            generator_spectrum=gs,
            total_voltage_spectrum=vs,
            network_current_spectrum=ins,
            terminal_current_spectrum=its,
            incident_voltage_spectrum=inc,
            reflected_voltage_spectrum=ref,
            s11=s11,
            zin=zin,
            yin=yin,
            source_valid=srcok,
            mesh_valid=mesh_valid,
            gap_correction_valid=np.ones_like(mesh_valid),
            valid_s11=srcok & sok & mesh_valid,
            valid_zin=zok & mesh_valid,
            valid_yin=yok & mesh_valid,
            incident_relative_db=db,
            cells_per_minimum_wavelength=cells,
            tail_relative_db=tail_db,
        )
        group = h5.create_group(f"ports/{self.obj.ID}")
        group.attrs.update(
            Name=self.obj.ID,
            PortMode="rational_network",
            SourceType="RationalNetworkTerminal",
            NetworkModelID=self.model.ID,
            Polarisation=self.obj.polarisation,
            Position=self.obj.point,
            GapLength=self.length,
            GapVolumeGroup=self.obj.gap or "",
            ReferenceImpedance=zref,
            WaveformID=self.drive_id,
            Conductance=self.model.conductance,
            Capacitance=self.model.capacitance,
            TimeSampleOffset=0.0,
            GapCorrection="none",
            TailRelativeLevelDB=tail_db,
            IncidentFloorDB=DEFAULT_INCIDENT_FLOOR_DB,
            MinimumWavelengthCells=10.0 if full_band else self.output.spectrum_limit,
            SpectrumLimitMode="nyquist" if full_band else "minimum_wavelength_cells",
            MeshFrequencyLimit=mesh_limit,
            NyquistFrequency=0.5 / self.dt,
            IndependentFrequencyResolution=1 / (len(times) * self.dt),
            Window="rectangular",
        )
        group["poles"], group["residues"] = self.poles, self.residues
        RationalNetworkPortOutput.write_datasets(group, self.result)
