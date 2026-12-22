"""Power-conjugate DG terminals and modal ports.

DG uses collocated E/H at integer times. The vector port projects these fields
onto the numerical modes of its meshed aperture.
"""

from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.signal import hilbert

from gprMax.eigenmode_config import EigenmodeBandpassWaveform, EigenmodeBandSpec
from gprMax.eigenmode_ports import INCIDENT_FLOOR_DB, _incident_ratio_valid
from gprMax.ntff.conventions import engineering_dft
from gprMax.ntff.interface import validate_identifier
from gprMax.ports import DEFAULT_INCIDENT_FLOOR_DB, VoltageSourcePortResult


def _row(indices, values, size):
    row = sparse.coo_matrix(
        (np.ravel(values), (np.zeros(np.size(indices), dtype=int), np.ravel(indices))),
        shape=(1, size),
    ).tocsr()
    row.eliminate_zeros()
    return row


class _History:
    """Record resident scalars without transferring them at every sample."""

    def __init__(self, backend, values, iterations):
        self.backend = backend
        self.width = int(values.size)
        self.values = values
        self.iterations = int(iterations)
        self.history = backend.zeros(self.iterations * self.width)
        self.record_kernel = None
        if not isinstance(self.history, np.ndarray):
            self.record_kernel = backend.ab_kernel(
                "native_port_record", self.width, "PPQ", self.values, self.history
            )

    def save(self, index):
        if not 0 <= index < self.iterations:
            raise IndexError("DGTD history sample outside the recording")
        offset = int(index) * self.width
        if self.record_kernel is None:
            self.history[offset : offset + self.width] = self.values
        else:
            self.record_kernel(offset)

    def read(self, start=0, stop=None):
        h = self.history[start * self.width : None if stop is None else stop * self.width]
        if hasattr(h, "get"):
            h = h.get()
            if not h.flags.owndata:
                # Metal exposes shared storage. Port results can outlive the solver.
                h = h.copy()
        return h.reshape(-1, self.width).T

    def spectrum(self, frequencies, dt, start=0, stop=None):
        """Transform completed samples without losing the original time origin."""
        if hasattr(self.history, "gpudata"):
            from .cuda_observations import trace_dft

            stop = self.history.size // self.width if stop is None else stop
            return trace_dft(self.backend, self.history, self.width, frequencies, dt, start, stop)
        if hasattr(self.history, "trace_dft"):
            stop = self.history.size // self.width if stop is None else stop
            return self.history.trace_dft(self.width, frequencies, dt, start, stop)
        return engineering_dft(self.read(start, stop).T, frequencies, dt, time_offset=start * dt)


class _Projection(_History):
    """Project fields onto port or receiver rows before recording."""

    def __init__(self, backend, source, rows, iterations):
        super().__init__(backend, backend.zeros(len(rows)), iterations)
        self.project = backend.matrix(sparse.vstack(rows, format="csr"), source, self.values)

    def sample(self, index):
        self.project()
        self.save(index)


def _lift(backend, rhs, vector, feedback=None, gain=0.0):
    ids = np.ascontiguousarray(vector.indices, dtype=np.int32)
    weights = np.ascontiguousarray(vector.data, dtype=np.float64)
    if not isinstance(rhs, np.ndarray):
        device_ids, device_weights = backend.buffer(ids), backend.buffer(weights)
        # Metal requires a valid buffer even for a prescribed sheet with zero gain.
        if feedback is None:
            feedback, gain = device_weights, 0.0
        kernel = backend.ab_kernel(
            "native_port_lift",
            len(ids),
            "PPPPdd",
            device_ids,
            device_weights,
            rhs,
            feedback,
        )

        def add(amplitude):
            # Retain both device buffers for the lifetime of the launch closure.
            _ = device_ids, device_weights
            kernel(float(amplitude), float(gain))

    else:

        def add(amplitude):
            value = amplitude if feedback is None else amplitude - gain * feedback[0]
            rhs[ids] += value * weights

    return add


def _frequency_waves(voltage, current, impedance):
    """Unit-peak phasors give cycle-average power |a|² − |b|²."""
    root = 2 * np.sqrt(2 * impedance)
    return (voltage + impedance * current) / root, (voltage - impedance * current) / root


def _divide(values, reference, valid):
    result = np.full(np.shape(values), complex(np.nan, np.nan))
    return np.divide(values, reference, out=result, where=valid)


def _band(obj, dt):
    from gprMax.user_objects.cmds_multiuse import _validate_eigenmode_dft

    b = obj.kwargs
    fmin, fmax, points = float(b["fmin"]), float(b["fmax"]), int(b["points"])
    _validate_eigenmode_dft("DG EigenmodeBand", fmin, fmax, points)
    if not isinstance(b["id"], str) or not b["id"] or any(c.isspace() for c in b["id"]):
        raise ValueError("DG EigenmodeBand id must be a nonempty token")
    extra = (
        np.atleast_1d(b["frequencies"]).astype(float)
        if b.get("frequencies") is not None
        else np.empty(0)
    )
    threshold = float(b.get("spectral_threshold", 1e-3))
    if (
        not 0 < fmin <= fmax < 0.5 / dt
        or points < 1
        or not 0 < threshold < 1
        or np.any((extra < fmin) | (extra > fmax))
        or not np.isfinite(extra).all()
    ):
        raise ValueError(
            "DG EigenmodeBand requires positive frequencies below Nyquist and a valid threshold"
        )
    transition = b.get("transition", "auto")
    if transition != "auto" and (not np.isfinite(float(transition)) or float(transition) <= 0):
        raise ValueError("DG EigenmodeBand transition must be auto or a positive frequency")
    return EigenmodeBandSpec(
        id=b["id"],
        fmin=fmin,
        fmax=fmax,
        points=points,
        frequencies=tuple(extra),
        spectral_threshold=threshold,
        transition=transition,
    )


def mode_indices(modes):
    raw = np.atleast_1d(modes)
    if len(raw) == 0 or any(isinstance(v, (bool, np.bool_)) or int(v) != v or v < 1 for v in raw):
        raise ValueError("Native DG modes must be positive integer indices")
    indices = tuple(range(1, int(raw[0]) + 1)) if np.isscalar(modes) else tuple(map(int, raw))
    if tuple(sorted(set(indices))) != indices:
        raise ValueError("Native DG modes must be unique and increasing")
    return indices


def validate_modal_options(objects, field_order=4):
    """Check options even when a geometry-only run stops before constructing a backend."""
    from .port_symmetry import symmetry_order
    from .vector_modes import port_order
    from .virtual_guide import configurations

    virtual = configurations(objects)
    for obj in objects:
        if type(obj).__name__ == "EigenmodePort":
            p = obj.kwargs
            if "launch_offset" in p and "pml_backing" not in p:
                raise ValueError("launch_offset requires a PML-backed numerical port")
            mode_indices(p["modes"])
            port_order(p.get("element_order", "auto"), field_order)
            order = symmetry_order(p.get("symmetry", "auto"))
            if p.get("mode_polarizations") is not None and order is not None and order < 3:
                raise ValueError(
                    "DGTD mode_polarizations requires automatic symmetry detection or "
                    "a Cnv or Cn aperture with n >= 3"
                )
            if "pml_backing" not in p and p["port"] not in virtual:
                raise ValueError("DGTD EigenmodePort requires VirtualWaveguide or pml_backing")
            if p.get("tracking", "auto") != "auto" or p.get("verification", "fast") != "fast":
                raise ValueError("DG vector ports use automatic FEM tracking and fast verification")
        if type(obj).__name__ == "EigenmodeExcitation" and obj.kwargs.get("plot_waveform") not in (
            None,
            False,
        ):
            raise ValueError("Native DG modal ports do not implement plot_waveform=True")


def _modal_waveform(excitation, band, dt, iterations, waveforms, modes):
    if excitation is None:
        return None
    p = excitation.kwargs
    if p["mode"] not in modes:
        raise ValueError("Native DG waveguide excitation requires a mode included at the port")
    if "amplitude" in p and "power" in p:
        raise ValueError("EigenmodeExcitation accepts amplitude or power")
    power = float(p.get("power", 1))
    if not np.isfinite(power) or power <= 0:
        raise ValueError("EigenmodeExcitation power must be positive")
    amplitude = float(p.get("amplitude", np.sqrt(power)))
    phase, delay = np.deg2rad(float(p.get("phase_deg", 0))), float(p.get("delay_s", 0))
    if not np.isfinite([amplitude, phase, delay]).all() or amplitude == 0:
        raise ValueError("Invalid eigenmode excitation amplitude, phase or delay")
    name = p.get("waveform", "auto")
    if isinstance(name, str) and name.lower() == "auto":
        waveform = EigenmodeBandpassWaveform(
            band_id=band.id,
            fmin=band.fmin,
            fmax=band.fmax,
            amplitude=1.0,
            dt=dt,
            sample_count=iterations,
            spectral_threshold=band.spectral_threshold,
            transition=band.transition,
        )
    else:
        if name not in waveforms:
            raise ValueError(f"Unknown DG eigenmode drive waveform {name!r}")
        waveform = waveforms[name]
        band.resolve_spectrum(
            SimpleNamespace(dt=dt, iterations=iterations), waveform, generated_waveform=False
        )
    time = np.arange(iterations) * dt
    samples = np.array([waveform.calculate_value(t, dt) for t in time], dtype=float)
    if phase:
        samples = (hilbert(samples) * np.exp(1j * phase)).real
    samples *= amplitude
    return lambda t: np.interp(t - delay, time, samples, left=0.0, right=0.0)


def _gap(op, obj, axis):
    from .geometry import control_points, mass_matrices, reference_points

    point = np.asarray(obj.point, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("DG lumped terminal needs a finite 3D position")
    cells = np.arange(op.physical_count)
    if obj.gap is not None:
        cells = cells[op.volume_names[cells] == obj.gap]
    hull = control_points(op, cells)
    tol = 1e-8 * np.ptp(hull, axis=1)
    candidates = cells[
        np.all((point >= hull.min(axis=1) - tol) & (point <= hull.max(axis=1) + tol), axis=1)
    ]
    bary = reference_points(op, candidates, point)
    inside = np.all(bary >= -1e-8, axis=1)
    if obj.gap is None:
        # The input gives one point. Choose the element whose interior most
        # strongly contains it (at a tie the Gmsh element index breaks ties).
        if not inside.any():
            raise ValueError("DG lumped terminal p1 is outside the mesh")
        k = candidates[inside][[np.argmax(bary[inside].min(axis=1))]]
    else:
        k = cells
        if not inside.any():
            raise ValueError(f"DG lumped terminal point must lie in physical volume {obj.gap!r}")
    geometry = getattr(op, "geometry_nodes", None)
    length = np.ptp((op.xyz if geometry is None else geometry)[k, :, axis])
    return k, length, mass_matrices(op, k).sum(axis=1)


def _terminal_rows(op, obj):
    if obj.polarisation.lower() not in ("x", "y", "z"):
        raise ValueError("DG terminal polarisation must be x, y or z")
    axis = "xyz".index(obj.polarisation.lower())
    k, length, integrals = _gap(op, obj, axis)
    volume = integrals.sum()
    ids = 6 * (k[:, None] * op.n + np.arange(op.n)) + axis
    # V = -L <E_axis>. The reciprocal current lift does work V * I into the mesh.
    measure = -length / volume * integrals
    inverse = op.bulk.inverse_mass(k)[:, axis] if op.bulk else op.medium[k, 0]
    response = -length / volume * np.broadcast_to(inverse[:, None], ids.shape)
    return (
        k,
        length,
        _row(ids, measure, op.size),
        _row(ids, response, op.size),
        np.sum(measure * response),
    )


class _Lumped:
    def __init__(
        self,
        obj,
        number,
        op,
        backend,
        state,
        rhs,
        dt,
        iterations,
        waveforms,
        integration_dt,
        verlet,
    ):
        self.obj = obj
        self.tl = type(obj).__name__ == "TransmissionLine"
        self.name = f"tls/tl{number}" if self.tl else f"ports/{obj.id or 'port'+str(number)}"
        self.R = float(obj.resistance)
        self.ref = getattr(obj, "reference_impedance", None)
        if self.R < 0 or not np.isfinite(self.R) or (self.tl and self.R <= 0):
            raise ValueError(
                "DG terminal requires positive resistance, or zero for hard VoltageSource"
            )
        if self.ref is not None and (self.R != 0 or not np.isfinite(self.ref) or self.ref <= 0):
            raise ValueError(
                "reference_impedance requires a hard voltage source and a positive value"
            )
        self.ref = self.R or self.ref or 50.0
        self.elements, self.length, V, lift, self.beta = _terminal_rows(op, obj)
        self.voltage_row, self.lift = V, lift
        self.projection = _Projection(backend, state, [V], iterations)
        if obj.waveform_id not in waveforms:
            raise ValueError(f"Unknown DG terminal drive waveform {obj.waveform_id!r}")
        self.drive = waveforms[obj.waveform_id]
        if (obj.start is None) != (obj.stop is None):
            raise ValueError("DG terminal start and stop must be supplied together")
        self.start = 0 if obj.start is None else float(obj.start)
        self.stop = np.inf if obj.stop is None else float(obj.stop)
        if (
            not np.isfinite(self.start)
            or self.start < 0
            or self.stop <= self.start
            or (obj.stop is not None and not np.isfinite(self.stop))
        ):
            raise ValueError("Invalid DG terminal drive interval")
        self.dt = dt
        self.integration_dt = integration_dt
        self.pending_sample = None
        self.last_current_sample = -1
        self.drive_derivatives = np.zeros(iterations)
        self.limit = getattr(obj, "spectrum_limit", 10.0)
        self.op = op
        if self.R:
            if not verlet and self.beta * integration_dt / self.R > 2.7:
                raise ValueError(
                    "The DG terminal RC time scale is shorter than this RK step; enlarge the gap or reduce Courant"
                )
            self.observe = self.projection.project
            self.add = _lift(backend, rhs, lift, self.projection.values, 1 / self.R)
        else:
            self.free = _Projection(backend, rhs, [V], iterations)
            self.add = _lift(backend, rhs, lift, self.free.values, 1 / self.beta)
            self.constrain = _lift(backend, state, lift, self.projection.values, 1 / self.beta)
            self.impose(0)

    def impose(self, time):
        if self.start <= time <= self.stop:
            self.projection.project()
            self.constrain(self.voltage(time) / self.beta)

    def voltage(self, t):
        return (
            self.drive.calculate_value(t - self.start, self.integration_dt)
            if self.start <= t <= self.stop
            else 0.0
        )

    def sample(self, index, time):
        if self.R == 0:
            self.impose(time)
        self.projection.sample(index)
        if self.R == 0:
            self.pending_sample = (index, time)

    def stage_drive(self, t):
        return (2 if self.tl else 1) * self.voltage(t) / self.R

    def interval_drive(self, t, dt):
        offset = np.sqrt(3.0) / 6
        mean = 0.5 * (self.voltage(t + (0.5 - offset)*dt) + self.voltage(t + (0.5 + offset)*dt))
        return (2 if self.tl else 1) * mean / self.R

    def stage(self, t):
        if self.R:
            self.observe()
            # A matched semi-infinite line with specified incident voltage
            # delivers I=(2 V_inc−V)/Z0 at its device reference plane.
            self.add(self.stage_drive(t))
        else:
            self.free.project()
            driven = self.start <= t <= self.stop
            d = self.integration_dt * 0.001
            if driven:
                d = min(d, (self.stop - self.start) / 4)
                if t - d < self.start:
                    derivative = (
                        -3 * self.voltage(t) + 4 * self.voltage(t + d) - self.voltage(t + 2 * d)
                    ) / (2 * d)
                elif t + d > self.stop:
                    derivative = (
                        3 * self.voltage(t) - 4 * self.voltage(t - d) + self.voltage(t - 2 * d)
                    ) / (2 * d)
                else:
                    derivative = (self.voltage(t + d) - self.voltage(t - d)) / (2 * d)
                self.add(derivative / self.beta)
            if self.pending_sample is not None:
                index, sample_time = self.pending_sample
                if abs(sample_time - t) <= self.integration_dt * 1e-6:
                    self.free.save(index)
                    self.drive_derivatives[index] = derivative if driven else np.nan
                    self.last_current_sample = index
                self.pending_sample = None

    def terminal_current(self, generator, voltage):
        return ((2 if self.tl else 1) * generator - voltage) / self.R

    def constraint_current(self, start, stop):
        derivative = self.drive_derivatives[start:stop]
        free = self.free.read(start, stop)[0]
        return np.where(np.isnan(derivative), 0, (derivative - free) / self.beta)

    def write(self, h5, times):
        group = h5.create_group(self.name)
        v = self.projection.read(stop=len(times))[0]
        generator = np.array([self.voltage(t) for t in times])
        group.attrs.update(
            Position=self.obj.point,
            Polarisation=self.obj.polarisation,
            Resistance=self.R,
            GapLength=self.length,
            GapVolumeGroup=self.obj.gap or "",
            SourceType=type(self.obj).__name__,
            TimeSampleOffset=0.0,
        )
        group["time"], group["Vtotal"], group["Vgenerator"] = times, v, generator
        group.attrs["ReferenceImpedance"] = self.ref
        if self.R:
            current = self.terminal_current(generator, v)
        else:
            # The constraint force (I) enforces the prescribed dV/dt. An
            # endpoint without a subsequent RK RHS evaluation has no current.
            count = self.last_current_sample + 1
            if not count:
                return
            current = self.constraint_current(0, count)
            group["time_current"] = times[:count]
            times, v, generator = times[:count], v[:count], generator[:count]
        if (
            not np.isfinite(v).all()
            or not np.isfinite(current).all()
            or not np.isfinite(generator).all()
        ):
            raise FloatingPointError(f"Nonfinite DGTD port trace at {self.name!r}")
        group["Itotal"] = current
        if self.tl:
            group["Vinc"], group["Iinc"] = generator, generator / self.R
        freq = np.fft.rfftfreq(len(times), self.dt)
        V, I = np.fft.rfft(v) * self.dt, np.fft.rfft(current) * self.dt
        a, b = _frequency_waves(V, I, self.ref)
        peak = np.max(np.abs(a), initial=0)
        source_valid = (
            np.isfinite(b)
            & np.isfinite(a)
            & (peak > 0)
            & (np.abs(a) >= peak * 10 ** (DEFAULT_INCIDENT_FLOOR_DB / 20))
        )
        group.attrs["IncidentFloorDB"] = DEFAULT_INCIDENT_FLOOR_DB
        resolution = self.op.bulk.wavelength_resolution(self.op, freq)
        mesh_valid = resolution >= (10.0 if self.limit == "nyquist" else self.limit)
        valid = mesh_valid & source_valid
        s11 = _divide(b, a, valid)
        zin = _divide(V, I, np.abs(I) > 0)
        yin = _divide(I, V, np.abs(V) > 0)
        for key, value in dict(
            frequency=freq,
            S11=s11,
            valid_S11=valid,
            Zin=zin,
            Yin=yin,
            source_valid=source_valid,
            mesh_valid=mesh_valid,
            polynomial_intervals_per_wavelength=resolution,
            Vtotal_spectrum=V,
            Itotal_spectrum=I,
            Vincident_spectrum=(V + self.ref * I) / 2,
            Vreflected_spectrum=(V - self.ref * I) / 2,
        ).items():
            group[key] = value
        if not self.tl:
            with np.errstate(divide="ignore", invalid="ignore"):
                inc_db = 20 * np.log10(np.abs(a) / peak) if peak else np.full(freq.shape, -np.inf)
                vpeak = np.max(np.abs(v))
                tail = (
                    20 * np.log10(np.max(np.abs(v[-max(1, len(v) // 20) :])) / vpeak)
                    if vpeak
                    else -np.inf
                )
            self.obj._monitor = SimpleNamespace(
                result=VoltageSourcePortResult(
                    time=times,
                    total_voltage=v,
                    generator_voltage=generator,
                    frequency=freq,
                    incident_spectrum=(V + self.ref * I) / 2,
                    reflected_source_spectrum=(V - self.ref * I) / 2,
                    total_spectrum=V,
                    gap_correction=np.zeros_like(V),
                    s11_source=s11,
                    zin_source=zin,
                    s11=s11,
                    valid_s11=valid,
                    zin=zin,
                    yin=yin,
                    source_valid=source_valid,
                    mesh_valid=mesh_valid,
                    gap_correction_valid=np.ones(freq.shape, bool),
                    valid_zin=valid & np.isfinite(zin),
                    valid_yin=valid & np.isfinite(yin),
                    incident_relative_db=inc_db,
                    cells_per_minimum_wavelength=resolution,
                    tail_relative_db=tail,
                )
            )


class NativePorts:
    """Bind existing gprMax user objects to one physical DG region."""

    def __init__(
        self,
        scene,
        op,
        backend,
        state,
        rhs,
        dt,
        iterations,
        waveforms,
        *,
        integration_dt=None,
        network_models=None,
        verlet=False,
    ):
        objects = getattr(scene, "children", scene)
        validate_modal_options(objects)
        by_type = {}
        for obj in objects:
            by_type.setdefault(type(obj).__name__, []).append(obj)
        self.modal, self.lumped = [], []
        self.dt, self.iterations = dt, iterations
        integration_dt = dt if integration_dt is None else integration_dt
        if by_type.get("EigenmodePort") or by_type.get("EigenmodeExcitation"):
            if len(by_type.get("EigenmodeBand", [])) != 1:
                raise ValueError("Native DG eigenmode ports require one EigenmodeBand")
            band = _band(by_type["EigenmodeBand"][0], dt)
            drives = {int(s.kwargs["port"]): s for s in by_type.get("EigenmodeExcitation", [])}
            if len(drives) != len(by_type.get("EigenmodeExcitation", [])):
                raise ValueError("Duplicate DG waveguide excitation")
            names = {s.kwargs.get("waveform", "auto") for s in drives.values()}
            if len(names) > 1:
                raise ValueError("Simultaneous DG eigenmode excitations must use one base waveform")
            from .vector_port import VectorPort

            numbers = set()
            for obj in by_type.get("EigenmodePort", []):
                number = int(obj.kwargs["port"])
                if number in numbers or number <= 0:
                    raise ValueError("DG eigenmode port numbers must be unique and positive")
                numbers.add(number)
                self.modal.append(
                    VectorPort(
                        obj,
                        drives.pop(number, None),
                        band,
                        op,
                        backend,
                        state,
                        rhs,
                        dt,
                        iterations,
                        waveforms,
                    )
                )
            if drives:
                raise ValueError(f"Unknown excited DG eigenmode ports {sorted(drives)}")
        for name in ("VoltageSource", "TransmissionLine"):
            used = set()
            for number, obj in enumerate(by_type.get(name, []), 1):
                if name == "VoltageSource":
                    if obj.id is not None:
                        validate_identifier("voltage-source port ID", obj.id)
                    else:
                        number = 1
                        while f"port{number}" in used:
                            number += 1
                    identifier = obj.id or f"port{number}"
                    if identifier in used:
                        raise ValueError(f"Duplicate DG voltage-source port ID {identifier!r}")
                    used.add(identifier)
                term = _Lumped(
                    obj,
                    number,
                    op,
                    backend,
                    state,
                    rhs,
                    dt,
                    iterations,
                    waveforms,
                    integration_dt,
                    verlet,
                )
                self.lumped.append(term)
        from .native_networks import bind_networks

        self.networks = bind_networks(
            by_type,
            op,
            backend,
            state,
            rhs,
            waveforms,
            dt,
            iterations,
            integration_dt,
            network_models,
            verlet=verlet,
        )
        voltage_ids = {p.name.split("/")[-1] for p in self.lumped if not p.tl}
        if any(p.output and p.obj.ID in voltage_ids for p in self.networks):
            raise ValueError("DG voltage and network port outputs require distinct IDs")
        self.all = self.modal + self.lumped + self.networks
        from .plane_wave import PLANE_WAVES

        self.additional_drive = bool(
            self.lumped
            or any(p.drive_id for p in self.networks)
            or any(isinstance(o, PLANE_WAVES) for o in objects)
        )
        layers = [p.pml for p in self.modal]
        self.backing_nodes = (
            np.concatenate([q.node_ids for q in layers]) if layers else np.empty(0, int)
        )
        if len(np.unique(self.backing_nodes)) != len(self.backing_nodes):
            raise ValueError("Port backing layers overlap")
        for layer in layers:
            if integration_dt > layer.dt_limit * (1 + 8 * np.finfo(float).eps):
                raise ValueError(
                    f"DGTD port backing requires a step <= {layer.dt_limit:g} s, "
                    f"received {integration_dt:g} s. Reduce DGTDSolver(courant=...) "
                    "or increase the backing PML thickness."
                )
        self.backing_stages = [] if verlet else [q.bind(backend, state, rhs) for q in layers]
        self.hard = [port for port in self.lumped if port.R == 0]
        self.needs_rate = bool(self.hard) or any(port.output for port in self.networks)
        backing_elements = np.unique(self.backing_nodes // op.n)
        for terminal in self.lumped + self.networks:
            if np.intersect1d(terminal.elements, backing_elements).size:
                raise ValueError("DG terminal gap overlaps an eigenmode port backing PML")
            if any(np.intersect1d(terminal.elements, mode.elements).size for mode in self.modal):
                raise ValueError(
                    "DG terminal gap overlaps an eigenmode port measurement or launch plane"
                )
        for port in self.hard + self.networks:
            for other in self.lumped + self.networks:
                if (
                    other is not port
                    and port.obj.polarisation.lower() == other.obj.polarisation.lower()
                    and np.intersect1d(port.elements, other.elements).size
                ):
                    raise ValueError(
                        "A DG network or hard voltage constraint requires its own gap and polarization"
                    )

    def assert_outside_pml(self, op, node_ids):
        """Validate domain/port separation and return the nodes of both absorbers."""
        node_ids = np.asarray(node_ids, dtype=int)
        if len(node_ids):
            pml_elements = np.unique(node_ids // op.n)
            if np.intersect1d(self.backing_nodes // op.n, pml_elements).size:
                raise ValueError("Domain and port backing PML overlap")
            for port in self.all:
                if np.intersect1d(port.elements, pml_elements).size:
                    raise ValueError("The DG port elements overlap the native PML")
        return np.union1d(self.backing_nodes, node_ids)

    @property
    def has_port_source(self):
        return bool(
            self.lumped
            or any(p.drive_id for p in self.networks)
            or any(p.waveform is not None for p in self.modal)
        )

    def pre_stage(self, time):
        for port in self.hard:
            port.impose(time)

    def stage(self, time, a=0.0, b=0.0, dt=0.0):
        for port in self.modal + self.lumped:
            port.stage(time)
        for port in self.networks:
            port.stage(time, a, b, dt)

    def assign_fast_elements(self, op, plan):
        """Keep terminals and all modal feeds on the fine clock across study cases."""
        from .native_pml import AB_DAMPING_LIMIT

        for port in self.modal:
            plan.strides[port.elements] = 1
            # Only the driven port adds its launch sheet to port.elements.
            # Pin every backing so moving the drive leaves the tiers unchanged.
            plan.strides[port.backing_elements] = 1
            if plan.dt > AB_DAMPING_LIMIT * port.pml.dt_limit * (1 + 8 * np.finfo(float).eps):
                raise ValueError("DGTD port backing exceeds the AB3 damping limit")
        for port in self.networks:
            plan.strides[port.elements] = 1
        for port in self.lumped:
            plan.strides[port.elements] = 1
            if port.R and port.beta * plan.dt / port.R >= 6 / 11:
                raise ValueError("The terminal RC response needs a smaller DGTD AB3 Courant factor")

    def bind_interval_fields(self, backend, mean):
        """Bind terminal feedback to the AB predictor's mean over this interval."""
        for port in self.lumped:
            if port.R:
                port.observe_mean = backend.matrix(port.voltage_row, mean, port.projection.values)

    def interval(self, time, dt):
        """Mean source over a fine interval aligned to the output clock."""
        # The sheet signal is linear between output samples. An AB interval
        # spans either one sample spacing or half of one, so its mean is exact.
        for port in self.modal:
            port.stage(time + 0.5 * dt)
        for port in self.networks:
            port.interval(time, dt)
        if not self.lumped:
            return
        for port in self.lumped:
            if not port.R:
                continue  # The hard voltage is imposed on the endpoint.
            port.observe_mean()
            port.add(port.interval_drive(time, dt))

    def sample(self, index, time):
        for port in self.modal:
            port.projection.sample(index)
        for port in self.lumped + self.networks:
            port.sample(index, time)

    def write_hdf5(self, h5, count=None):
        times = self.dt * np.arange(self.iterations if count is None else count)
        for port in self.lumped + self.networks:
            port.write(h5, times)
        spectra = {p.number: p.spectra(self.dt, count) for p in self.modal}
        driven = [p for p in self.modal if p.waveform is not None]
        for port in self.modal:
            v, i, a, b, physical, impedance = spectra[port.number]
            power = port.power_valid
            indices = port.indices
            g = h5.create_group(f"eigenmode_ports/port{port.number}")
            g.attrs.update(
                Direction=port.direction,
                Normal=port.normal,
                ModeIndices=indices,
                IsSource=port in driven,
                Mode=port.mode_name,
                P1=port.corners[0],
                P2=port.corners[1],
                BandMinHz=port.band.fmin,
                BandMaxHz=port.band.fmax,
                SpectralThreshold=port.band.spectral_threshold,
                IncidentFloorDB=INCIDENT_FLOOR_DB,
            )
            g["beta_rad_per_m"] = port.beta
            g["tracking_overlap"] = port.overlap
            g["tracking_frequency"] = port.tracking_frequencies
            if np.any(np.isfinite(port.line_impedance)):
                g["line_impedance"] = port.line_impedance
            g.attrs.update(
                Tracking="auto",
                Normalization="reciprocal traveling-wave coefficients",
            )
            if port in driven:
                drive = port.drive_parameters
                amplitude = float(drive.get("amplitude", np.sqrt(drive.get("power", 1.0))))
                g.attrs.update(
                    ExcitationMode=drive["mode"],
                    ExcitationModes=[drive["mode"]],
                    DriveAmplitudes=[amplitude],
                    DrivePowers=[amplitude**2],
                    DrivePhasesDegrees=[drive.get("phase_deg", 0.0)],
                    DriveDelays=[drive.get("delay_s", 0.0)],
                    DriveWaveformIDs=[drive.get("waveform", "auto")],
                )
            g.attrs["Termination"] = "Cartesian PML backing"
            if port.virtual_guide is not None:
                guide = port.virtual_guide
                g.attrs.update(
                    Termination="VirtualWaveguide",
                    AxialSpacing_m=guide.spacing,
                    LengthCells=guide.length,
                    PMLCells=guide.pml,
                    SourceClearanceCells=guide.clearance,
                )
            g.attrs["PMLThickness_m"] = port.pml.thickness.max()
            g.attrs["LaunchOffset_m"] = port.launch_offset
            port.write_diagnostics(g)
            g["electric_coefficient_spectrum"], g["magnetic_coefficient_spectrum"] = v, i
            for key, values in dict(
                frequency=port.band.dft_frequencies,
                mode_impedance=impedance,
                incident=a,
                outgoing=b,
                coefficient_valid=physical,
                power_wave_valid=power,
            ).items():
                g[key] = values
            g["incident_valid"] = np.array(
                [_incident_ratio_valid(*vals) for vals in zip(a, physical, power)]
            )
            single_drive = len(driven) == 1 and not self.additional_drive
            reference = driven[0] if single_drive else port if port in driven else None
            if reference is None:
                continue
            _, _, incident, _, propagation, _ = spectra[reference.number]
            source_mode = reference.driven_index
            row = reference.indices.index(source_mode)
            incident, propagation = incident[row], propagation[row]
            ref_power = reference.power_valid[row]
            valid = physical & _incident_ratio_valid(incident, propagation, ref_power)
            S = _divide(b, incident, valid)
            power_valid = valid & power & ref_power
            if single_drive:
                g["S"], g["power_wave_valid_S"], g["coefficient_valid_S"] = S, power_valid, valid
                if len(indices) == 1:
                    key = f"S{port.number}{reference.number}"
                    g[key], g[f"valid_{key}"] = S[0], valid[0]
            elif port in driven:
                g["active_S"], g["power_wave_valid_active_S"], g["coefficient_valid_active_S"] = (
                    S,
                    power_valid,
                    valid,
                )
