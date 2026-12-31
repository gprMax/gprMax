"""Power-conjugate DG terminals and modal ports.

DG uses collocated E/H at integer times. The vector port projects these fields
onto the numerical modes of its meshed aperture.
"""

from types import SimpleNamespace

import numpy as np
from scipy import sparse

from gprMax.eigenmode_config import EigenmodeBandSpec, mode_indices
from gprMax.ntff.conventions import engineering_dft
from gprMax.ntff.interface import validate_identifier
from gprMax.ports import VoltageSourcePortResult

from .drive_sampling import gated_value, stage_value
from .modal_drives import group_drives, study_band
from .modal_results import write_modal_results
from .study import scaled_waveform
from .terminal import terminal_correction, terminal_metadata, terminal_rows as _terminal_rows, validate_support
from .terminal_spectrum import terminal_spectrum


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
            "mixed_port_lift" if hasattr(rhs, "gpudata") and rhs.dtype == np.float32
            else "native_port_lift",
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


def validate_modal_options(objects, field_order=4):
    """Check options even when a geometry-only run stops before constructing a backend."""
    from .port_symmetry import symmetry_order
    from .vector_modes import port_order
    from .virtual_guide import configurations

    configurations(objects)
    for obj in objects:
        if type(obj).__name__ == "EigenmodePort":
            p = obj.kwargs
            mode_indices(p["modes"])
            port_order(p.get("element_order", "auto"), field_order)
            order = symmetry_order(p.get("symmetry", "auto"))
            if p.get("mode_polarizations") is not None and order is not None and order < 3:
                raise ValueError(
                    "DGTD mode_polarizations requires automatic symmetry detection or "
                    "a Cnv or Cn aperture with n >= 3"
                )
            if p.get("tracking", "auto") != "auto" or p.get("verification", "fast") not in ("fast", "full"):
                raise ValueError("DG vector ports require automatic FEM tracking and fast or full verification")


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
        *,
        rows=None,
        layout=None,
    ):
        self.obj = obj
        self.frill = None
        self.tl = type(obj).__name__ in ("TransmissionLine", "MagneticFrillSource")
        if type(obj).__name__ == "MagneticFrillSource":
            from .frill import aperture

            if verlet:
                raise ValueError("A magnetic frill needs standalone 3D DGTD RK4 or AB3")
            self.frill = aperture(op, obj)
            rows = self.frill.rows
            self.name = f"frills/frill{number}"
            self.R = float(obj.zcoax)
        else:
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
        self.geometry = (
            {"Position": obj.point} if self.frill is not None else terminal_metadata(op, obj)
        )
        self.elements, self.length, V, lift, self.beta = rows or _terminal_rows(op, obj)
        if layout is not None:
            V, lift = layout.row(V), layout.row(lift, lift=True)
        self.voltage_row, self.lift = V, lift
        if obj.waveform_id not in waveforms:
            raise ValueError(f"Unknown DG terminal drive waveform {obj.waveform_id!r}")
        self.drive = scaled_waveform(obj, waveforms[obj.waveform_id])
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
        # Record the applied generator separately from the instantaneous history.
        # A planar terminal has two resistive half-steps per Maxwell step.
        self.applied = None
        self.applied_dt = integration_dt / 2 if hasattr(op, "components") else integration_dt
        if self.R and obj.start is not None:
            self.applied_ticks = round(dt / self.applied_dt)
            self.applied = np.zeros(self.applied_ticks * (iterations - 1))
            self._drive_residual = 0.0
        self.pending_sample = None
        self.last_current_sample = -1
        self.drive_derivatives = np.zeros(iterations)
        self.study_samples = iterations if hasattr(obj, "_dgtd_scale") and not self.tl else None
        self.limit = getattr(obj, "spectrum_limit", 10.0)
        self.op = op
        self.correction = None if rows is not None else terminal_correction(op, obj)
        if self.correction:
            return  # NetworkGap owns the combined pole states, projection and histories.
        self.projection = _Projection(backend, state, [V], iterations)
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

    def voltage(self, t, interval=None, *, step=None):
        return stage_value(
            self.drive, self.start, self.stop, self.integration_dt, t, interval, step=step
        )

    def sample(self, index, time):
        if self.R == 0:
            self.impose(time)
        self.projection.sample(index)
        if self.R == 0:
            self.pending_sample = (index, time)

    def _record_drive(self, time, value, a=0.0, b=1.0):
        """Combine applied RK stages with the same low-storage weights as the fields."""
        index = round(time / self.applied_dt)
        if not 0 <= index < len(self.applied):
            return  # A coupled host can advance past the last recorded voltage.
        if not a:
            self.applied[index] = self._drive_residual = 0.0
        self._drive_residual = a * self._drive_residual + value
        self.applied[index] += b * self._drive_residual

    def stage_drive(self, t, interval=None, a=0.0, b=0.0):
        voltage = self.voltage(t, interval)
        if self.applied is not None and interval is not None and b:
            self._record_drive(interval, voltage, a, b)
        return (2 if self.tl else 1) * voltage / self.R

    def midpoint_voltage(self, time, step):
        start = time - step / 2
        value = self.voltage(time, start, step=step)
        if self.applied is not None:
            self._record_drive(start, value)
        return value

    def interval_drive(self, t, dt):
        mean = gated_value(self.drive, self.start, self.stop, self.integration_dt, t, dt)
        if self.applied is not None:
            self._record_drive(t, mean)
        return (2 if self.tl else 1) * mean / self.R

    def voltage_rate(self, t):
        """Prescribed voltage slope for a hard RK constraint."""
        if not self.start <= t <= self.stop:
            return 0.0
        d = min(self.integration_dt * 0.001, (self.stop - self.start) / 4)
        if t - d < self.start:
            return (-3 * self.voltage(t) + 4 * self.voltage(t + d) - self.voltage(t + 2 * d)) / (2 * d)
        if t + d > self.stop:
            return (3 * self.voltage(t) - 4 * self.voltage(t - d) + self.voltage(t - 2 * d)) / (2 * d)
        return (self.voltage(t + d) - self.voltage(t - d)) / (2 * d)

    def stage(self, t, *, constraint=None, interval=None, a=0.0, b=0.0):
        if self.R:
            self.observe()
            # A matched semi-infinite line with specified incident voltage
            # delivers I=(2 V_inc−V)/Z0 at its device reference plane.
            self.add(self.stage_drive(t, interval, a, b))
        else:
            project, add = constraint or (self.free.project, self.add)
            project()
            driven = self.start <= t <= self.stop
            if driven:
                derivative = self.voltage_rate(t)
                add(derivative / self.beta)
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

    def write(self, h5, times, *, measured_current=None):
        group = h5.create_group(self.name)
        generator = np.array([self.voltage(t) for t in times])
        if measured_current is None:
            v = self.projection.read(stop=len(times))[0]
        else:
            v = ((2 if self.tl else 1) * generator - self.R * measured_current).astype(measured_current.dtype)
        if self.frill is not None:
            v = 2 * generator - v
            group.attrs.update(
                Z0=self.R,
                InnerConductorRadius=self.frill.inner,
                OuterConductorRadius=self.frill.outer,
                CurrentTimeApproximation="instantaneous",
            )
        group.attrs.update(
            **self.geometry,
            Polarisation=self.obj.polarisation,
            Resistance=self.R,
            GapLength=self.length,
            GapVolumeGroup="" if "GapSheetGroup" in self.geometry else (getattr(self.obj, "gap", None) or ""),
            SourceType=type(self.obj).__name__,
            TimeSampleOffset=0.0,
        )
        group["time"], group["Vtotal"], group["Vgenerator"] = times, v, generator
        group.attrs["ReferenceImpedance"] = self.ref
        if measured_current is not None:
            current = measured_current
        elif self.R:
            current = self.terminal_current(generator, v)
        else:
            # The constraint force (I) enforces the prescribed dV/dt. An
            # endpoint without a subsequent RK RHS evaluation has no current.
            count = self.last_current_sample + 1
            if not count:
                return
            current = self.constraint_current(0, count)
            offset = getattr(self, "current_offset", 0.0)
            group["time_current"] = times[:count] + offset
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
        applied = None
        if self.applied is not None:
            applied = self.applied[:(len(times) - 1) * self.applied_ticks]
            if not np.isfinite(applied).all():
                raise FloatingPointError(f"Nonfinite DGTD applied voltage at {self.name!r}")
            trace = group.create_dataset("Vgenerator_applied", data=applied)
            trace.attrs.update(
                Units="V", SampleInterval=self.applied_dt, TimeSampleOffset=self.applied_dt / 2,
                WaveformID=self.obj.waveform_id, InputScale=getattr(self.obj, "_dgtd_scale", 1.0),
            )
        # Keep all PortStudy columns on the requested frequency bins when
        # individual transients meet the convergence criterion at different times.
        V, I, inc, ref, result, metadata = terminal_spectrum(
            self.op, v, current, self.dt, self.ref, self.limit, samples=self.study_samples,
            current_offset=getattr(self, "current_offset", 0.0),
            incident_voltage=(generator if self.tl else generator / 2) if self.R else None,
            driven=bool(np.any(generator if applied is None else applied)),
            applied_voltage=applied, applied_dt=self.applied_dt,
            matched=self.tl, frill=self.frill is not None,
        )
        group.attrs.update(**metadata)
        if self.tl:
            group["time_voltage"] = group["time"]
            group["time_current"] = group["time"]
        for key, value in dict(
            frequency=result["frequency"],
            S11=result["s11"],
            valid_S11=result["valid_s11"],
            Zin=result["zin"],
            Yin=result["yin"],
            valid_Zin=result["valid_zin"],
            valid_Yin=result["valid_yin"],
            source_valid=result["source_valid"],
            mesh_valid=result["mesh_valid"],
            incident_relative_dB=result["incident_relative_db"],
            polynomial_intervals_per_wavelength=result["cells_per_minimum_wavelength"],
            Vtotal_spectrum=V,
            Itotal_spectrum=I,
            Vincident_spectrum=inc,
            Vreflected_spectrum=ref,
        ).items():
            group[key] = value
        if not self.tl:
            self.obj._monitor = SimpleNamespace(
                output_id=self.name.split("/", 1)[1],
                reference_impedance=self.ref,
                gap_capacitance=0.0,
                result=VoltageSourcePortResult(
                    time=times,
                    total_voltage=v,
                    generator_voltage=generator,
                    incident_spectrum=inc,
                    reflected_source_spectrum=ref,
                    total_spectrum=V,
                    gap_correction=np.zeros_like(V),
                    s11_source=result["s11"],
                    zin_source=result["zin"],
                    **result,
                ),
            )


class NativePorts:
    """Bind existing gprMax user objects to one physical DG region."""

    def __init__(
        self,
        objects,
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
        layout=None,
        output_prefix=None,
    ):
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
            excitations = by_type.get("EigenmodeExcitation", ())
            drives = group_drives(excitations)
            study_band(band, excitations, drives, dt, iterations, waveforms)
            from .port_modes import port_context
            from .vector_port import VectorPort

            numbers = set()
            ports = by_type.get("EigenmodePort", [])
            requests = by_type.get("EigenmodeFieldOutput", ())
            with port_context(ports):
                for obj in ports:
                    number = int(obj.kwargs["port"])
                    if number in numbers or number <= 0:
                        raise ValueError("DG eigenmode port numbers must be unique and positive")
                    numbers.add(number)
                    self.modal.append(
                        VectorPort(
                            obj,
                            drives.pop(number, ()),
                            band,
                            op,
                            backend,
                            state,
                            rhs,
                            dt,
                            iterations,
                            waveforms,
                            export_fields=output_prefix is not None and (
                                obj.kwargs.get("plot_fields", False)
                                or any(not r.ports or number in r.ports for r in requests)
                            ),
                        )
                    )
            if drives:
                raise ValueError(f"Unknown excited DG eigenmode ports {sorted(drives)}")
        if output_prefix is not None:
            from .mode_output import export_port_fields

            prepared = {}
            for port in self.modal:
                if hasattr(port, "field_port"):
                    prepared[port.number] = port.field_port
                    del port.field_port
            export_port_fields(objects, op, dt, output_prefix, prepared=prepared)
        from .native_networks import NetworkGap, bind_networks

        line_ports = []
        for name in ("VoltageSource", "TransmissionLine", "MagneticFrillSource"):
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
                    layout=layout,
                )
                if term.correction:
                    line_ports.append(NetworkGap(
                        obj, term.R, obj, SimpleNamespace(reference_impedance=term.ref),
                        op, backend, state, rhs, waveforms, dt, iterations, integration_dt,
                        verlet=verlet, layout=layout, line=term,
                    ))
                else:
                    self.lumped.append(term)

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
            layout=layout,
        )
        voltage_ids = {p.name.split("/")[-1] for p in self.lumped if not p.tl}
        voltage_ids.update(p.port_id for p in line_ports if not p.line.tl)
        if any(p.output and p.obj.ID in voltage_ids for p in self.networks):
            raise ValueError("DG voltage and network port outputs require distinct IDs")
        self.networks.extend(line_ports)
        self.all = self.modal + self.lumped + self.networks
        from .radiation_sources import has_nonmodal_drive

        self.additional_drive = has_nonmodal_drive(objects, waveforms)
        layers = [p.pml for p in self.modal if len(p.pml.node_ids)]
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
        validate_support(
            op,
            [(p.obj, p.R == 0) for p in self.lumped if p.frill is None]
            + [(p.obj, True) for p in self.networks],
        )
        for port in self.hard + self.networks:
            for other in self.lumped:
                if (other.frill is not None and port.obj.polarisation == other.obj.polarisation
                        and np.intersect1d(port.elements, other.elements).size):
                    raise ValueError("DG network or hard voltage gap overlaps a frill aperture")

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
            or any(p.drives for p in self.modal)
        )

    def pre_stage(self, time):
        for port in self.hard:
            port.impose(time)

    def stage(self, time, a=0.0, b=0.0, dt=0.0, *, interval=None):
        for port in self.modal:
            port.stage(time)
        for port in self.lumped:
            port.stage(time, interval=interval, a=a, b=b)
        for port in self.networks:
            port.stage(time, a, b, dt, interval=interval)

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

    def write_hdf5(self, h5, count=None, *, output_prefix=None):
        times = self.dt * np.arange(self.iterations if count is None else count)
        for port in self.lumped + self.networks:
            port.write(h5, times)
        write_modal_results(h5, self.modal, self.dt, count, self.additional_drive, output_prefix)
