"""Radiation and finite-distance observers on paired tetrahedral faces."""

import warnings

import numpy as np

from gprMax.ntff.antenna import (
    directivity_from_intensity,
    radiation_intensity,
    spherical_quadrature,
)
from gprMax.ntff.conventions import engineering_dft, incident_power_reference
from gprMax.ntff.equivalent_currents import (
    EquivalentCurrentPhasors,
    evaluate_love_currents,
)
from gprMax.ntff.evaluator import project_cartesian_to_spherical, spherical_directions
from gprMax.ntff.frequency_domain import _window
from gprMax.ntff.interface import (
    CARTESIAN_OUTPUTS,
    EXTERIOR_OUTPUTS,
    FAR_METRICS,
    KSIRRadiationMetrics,
    OPEN_HUYGENS_SURFACE_WARNING,
    PORT_METRICS,
    SPHERICAL_OUTPUTS,
    _refine_radiation_maximum,
    validate_identifier,
    write_far_field_geometry,
    write_port_metrics,
    write_radiation_metrics,
)
from gprMax.ntff.layered import evaluate_layered_currents
from gprMax.user_objects.cmds_output import (
    KSIRAntennaPorts,
    KSIRFarField,
    KSIRFarFieldArray,
    KSIRFrequencyRx,
    KSIRFrequencyTransform,
    NTFFAntennaPorts,
    NTFFFarField,
    NTFFFarFieldArray,
    NTFFLayeredBackground,
    NTFFLayeredFrequencyTransform,
    NTFFLayeredTimeTransform,
    NTFFSurface,
    _ksir_outputs,
)

from . import flux_ntff, ksir, layered_ntff
from .antenna_power import port_metrics
from .radiation_sources import active_drives, check_antenna_drives, check_enclosure
from .geometry import control_points
from .saved_ntff import write_conventions
from .symmetry import Completion
from .time_ntff import compile_observers


def _radiation_metrics(quad, intensity):
    """Summarise the shared quadrature before refining the peak for each cut."""
    power = intensity @ quad.weights
    peak = np.argmax(intensity, axis=1)
    maximum = intensity[np.arange(len(power)), peak]
    directivity, dbi = directivity_from_intensity(maximum[:, None], power)
    valid = np.isfinite(power) & (power > 0)
    return KSIRRadiationMetrics(
        radiated_power=power,
        maximum_directivity=directivity[:, 0],
        maximum_directivity_dbi=dbi[:, 0],
        maximum_theta=np.where(valid, quad.theta[peak], np.nan),
        maximum_phi=np.where(valid, quad.phi[peak], np.nan),
        theta_order=quad.theta_order,
        phi_order=quad.phi_order,
        enclosure_radius=quad.enclosure_radius,
    )


def _cuda_surface_dft(indices, frequencies, *, field_dtype=np.float64):
    """Update a tile of frequencies per launch, using the CPU's complex weights."""
    import pycuda.gpuarray as ga
    from pycuda.compiler import SourceModule

    width = int(indices.size)
    if max(width, frequencies) > np.iinfo(np.int32).max:
        raise ValueError("DGTD surface DFT exceeds the CUDA index range")
    ids = ga.to_gpu(indices)
    total = ga.zeros((frequencies, width), np.complex128)
    # Pass the weights by value in kernel argument memory. Each block reads
    # one complex weight, with no synchronous copy or per-bin allocation.
    batch = 64
    module = SourceModule(
        """
        struct Weights { double2 values[BINS]; };
        __global__ void dgtd_surface_dft(const int *ids, const DG_FIELD *fields,
                                         double2 *total, int width, int first,
                                         const Weights weights) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= width) return;
            const size_t j = (size_t)(first + blockIdx.y) * width + i;
            const double v = fields[ids[i]];
            const double2 c = weights.values[blockIdx.y];
            double2 a = total[j];
            a.x += c.x * v;
            a.y += c.y * v;
            total[j] = a;
        }
        """,
        options=[
            f"-DBINS={batch}",
            "-DDG_FIELD=" + ("float" if field_dtype == np.float32 else "double"),
        ],
    )
    kernel = module.get_function("dgtd_surface_dft")
    kernel.prepare(f"PPPii{batch * np.dtype(np.complex128).itemsize}s")
    block = (256, 1, 1)
    blocks = (width + block[0] - 1) // block[0]

    def record(fields, coeff):
        for first in range(0, frequencies, batch):
            weights = coeff[first : first + batch]
            # The fixed-size byte argument pads the final partial tile.
            kernel.prepared_call(
                (blocks, len(weights)),
                block,
                ids.gpudata,
                fields.gpudata,
                total.gpudata,
                width,
                first,
                weights.tobytes(),
            )

    return total, record


class _SurfaceTrace:
    """Fitted trace geometry shared by time and frequency observers."""

    def __init__(self, op, surface, pml_nodes=(), *, derivative=False, medium=None, subgrid=False):
        self.subgrid = subgrid
        self.images = Completion(surface, getattr(op, "symmetry_planes", ()), medium)
        self.surface = surface = self.images.completed
        self.medium = medium
        self.omitted = surface.omit_faces
        if medium is not None or not surface.omit_faces:
            walls = op.scatterer_vertices
            if medium is not None and medium.termination is not None:
                ax = "xyz".index(medium.axis)
                walls = walls[walls[:, ax] != medium.termination.position]
            if np.any((walls <= surface.lower_bound) | (walls >= surface.upper_bound)):
                raise ValueError(
                    "A closed DGTD NTFF surface must strictly enclose all physical PEC, PMC and SIBC faces"
                )
        self.pairs = pairs = flux_ntff.FacePairs(op, self.images.physical)
        self.xyz, self.normals, self.area = pairs.xyz, pairs.normals, pairs.area
        self.rows = pairs.rows
        elements = np.unique(np.concatenate((pairs.inside, pairs.outside)))
        if np.intersect1d(elements, np.asarray(pml_nodes, dtype=int) // op.n).size:
            raise ValueError("DGTD NTFF traces overlap a domain or port backing PML element")
        media = op.medium[elements]
        bulk = getattr(op, "bulk", None)
        if bulk is not None and np.any(bulk.law_ids[pairs.inside] != bulk.law_ids[pairs.outside]):
            raise ValueError("Both traces of each DGTD NTFF face must have the same material")
        if medium is None:
            if bulk is not None and np.any(bulk.special[elements]):
                raise ValueError("DGTD NTFF traces require an isotropic nondispersive exterior")
            if np.any(media[:, 2:4]) or not np.all(media == media[0]):
                raise ValueError("DGTD NTFF surface must be in one lossless medium")
        if medium is not None or not surface.omit_faces:
            physical = control_points(op, slice(op.physical_count))
            tol = 1e-10 * max(np.subtract(surface.upper_bound, surface.lower_bound))
            outside = np.any(
                (physical < np.asarray(surface.lower_bound) - tol)
                | (physical > np.asarray(surface.upper_bound) + tol),
                axis=(1, 2),
            )
            if medium is not None:
                layered_ntff.check_trace(op, self, pairs, outside, physical)
            elif not np.all(op.medium[: op.physical_count][outside] == media[0]) or (
                bulk is not None and np.any(bulk.special[: op.physical_count][outside])
            ):
                raise ValueError(
                    "A closed homogeneous DGTD NTFF box must enclose all material contrasts"
                )
        self.speed = np.sqrt(media[0, 0] * media[0, 1])
        self.impedance = media[0, 4]
        self.origin = (
            (np.asarray(surface.lower_bound) + surface.upper_bound) / 2
            if surface.origin is None
            else np.asarray(surface.origin)
        )
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("DGTD NTFF origin must contain three finite coordinates")
        self.derivative = self.flux = None
        if derivative:
            if self.omitted:
                raise ValueError("DGTD KSIR requires a closed integration surface")
            nodes, self.basis, self.derivative = pairs.ksir_rule(op)
        else:
            nodes, self.basis = pairs.nodes, pairs.basis
            z, layers = pairs.impedance(op, medium)
            self.flux = flux_ntff.Flux.surface(pairs, z, layers, subgrid=subgrid)
            self.face_impedance = z[0, layers].real
        self.n = self.basis.shape[1]
        self.indices = (nodes[..., None] * 6 + np.arange(6)).ravel().astype(np.int32)
        self.images.geometry(self)


class _SurfaceDFT(_SurfaceTrace):
    def __init__(
        self, op, surface, transform, dt, steps, incident=(), pml_nodes=(), medium=None, *, subgrid=False
    ):
        self.ksir = type(transform) is KSIRFrequencyTransform
        super().__init__(op, surface, pml_nodes, derivative=self.ksir, medium=medium, subgrid=subgrid)
        self.receivers = []
        self.frequencies = np.asarray(transform.frequencies, dtype=float)
        f = self.frequencies
        if (
            f.ndim != 1
            or not f.size
            or not np.isfinite(f).all()
            or min(f) < 0
            or max(f) > 0.5 / dt
            or np.unique(f).size != f.size
        ):
            raise ValueError("DGTD NTFF frequencies must be unique and within the Nyquist band")
        check_enclosure(self.surface, (), planes=incident)
        enclosed = [i for i, wave in enumerate(incident) if getattr(wave, "active", True)]
        index = transform.plane_wave_index
        if index is not None and (
            not isinstance(index, (int, np.integer)) or index not in enclosed
        ):
            raise ValueError(
                "DGTD plane_wave_index must identify a TF/SF box enclosed by the NTFF surface"
            )
        if index is None and len(enclosed) == 1:
            index = enclosed[0]
        self.incident = incident[index] if index is not None and medium is None else None
        self.profiled = getattr(self.incident, "profile", None) is not None
        if self.profiled:
            # A valid exterior trace still defines a raw frequency transform.
            # A layered source has no single homogeneous reference wave.
            self.incident = None
        self.dt, self.window = dt, _window(transform.window, steps, np.float64)
        self.total = None
        self.kernel = None
        self.count = 0

    def record(self, fields, time):
        index = int(round(time / self.dt))
        # Accept samples at 0 ... (N-1)dt or dt ... Ndt, per caller.
        if self.total is None:
            self.offset = index
            if hasattr(fields, "bind_surface_dft"):
                from .metal_observations import SurfaceSpectrum

                self.total = SurfaceSpectrum(
                    fields.backend, self.indices, len(self.frequencies), flux=self.flux
                )
                self.kernel = self.total.record
            elif hasattr(fields, "gpudata"):
                from .cuda_observations import SurfaceSpectrum

                self.total = SurfaceSpectrum(
                    self.indices, len(self.frequencies), flux=self.flux, field_dtype=fields.dtype
                )
                self.kernel = self.total.record
            else:
                width = self.indices.size if self.ksir else len(self.flux.codes)
                self.total = np.zeros((len(self.frequencies), width), complex)
        coeff = (
            self.dt
            * self.window[index - self.offset]
            * np.exp(-2j * np.pi * self.frequencies * time)
        )
        self.count += 1
        if self.kernel is not None:
            self.kernel(fields, coeff)
        else:
            sampled = (
                np.asarray(fields).reshape(-1)[self.indices] if self.ksir else self.flux.sample(fields)
            )
            self.total += coeff[:, None] * sampled

    def currents(self):
        if self.total is None:
            raise ValueError("DGTD NTFF transform has no field samples")
        if not self.images.active and hasattr(self.total, "currents"):
            return self.total.currents(self)
        data = flux_ntff.cartesian(ksir.nodal_spectrum(self), self)
        return EquivalentCurrentPhasors(
            self.xyz,
            self.normals,
            self.area,
            np.ascontiguousarray(data[:, :, :3]),
            np.ascontiguousarray(data[:, :, 3:]),
        )


def _port_power(root, association, frequencies, *, floor_db=-40.0, op=None):
    """Return signed powers and the validity of the incident reference."""
    result = port_metrics(root, association, frequencies, op=op, floor_db=floor_db)
    return result.incident_power, result.accepted_power, result.realized_gain_valid


def _net_surface_power(monitor, first, second):
    """Net time-average spectral flux from E,H or J=n×H, M=−n×E.

    Only the real flux is common to both representations. Keep the temporary
    storage bounded to one frequency even for large saved surfaces.
    """
    return np.array([
        0.5 * np.einsum("q,qc,qc->", monitor.area, monitor.normals, np.cross(a, b.conj())).real
        for a, b in zip(first, second)
    ])


class NativeNTFF:
    """Collect equivalent-current far fields on the native DG time grid."""

    def __init__(
        self,
        op,
        children,
        dt,
        steps,
        incident=(),
        *,
        pml_nodes=(),
        waveforms=None,
        ports=None,
        other_sources=False,
        incident_floor_db=-40.0,
        nthreads=1,
        subgrid=False,
    ):
        self.nthreads = nthreads
        self.op = op

        def named(kind):
            result = {}
            for obj in children:
                if isinstance(obj, kind):
                    validate_identifier(kind.__name__, obj.ID)
                    if obj.ID in result:
                        raise ValueError(f"Duplicate {kind.__name__} ID {obj.ID}")
                    result[obj.ID] = obj
            return result

        drives = tuple(active_drives(children, waveforms))
        active_planes = sum(getattr(wave, "active", True) for wave in incident)
        self.single_source = active_planes == 1 and not drives and not other_sources
        surfaces, self.transforms = named(NTFFSurface), named(KSIRFrequencyTransform)
        backgrounds = named(NTFFLayeredBackground)
        time_transforms = named(NTFFLayeredTimeTransform)
        if time_transforms.keys() & self.transforms.keys():
            raise ValueError("Duplicate DGTD NTFF time and frequency transform ID")
        time_media = {}
        for key, transform in time_transforms.items():
            if transform.surface_id not in surfaces:
                raise ValueError(f"Unknown DGTD NTFF surface {transform.surface_id}")
            time_media[key] = layered_ntff.resolve(op, backgrounds, transform, time=True)
        self.monitors, self.requests = {}, {}
        for key, transform in self.transforms.items():
            if transform.surface_id not in surfaces:
                raise ValueError(f"Unknown DGTD NTFF surface {transform.surface_id}")
            medium = None
            if isinstance(transform, NTFFLayeredFrequencyTransform):
                medium = layered_ntff.resolve(op, backgrounds, transform)
            self.monitors[key] = _SurfaceDFT(
                op,
                surfaces[transform.surface_id],
                transform,
                dt,
                steps,
                incident,
                pml_nodes,
                medium,
                subgrid=subgrid,
            )
            self.requests[key] = {}
        self.associations = {}
        for obj in children:
            if isinstance(obj, KSIRFrequencyRx):
                monitor = self.monitors.get(obj.transform_id)
                if monitor is None or not monitor.ksir:
                    raise ValueError(
                        "DGTD KSIR frequency receivers require a KSIRFrequencyTransform"
                    )
                monitor.receivers.append(
                    ksir.Receiver.from_request(
                        obj, monitor.surface, monitor.origin, monitor.receivers
                    )
                )
            if type(obj) in (
                NTFFFarField,
                NTFFFarFieldArray,
                NTFFAntennaPorts,
                KSIRFarField,
                KSIRFarFieldArray,
                KSIRAntennaPorts,
            ):
                if obj.transform_id not in self.requests:
                    raise ValueError(f"Unknown DGTD NTFF transform {obj.transform_id}")
                is_ksir = type(obj) in (KSIRFarField, KSIRFarFieldArray, KSIRAntennaPorts)
                if self.monitors[obj.transform_id].ksir != is_ksir:
                    raise ValueError("DGTD far-field request and transform formulation differ")
                if isinstance(obj, KSIRAntennaPorts):
                    if obj.transform_id in self.associations:
                        raise ValueError("Duplicate antenna port association for DGTD NTFF")
                    self.associations[obj.transform_id] = obj
                else:
                    monitor = self.monitors[obj.transform_id]
                    requests = self.requests[obj.transform_id]
                    identifier = validate_identifier(
                        "DGTD NTFF far field", obj.ID or f"ff{len(requests) + 1}"
                    )
                    if identifier in requests:
                        raise ValueError(f"Duplicate DGTD NTFF far-field ID {identifier!r}")
                    outputs = _ksir_outputs(
                        (obj.outputs,) if isinstance(obj.outputs, str) else obj.outputs,
                        ("Etheta", "Ephi"),
                        CARTESIAN_OUTPUTS + SPHERICAL_OUTPUTS + FAR_METRICS,
                        "DGTD NTFF far field",
                    )
                    theta, phi = obj._angles(np.float64)
                    if monitor.medium is not None:
                        layered_ntff.check_observation(monitor, theta, phi, outputs)
                    if set(EXTERIOR_OUTPUTS).intersection(outputs) and (
                        monitor.medium is None or monitor.medium.termination is not None
                    ):
                        raise ValueError("Exterior metrics require two open layered half-spaces")
                    if "rcs" in outputs and monitor.images.active:
                        raise ValueError("DGTD RCS cannot use a symmetry-completed surface")
                    if "rcs" in outputs and monitor.profiled:
                        raise ValueError("RCS normalization requires lossless homogeneous illumination")
                    if "rcs" in outputs and (not self.single_source or monitor.incident is None):
                        raise ValueError(
                            "DGTD RCS requires exactly one enclosed TF/SF source and no other excitation"
                        )
                    requests[identifier] = theta, phi, outputs
        self.incident_floor_db = incident_floor_db
        warned = set()
        for key, monitor in self.monitors.items():
            check_enclosure(monitor.surface, drives, op=op)
            if monitor.omitted and monitor.surface.ID not in warned and (
                monitor.medium is None or monitor.medium.termination is None
            ):
                warnings.warn(OPEN_HUYGENS_SURFACE_WARNING, RuntimeWarning, stacklevel=2)
                warned.add(monitor.surface.ID)
            if any(set(outputs).intersection(PORT_METRICS) for _, _, outputs in self.requests[key].values()):
                if key not in self.associations:
                    raise ValueError("DGTD gain and efficiency require NTFFAntennaPorts")
                if self.transforms[key].window != "rectangular":
                    raise ValueError("DGTD antenna power normalization requires a rectangular DFT window")
                check_antenna_drives(
                    self.associations[key], monitor.frequencies, ports, drives,
                    external=other_sources or bool(active_planes),
                )

        def make_trace(surface, derivative, transform):
            medium = None if transform is None else time_media[transform.ID]
            trace = _SurfaceTrace(
                op, surface, pml_nodes, derivative=derivative, medium=medium, subgrid=subgrid
            )
            check_enclosure(trace.surface, drives, op=op, planes=incident)
            return trace

        self.time_monitors = compile_observers(children, surfaces, make_trace, dt, steps, nthreads)
        self.active = bool(self.monitors or self.time_monitors)

    def record(self, fields, t):
        for monitor in self.monitors.values():
            monitor.record(fields, t)
        for observer in self.time_monitors:
            observer.record(fields)

    def write(self, h5, selections=()):
        for observer in self.time_monitors:
            observer.write(h5)
        embedded = {}
        selected = {(s.transform_id, s.output_id): s.key for s in selections}
        for key, monitor in self.monitors.items():
            transform = self.transforms[key]
            group = h5.require_group(f"ntff/{transform.surface_id}/frequency/{key}")
            group["frequencies"] = monitor.frequencies
            group.attrs["window"] = transform.window
            sums = getattr(monitor.total, "sums", monitor.total)
            group.attrs.update(
                trace="centered_field_and_normal_derivative" if monitor.ksir else monitor.flux.trace,
                sampling_interval=monitor.dt,
                sampling_offset=monitor.offset * monitor.dt,
                sample_count=monitor.count,
                face_pairs=len(monitor.pairs.inside),
                accumulator_bytes=flux_ntff.accumulator_bytes(sums),
            )
            group.attrs["formulation"] = "ksir" if monitor.ksir else "equivalent_current"
            group.attrs["solver"] = "DGTD"
            write_conventions(group, monitor.origin, monitor.omitted)
            monitor.images.write(group)
            medium = monitor.medium
            if medium is None:
                group.attrs["wave_speed"] = monitor.speed
                group.attrs["impedance"] = monitor.impedance
            else:
                group.attrs["formulation"] = layered_ntff.FORMULATION
                layered_ntff.write_background(group, transform.background_id, medium)
            if hasattr(monitor.total, "validate"):
                monitor.total.validate()
            device_evaluate = getattr(monitor.total, "evaluate", None) if medium is None else None
            if monitor.images.active:
                device_evaluate = None
            if monitor.ksir:
                field, derivative, jump = ksir.trace_phasors(monitor, include_jump=True)
                traces = field, derivative
                group["normal_derivative_jump_rms"] = np.sqrt(
                    np.einsum("q,fqc->fc", monitor.area, abs(jump) ** 2) / monitor.area.sum()
                )
                group["normal_derivative_jump_rms"].attrs["components"] = np.asarray(
                    ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), "S2"
                )
                for receiver in monitor.receivers:
                    receiver.write_frequency(group, monitor, traces)
            elif device_evaluate is None or transform.save_surface_dft:
                currents = monitor.currents()
            incident_power = None
            if monitor.incident is not None:
                wave = monitor.incident
                reference = (wave.hi + wave.lo) / 2
                delay = (reference - wave.origin) @ wave.direction / wave.speed
                times = (np.arange(len(monitor.window)) + monitor.offset) * monitor.dt
                samples = wave.amplitude(times - delay)
                spectrum = engineering_dft(
                    samples,
                    monitor.frequencies,
                    monitor.dt,
                    window=monitor.window,
                    time_offset=times[0],
                )
                incident_power = np.abs(spectrum) ** 2
                peak, relative_db = incident_power_reference(
                    incident_power, samples, monitor.window, monitor.dt
                )
                floor = transform.rcs_incident_floor_db
                if floor is None:
                    floor = self.incident_floor_db
                valid = (relative_db >= floor) & self.single_source & (not monitor.images.active)
                group["incident_relative_power_db"] = relative_db
                group["rcs_valid"] = valid
                group.attrs["rcs_incident_floor_db"] = floor
                group.attrs["incident_peak_spectral_power"] = peak
                group["incident_electric"] = spectrum[:, None] * wave.electric
                group["incident_electric"].attrs["position"] = reference
            port_power = None
            net_power = None
            if transform.save_surface_dft:
                surface = group.create_group("surface_dft")
                surface["positions"] = monitor.xyz
                surface["normals"] = monitor.normals
                surface["area_weights"] = monitor.area
                if monitor.ksir:
                    surface["field"], surface["normal_derivative"] = traces
                    surface["normal_derivative_jump"] = jump
                    surface["normal_derivative_jump"].attrs["orientation"] = "inside_minus_outside"
                    surface.attrs["components"] = np.asarray(
                        ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), "S2"
                    )
                else:
                    surface["electric_current"] = currents.electric_current
                    surface["magnetic_current"] = currents.magnetic_current
                if medium is None and not monitor.omitted:
                    vectors = (
                        (field[..., :3], field[..., 3:]) if monitor.ksir
                        else (currents.electric_current, currents.magnetic_current)
                    )
                    net_power = _net_surface_power(monitor, *vectors)
                    group["net_surface_power"] = net_power
                    group["net_surface_power"].attrs.update(
                        units="W s^2", definition="0.5 Re integral n dot (E x conj(H)) dA"
                    )

            def evaluate(theta, phi):
                directions = spherical_directions(theta, phi, degrees=True)
                if medium is not None:
                    result = evaluate_layered_currents(
                        currents,
                        monitor.frequencies,
                        directions,
                        medium,
                        origin=monitor.origin,
                        nthreads=self.nthreads,
                    )
                    return directions, result.electric, result.magnetic, result.impedance
                if monitor.ksir:
                    electric, magnetic = ksir.far_fields(
                        monitor.xyz,
                        monitor.normals,
                        monitor.area,
                        monitor.frequencies,
                        directions,
                        traces,
                        monitor.origin,
                        monitor.speed,
                        self.nthreads,
                    )
                    return directions, electric, magnetic, monitor.impedance
                if device_evaluate is not None:
                    electric = device_evaluate(monitor, directions)
                else:
                    electric = evaluate_love_currents(
                        currents,
                        monitor.frequencies,
                        directions,
                        origin=monitor.origin,
                        wave_speed=monitor.speed,
                        impedance=monitor.impedance,
                        nthreads=self.nthreads,
                    )
                if not np.isfinite(electric).all():
                    raise FloatingPointError("Nonfinite DGTD far field")
                magnetic = np.cross(directions, electric) / monitor.impedance
                return directions, electric, magnetic, monitor.impedance

            power = None
            for ident, (theta, phi, outputs) in self.requests[key].items():
                directions, electric, magnetic, impedance = evaluate(theta, phi)
                fields = {}
                for label, values in (("E", electric), ("H", magnetic)):
                    spherical = project_cartesian_to_spherical(values, theta, phi, degrees=True)
                    for j, component in enumerate(("r", "theta", "phi")):
                        fields[label + component] = spherical[:, :, j]
                        fields[label + "xyz"[j]] = values[:, :, j]
                intensity = radiation_intensity(electric, theta, phi, impedance)
                fields["radiation_intensity"] = intensity
                if "rcs" in outputs:
                    fields["rcs"] = (
                        8
                        * np.pi
                        * monitor.impedance
                        * intensity
                        / np.where(valid, incident_power, np.nan)[:, None]
                    )
                far = group.create_group(f"far_field/{ident}")
                write_far_field_geometry(
                    far, theta, phi, directions, outputs, layered=medium is not None
                )
                if medium is not None:
                    far["observation_impedance"] = impedance
                    far["observation_material_index"] = np.where(
                        directions[:, "xyz".index(medium.axis)] > 0, 0, -1
                    )
                if "rcs" in outputs:
                    # Project incident E into each observation plane. Along E,
                    # the incident magnetic polarization fixes the cross axis.
                    pol = monitor.incident.electric
                    co = pol - (directions @ pol)[:, None] * directions
                    parallel = np.linalg.norm(co, axis=1) < 1e-12
                    co[parallel] = np.cross(
                        np.cross(monitor.incident.direction, pol), directions[parallel]
                    )
                    co /= np.linalg.norm(co, axis=1)[:, None]
                    cross = np.cross(directions, co)
                    factor = (4 * np.pi / np.where(valid, incident_power, np.nan))[:, None]
                    for label, basis in (("co", co), ("cross", cross)):
                        far["rcs_" + label] = (
                            factor * abs(np.einsum("fdc,dc->fd", electric, basis)) ** 2
                        )
                    far["rcs_valid"] = group["rcs_valid"]
                metrics = set(PORT_METRICS)
                selection = selected.get((key, ident))
                exterior = set(EXTERIOR_OUTPUTS).intersection(outputs)
                if (
                    selection is not None
                    or exterior
                    or (metrics | {"directivity", "directivity_dbi"}) & set(outputs)
                ):
                    if power is None:
                        radius = np.max(np.linalg.norm(monitor.xyz - monitor.origin, axis=1))
                        if medium is not None:
                            quad = layered_ntff.quadrature(monitor, radius)
                        else:
                            quad = spherical_quadrature(
                                radius, 2 * np.pi * max(monitor.frequencies) / monitor.speed, float
                            )
                        _, e, _, z = evaluate(quad.theta, quad.phi)
                        quad_intensity = radiation_intensity(e, quad.theta, quad.phi, z)
                        radiation = _radiation_metrics(quad, quad_intensity)
                        power = radiation.radiated_power
                    if selection is not None:
                        if medium is not None and not np.allclose(z, z[0, 0]):
                            raise ValueError("Embedded DGTD patterns need one exterior impedance")
                        sphere = project_cartesian_to_spherical(
                            e, quad.theta, quad.phi, degrees=True
                        )
                        waves = [fields["Etheta"], fields["Ephi"], sphere[:, :, 1], sphere[:, :, 2]]
                        embedded[selection] = dict(
                            frequency=monitor.frequencies,
                            transform_id=key,
                            output_id=ident,
                            theta=theta,
                            phi=phi,
                            etheta=waves[0],
                            ephi=waves[1],
                            sphere_theta=quad.theta,
                            sphere_phi=quad.phi,
                            sphere_weights=quad.weights,
                            sphere_etheta=waves[2],
                            sphere_ephi=waves[3],
                            impedance=float(z[0, 0]) if medium is not None else monitor.impedance,
                            theta_order=quad.theta_order,
                            phi_order=quad.phi_order,
                            enclosure_radius=radius,
                            valid=np.logical_and.reduce(
                                [np.isfinite(w).all(axis=1) for w in waves]
                            ),
                        )
                    write_radiation_metrics(
                        far, _refine_radiation_maximum(radiation, intensity, theta, phi)
                    )
                    if net_power is not None:
                        far["radiated_minus_surface_power"] = power - net_power
                        far["radiated_minus_surface_power"].attrs["units"] = "W s^2"
                    fields["directivity"], fields["directivity_dbi"] = directivity_from_intensity(
                        intensity, power
                    )
                if metrics & set(outputs):
                    if port_power is None:
                        port_power = port_metrics(
                            h5, self.associations[key], monitor.frequencies, op=self.op,
                            image_count=monitor.images.count, complete=True,
                        )
                    write_port_metrics(far, port_power, mask_dtype=bool)
                    powers = far["port_power"]
                    if monitor.images.active:
                        powers.attrs["symmetry_image_count"] = monitor.images.count
                    if net_power is not None:
                        powers["surface_minus_accepted_power"] = net_power - port_power.accepted_power
                        powers["surface_minus_accepted_power"].attrs["units"] = "W s^2"
                    for label, efficiency, denominator, mask in (
                        ("gain", "radiation_efficiency", port_power.accepted_power, port_power.gain_valid),
                        ("realized_gain", "total_efficiency", port_power.incident_power, port_power.realized_gain_valid),
                    ):
                        usable = np.where(mask, denominator, np.nan)
                        fields[label], fields[label + "_dbi"] = directivity_from_intensity(
                            intensity, usable
                        )
                        fields[efficiency] = power / usable
                if exterior:
                    layered_ntff.write_exteriors(
                        far, outputs, medium, quad, quad_intensity, power, theta, phi, intensity,
                        port_power,
                    )
                for name in outputs:
                    if name in exterior:
                        continue
                    if name not in fields:
                        raise ValueError(f"Unsupported native DGTD NTFF output {name!r}")
                    far.require_group("fields")[name] = fields[name]
        if embedded.keys() != set(selected.values()):
            raise ValueError(
                "Each embedded far-field selection must identify a DGTD far-field request"
            )
        return embedded
