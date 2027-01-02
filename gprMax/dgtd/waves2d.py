"""Retarded TF/SF excitation and cylindrical far fields for triangular DGTD."""

import numpy as np

from gprMax.ntff.conventions import engineering_dft, incident_power_reference
from gprMax.ntff.evaluator import project_cartesian_to_spherical, spherical_directions
from gprMax.ntff.frequency_domain import _window
from gprMax.ntff.interface import validate_identifier
from gprMax.user_objects.cmds_multiuse import (
    DiscretePlaneWaveAxial,
    EigenmodePort,
    _validate_dpw_precompute,
)
from gprMax.user_objects.cmds_output import (
    NTFFFarField,
    NTFFFarFieldArray,
    NTFFFrequencyTransform,
    NTFFSurface,
)

from .flux_ntff import Flux, accumulator_bytes
from .plane_wave import PLANE_WAVES, PlaneWave, wave_axes
from .radiation_sources import active_drives, check_enclosure
from .saved_ntff import write_conventions
from .study import scaled_waveform
from .traces2d import LineTrace, in_plane, port_line, rectangle


def _polarization(obj, mode):
    direction, electric = wave_axes(obj)
    w = mode.invariant_axis
    if abs(direction[w]) > 1e-12:
        raise ValueError("A 2D DGTD plane wave must propagate in-plane")
    inactive = np.delete(electric, w) if mode.polarisation == "TM" else electric[w]
    if np.max(np.abs(inactive)) > 1e-12:
        raise ValueError(f"Plane-wave polarization psi excites inactive fields of {mode.mode}")
    return direction, electric


def embedded_lines(objects, mode):
    """Return CAD segments in local cyclic coordinates, including the launch cut."""
    lines = []
    for obj in objects:
        if isinstance(obj, (*PLANE_WAVES, NTFFSurface)):
            if isinstance(obj, PLANE_WAVES):
                _polarization(obj, mode)
            elif obj.omit_faces:
                raise ValueError("2D DGTD NTFF requires a closed contour")
            for a, b, _ in rectangle(obj, mode):
                lines.append((tuple(a), tuple(b)))
        if isinstance(obj, EigenmodePort):
            if obj.kwargs.get("open_aperture"):
                from .port_verification import padded_windows

                a, b, _ = port_line(obj, mode)
                for _, lower, upper in padded_windows(a, b):
                    lines.append((tuple(lower), tuple(upper)))
            for launch in (False, True):
                a, b, _ = port_line(obj, mode, launch)
                lines.append((tuple(a), tuple(b)))
    return list(dict.fromkeys(lines))


def _contour(op, obj, *, illumination=False):
    traces = [LineTrace(op, *edge) for edge in rectangle(obj, op.mode)]
    cells = np.unique(np.concatenate([trace.cells.ravel() for trace in traces]))
    media = op.bulk.medium[cells]
    if op.pml_nodes[cells].any() or (not illumination and (
        op.bulk.special[cells].any() or media[:, 2:4].any() or not np.all(media == media[0])
    )):
        raise ValueError(
            "TF/SF and NTFF contours require a homogeneous lossless isotropic medium outside PML"
        )
    return traces, cells, np.sqrt(media[0, 0] * media[0, 1]), media[0, 4]


class PlaneWave2D:
    """Analytic travelling trace with the volume solver's numerical flux."""

    amplitude, mean = PlaneWave.amplitude, PlaneWave.mean

    def __init__(self, obj, op, waveforms, dt, steps, *, integration_dt=None):
        p = obj.kwargs
        _validate_dpw_precompute(obj, p.get("precompute", True))
        if any(key in p for key in ("termination", "pml_cells", "pml_order", "pml_r0_db")):
            raise ValueError(
                "Auxiliary Yee-line termination options do not apply to a DGTD plane wave"
            )
        self.lo, self.hi = (in_plane(p[key], op.mode) for key in ("p1", "p2"))
        self.direction, self.electric = _polarization(obj, op.mode)
        edges, cells, self.speed, self.impedance = _contour(op, obj, illumination=True)
        self.elements = cells
        if not isinstance(obj, DiscretePlaneWaveAxial):
            material = p.get("material_id", "free_space")
            if any(
                m.ID != material
                for group in np.unique(op.bulk.groups[cells])
                for m in op.bulk.axes[group]
            ):
                raise ValueError("DGTD plane-wave material_id must match both sides of the contour")
        if p["waveform_id"] not in waveforms:
            raise ValueError(f"Unknown DGTD plane-wave waveform {p['waveform_id']!r}")
        if (p.get("start") is None) != (p.get("stop") is None):
            raise ValueError("Supply both start and stop for a DGTD plane wave")
        self.start = 0.0 if p.get("start") is None else float(p["start"])
        self.stop = steps * dt if p.get("stop") is None else float(p["stop"])
        if (
            not np.isfinite([self.start, self.stop]).all()
            or self.start < 0
            or self.stop <= self.start
        ):
            raise ValueError("DGTD plane-wave start and stop must specify a positive time interval")
        # Interpolate incident traces on the fine integration clock. The
        # contour DFT and its reference still use the synchronized samples.
        self.dt = dt if integration_dt is None else integration_dt
        wave = scaled_waveform(obj, waveforms[p["waveform_id"]])
        self.active = getattr(wave, "amp", 1.0) != 0
        # Match the double sample table consumed by the CUDA trace kernels.
        count = int(np.ceil(steps * dt / self.dt)) + 2
        self.table = np.array(
            [wave.calculate_value(i * self.dt, self.dt) for i in range(count)], dtype=np.float64
        )
        if not np.isfinite(self.table).all():
            raise ValueError("Plane-wave waveform contains nonfinite values")
        u, v, w = op.axes
        self.uv_direction = self.direction[[u, v]]
        self.origin = np.where(self.uv_direction >= 0, self.lo, self.hi)
        e, h = self.electric, np.cross(self.direction, self.electric) / self.impedance
        self.field = np.array(
            [e[w], h[u], h[v]] if op.mode.polarisation == "TM" else [e[u], e[v], h[w]]
        )
        self.lifts = []
        self.profile = None
        media = op.bulk.medium[cells]
        if op.bulk.special[cells].any() or media[:, 2:4].any() or not np.all(media == media[0]):
            from .incident_profile import IncidentProfile

            xyz = np.concatenate([edge.uv for edge in edges])
            ids = np.concatenate([edge.cells for edge in edges], axis=1)
            projection = (xyz - self.origin) @ self.uv_direction
            self.profile = IncidentProfile(
                self, op.bulk, ids.ravel(), np.tile(projection, (2, 1))
            )
            self.field[[1, 2] if op.mode.polarisation == "TM" else [2]] *= self.impedance
            self.components = np.array([0, 1, 1] if op.mode.polarisation == "TM" else [0, 0, 1])
            start = 0
            for edge in edges:
                stop = start + len(edge.uv)
                self.lifts.append((*edge.lift(), self.profile.indices[start:stop]))
                start = stop
            return
        for edge in edges:
            dofs, matrix = edge.lift()
            delay = (edge.uv - self.origin) @ self.uv_direction / self.speed
            self.lifts.append((dofs, matrix, delay))

    def add(self, rhs, time, step=None):
        if self.profile is not None:
            fields = self.profile.sample(time, step)[:, self.components] * self.field
            for dofs, matrix, indices in self.lifts:
                rhs.reshape(-1)[dofs] += matrix @ fields[indices].ravel()
            return
        for dofs, matrix, delay in self.lifts:
            signal = self.amplitude(time - delay) if step is None else self.mean(time - delay, step)
            rhs.reshape(-1)[dofs] += matrix @ (signal[..., None] * self.field).ravel()


def cylindrical_far_field(k, directions, positions, normals, weights, scalar, normal_derivative):
    """Return sqrt(r) exp(+ikr) times the radiated scalar for exp(+i omega t).

    Use Green's identity with -i H0^(2)(kr)/4. The contour normal points
    towards the exterior and the supplied derivative is along that normal.
    """
    phase = np.exp(1j * k * (directions @ positions.T))
    kernel = 1j * k * (directions @ normals.T) * scalar - normal_derivative
    return np.exp(-0.25j * np.pi) / np.sqrt(8 * np.pi * k) * ((phase * kernel) @ weights)


def cylindrical_electric(
    k, directions, axes, positions, normals, weights, scalar, derivative, tm, impedance
):
    """Convert the radiated scalar on a 2D contour to global Cartesian E."""
    invariant = 3 - sum(axes)
    if np.any(abs(directions[:, invariant]) > 1e-12):
        raise ValueError("2D DGTD far-field directions must lie in-plane")
    result = np.array(
        [
            cylindrical_far_field(ki, directions[:, axes], positions, normals, weights, value, deriv)
            for ki, value, deriv in zip(k, scalar, derivative)
        ]
    )
    w = np.eye(3)[invariant]
    return result[..., None] * (w if tm else impedance * np.cross(w, directions))


class _ContourSpectrum:
    """Resident DFT of the two oriented tangential fields on each edge node."""

    def __init__(self, edges, tm, impedance, count, *, subgrid):
        self.ids = np.concatenate([a.ids for a in edges], axis=1)
        self.flux = Flux.contour(edges, tm, impedance, subgrid=subgrid)
        self.count = count
        self.sums = self.record = None

    def bind_device(self, state):
        if hasattr(state, "gpudata"):
            from .cuda_observations import flux_dft

            self.sums, self.record = flux_dft(self.flux, self.count, state.dtype)
        elif hasattr(state, "bind_surface_dft"):
            from .metal_observations import SurfaceSpectrum

            device = SurfaceSpectrum(state.backend, None, self.count, flux=self.flux)
            self.sums, self.record = device.sums, device.record
        else:
            return False
        self.state = state
        return True

    def sample(self, state, weights):
        if self.record is not None:
            self.record(self.state, weights)
        else:
            if self.sums is None:
                self.sums = np.zeros((self.count, len(self.flux.codes)), complex)
            self.sums += weights[:, None] * self.flux.sample(state)

    def spectrum(self):
        data = self.sums if self.record is None else self.sums.get()
        if data.dtype == np.float32:
            data = data.view(np.complex64)
        if not np.all(np.isfinite(data)):
            raise FloatingPointError("Nonfinite DGTD NTFF contour spectrum")
        return data.reshape(self.count, *self.ids.shape[1:], 2)


class _ContourDFT:
    def __init__(self, op, surface, transform, waves, dt, steps, *, subgrid):
        if surface.omit_faces:
            raise ValueError("2D DGTD NTFF requires a closed contour")
        self.edges, cells, self.speed, self.impedance = _contour(op, surface)
        self.transform, self.dt, self.axes = transform, dt, op.axes
        self.tm = op.mode.polarisation == "TM"
        lo, hi = (in_plane(surface.kwargs[key], op.mode) for key in ("p1", "p2"))
        tol = np.max(hi - lo) * 1e-9
        outside = np.any(
            (op.geometry_nodes < lo - tol) | (op.geometry_nodes > hi + tol), axis=(1, 2)
        )
        if np.any(op.bulk.law_ids[outside] != op.bulk.law_ids[cells[0]]):
            raise ValueError(
                "A closed homogeneous NTFF contour must enclose all material contrasts"
            )
        bounds = np.asarray(op.spec.bounds)[:, list(self.axes[:2])]
        walls = op.mesh.points[op.mesh.edge_nodes]
        on_boundary = np.any(
            np.all(abs(walls[:, None] - bounds[:, None]) <= tol, axis=2), axis=(1, 2)
        )
        if np.any((walls[~on_boundary] <= lo + tol) | (walls[~on_boundary] >= hi - tol)):
            raise ValueError("A closed NTFF contour must strictly enclose all interior walls")
        self.origin = (lo + hi) / 2 if surface.origin is None else in_plane(surface.origin, op.mode)
        self.plane = op.spec.bounds[0][self.axes[2]]
        f = self.frequencies = np.asarray(transform.frequencies, dtype=float)
        if (
            f.ndim != 1
            or not len(f)
            or not np.isfinite(f).all()
            or min(f) <= 0
            or max(f) > 0.5 / dt
            or np.unique(f).size != len(f)
        ):
            raise ValueError("2D DGTD NTFF needs unique positive frequencies up to Nyquist")
        active = [i for i, wave in enumerate(waves) if wave.active]
        if any(np.any(lo >= waves[i].lo) or np.any(hi <= waves[i].hi) for i in active):
            raise ValueError("2D DGTD NTFF must strictly enclose every TF/SF contour")
        i = transform.plane_wave_index
        if i is not None and (not isinstance(i, (int, np.integer)) or i not in active):
            raise ValueError("Unknown DGTD NTFF plane_wave_index")
        if i is None and len(active) == 1:
            i = active[0]
        self.wave = None if i is None else waves[i]
        self.profiled = getattr(self.wave, "profile", None) is not None
        if self.profiled:
            self.wave = None
        self.window = _window(transform.window, steps, np.float64)
        self.dft = _ContourSpectrum(self.edges, self.tm, self.impedance, len(f), subgrid=subgrid)
        self.requests = {}

    def request(self, obj, single):
        theta, phi = obj._angles(np.float64)
        direction = spherical_directions(theta, phi, degrees=True)
        if np.any(abs(direction[:, self.axes[2]]) > 1e-12):
            raise ValueError("2D DGTD far-field directions must lie in-plane")
        name = validate_identifier("DGTD NTFF far field", obj.ID or f"ff{len(self.requests) + 1}")
        if name in self.requests:
            raise ValueError(f"Duplicate NTFF far-field ID {name}")
        outputs = obj.outputs or ("Etheta", "Ephi")
        if isinstance(outputs, str):
            outputs = (outputs,)
        allowed = {label + c for label in "EH" for c in ("x", "y", "z", "r", "theta", "phi")}
        unsupported = set(outputs) - allowed - {"scattering_width", "radiation_intensity"}
        if unsupported:
            raise ValueError(
                f"Unsupported 2D NTFF outputs {unsupported}. Use scattering_width for 2D scattering"
            )
        if "scattering_width" in outputs and self.profiled:
            raise ValueError("Scattering-width normalization requires lossless homogeneous illumination")
        if "scattering_width" in outputs and (not single or self.wave is None):
            raise ValueError(
                "Scattering width requires one enclosed plane wave and no other sources"
            )
        self.requests[name] = (theta, phi, direction, outputs)

    def sample(self, state, iteration):
        phase = np.exp(-2j * np.pi * self.frequencies * (iteration * self.dt))
        self.dft.sample(state, self.dt * self.window[iteration] * phase)

    def write(self, h5, count, incident_floor_db):
        def xyz(uv, w=0.0):
            data = np.empty((*uv.shape[:-1], 3), dtype=uv.dtype)
            data[..., list(self.axes[:2])] = uv
            data[..., self.axes[2]] = w
            return data

        transform = self.transform
        group = h5.require_group(f"ntff/{transform.surface_id}/frequency/{transform.ID}")
        group["frequencies"] = self.frequencies
        group.attrs.update(
            window=transform.window,
            formulation="cylindrical",
            trace=self.dft.flux.trace,
            sample_count=count,
            sampling_interval=self.dt,
            sampling_offset=0.0,
            accumulator_bytes=accumulator_bytes(self.dft.sums),
            solver="DGTD",
            wave_speed=self.speed,
            impedance=self.impedance,
        )
        write_conventions(group, xyz(self.origin, self.plane))
        if self.wave is not None:
            wave = self.wave
            reference = (wave.hi + wave.lo) / 2
            delay = (reference - wave.origin) @ wave.uv_direction / wave.speed
            samples = wave.amplitude(np.arange(count) * self.dt - delay)
            spectrum = engineering_dft(
                samples, self.frequencies, self.dt, window=self.window[:count]
            )
            power = abs(spectrum) ** 2
            peak, relative_db = incident_power_reference(
                power, samples, self.window[:count], self.dt
            )
            if transform.rcs_incident_floor_db is not None:
                incident_floor_db = transform.rcs_incident_floor_db
            valid = (relative_db >= incident_floor_db) & self.single_source
            group["incident_electric"] = spectrum[:, None] * wave.electric
            group["incident_electric"].attrs["position"] = xyz(reference, self.plane)
            group["incident_relative_power_db"] = relative_db
            group["scattering_width_valid"] = valid
            group.attrs["scattering_width_incident_floor_db"] = incident_floor_db
            group.attrs["incident_peak_spectral_power"] = peak
        positions = np.concatenate([a.points.reshape(-1, 2) for a in self.edges])
        normals = np.concatenate([np.tile(a.normal, (a.weights.size, 1)) for a in self.edges])
        weights = np.concatenate([a.weights.ravel() for a in self.edges])
        fields = (self.edges[0].basis @ self.dft.spectrum()).reshape(len(self.frequencies), -1, 2)
        z = self.impedance
        k = 2 * np.pi * self.frequencies / self.speed
        scalar = fields[..., 0]
        derivative = 1j * k[:, None] * (z if self.tm else -1 / z) * fields[..., 1]
        if transform.save_surface_dft:
            surface = group.create_group("surface_dft")
            surface["positions"], surface["normals"] = xyz(positions, self.plane), xyz(normals)
            surface["length_weights"] = weights
            surface["scalar"], surface["normal_derivative"] = scalar, derivative
            surface.attrs["axes"] = self.axes[:2]
            surface.attrs["scalar_component"] = ("E" if self.tm else "H") + "xyz"[self.axes[2]]
            # With t = w × n, E_w × H_t points inward and E_t × H_w outward.
            group["net_surface_power"] = (-0.5 if self.tm else 0.5) * np.einsum(
                "q,fq,fq->f", weights, scalar, fields[..., 1].conj()
            ).real
            group["net_surface_power"].attrs.update(units="W s^2/m", per_unit_length=True)
        for name, (theta, phi, directions, outputs) in self.requests.items():
            far = group.create_group(f"far_field/{name}")
            far["theta"], far["phi"], far["directions"] = theta, phi, directions
            far.attrs.update(range_normalized=True, range_exponent=0.5)
            electric = cylindrical_electric(
                k, directions, self.axes[:2], positions - self.origin, normals, weights,
                scalar, derivative, self.tm, z,
            )
            magnetic = np.cross(directions, electric) / z
            fields_out = {}
            for label, values in (("E", electric), ("H", magnetic)):
                spherical = project_cartesian_to_spherical(values, theta, phi, degrees=True)
                for j, c in enumerate(("r", "theta", "phi")):
                    fields_out[label + c] = spherical[..., j]
                    fields_out[label + "xyz"[j]] = values[..., j]
            intensity = np.sum(abs(electric) ** 2, axis=-1) / (2 * z)
            fields_out["radiation_intensity"] = intensity
            if "scattering_width" in outputs:
                fields_out["scattering_width"] = (
                    4
                    * np.pi
                    * self.wave.impedance
                    * intensity
                    / np.where(valid, power, np.nan)[:, None]
                )
                far["scattering_width_valid"] = group["scattering_width_valid"]
            products = far.create_group("fields")
            for key in outputs:
                products[key] = fields_out[key]
            if "scattering_width" in outputs:
                products["scattering_width"].attrs["units"] = "m"


class Waves2D:
    """Stage-time incidents and streaming native DG contour DFTs."""

    def __init__(
        self, op, objects, waveforms, dt, steps, *,
        incident_floor_db=-40.0, other_sources=False, subgrid=False, integration_dt=None,
    ):
        self.incident_floor_db = incident_floor_db
        self.waves = [
            PlaneWave2D(o, op, waveforms, dt, steps, integration_dt=integration_dt)
            for o in objects if isinstance(o, PLANE_WAVES)
        ]
        drives = tuple(active_drives(objects, waveforms))
        single = sum(w.active for w in self.waves) == 1 and not drives and not other_sources
        surfaces, self.monitors = {}, {}
        for obj in objects:
            if isinstance(obj, NTFFSurface):
                name = validate_identifier("NTFF surface", obj.ID)
                if name in surfaces:
                    raise ValueError(f"Duplicate NTFF surface ID {name}")
                surfaces[name] = obj
        for obj in objects:
            if isinstance(obj, NTFFFrequencyTransform):
                name = validate_identifier("NTFF transform", obj.ID)
                if name in self.monitors or obj.surface_id not in surfaces:
                    raise ValueError("Duplicate NTFF transform or unknown NTFF surface")
                self.monitors[name] = _ContourDFT(
                    op, surfaces[obj.surface_id], obj, self.waves, dt, steps, subgrid=subgrid
                )
        for obj in objects:
            if isinstance(obj, (NTFFFarField, NTFFFarFieldArray)):
                if obj.transform_id not in self.monitors:
                    raise ValueError(f"Unknown NTFF transform {obj.transform_id}")
                self.monitors[obj.transform_id].request(obj, single)
        for monitor in self.monitors.values():
            monitor.single_source = single
            check_enclosure(surfaces[monitor.transform.surface_id], drives, op.axes[:2], op=op)

    @property
    def frequencies(self):
        return np.array([f for monitor in self.monitors.values() for f in monitor.frequencies])

    def assign_fast_elements(self, strides):
        # Each incident-field lift straddles two cells. Both must use an
        # interval no wider than a knot of the retarded waveform table.
        if strides is not None:
            for wave in self.waves:
                strides[wave.elements] = 1

    def bind_device(self, state):
        return all(monitor.dft.bind_device(state) for monitor in self.monitors.values())

    def spectra(self, count):
        return [monitor.dft.spectrum().copy() for monitor in self.monitors.values()]

    def sample(self, state, iteration):
        for monitor in self.monitors.values():
            monitor.sample(state, iteration)

    def add(self, rhs, time):
        for wave in self.waves:
            wave.add(rhs, time)

    def add_interval(self, rhs, time, step):
        for wave in self.waves:
            wave.add(rhs, time - step / 2, step)

    def write(self, h5, count):
        for monitor in self.monitors.values():
            monitor.write(h5, count, self.incident_floor_db)
