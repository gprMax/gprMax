"""Power-conjugate DG terminals and modal ports.

DG uses collocated E/H at integer times. The aperture projection uses the
physical triangular mass matrix. An impedance boundary terminates a feed
at its reference frequency; the measured waves use Z_TE(f) at every bin.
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
        (np.ravel(values), (np.zeros(np.size(indices), dtype=int), np.ravel(indices))), shape=(1, size)
    ).tocsr()
    row.eliminate_zeros()
    return row


class _Projection:
    """Project resident fields on the backend; copy recorded scalars at output."""

    def __init__(self, backend, source, rows, iterations):
        self.width = len(rows)
        self.values = backend.zeros(self.width)
        self.project = backend.matrix(sparse.vstack(rows, format="csr"), source, self.values)
        self.history = backend.zeros(iterations * self.width)
        self.record_kernel = None
        if hasattr(self.history, "gpudata"):
            self.record_kernel = backend.ab_kernel("native_port_record", self.width, "PPi", self.values, self.history)

    def save(self, index):
        offset = index * self.width
        if self.record_kernel is None:
            self.history[offset : offset + self.width] = self.values
        else:
            self.record_kernel(offset)

    def sample(self, index):
        self.project()
        self.save(index)

    def read(self):
        h = self.history.get() if hasattr(self.history, "get") else self.history
        return h.reshape(-1, self.width).T


def _lift(backend, rhs, vector, feedback=None, gain=0.0):
    ids = np.ascontiguousarray(vector.indices, dtype=np.int32)
    weights = np.ascontiguousarray(vector.data, dtype=np.float64)
    if hasattr(rhs, "gpudata"):
        device_ids, device_weights = backend.buffer(ids), backend.buffer(weights)
        kernel = backend.ab_kernel(
            "native_port_lift",
            len(ids),
            "PPPPdd",
            device_ids,
            device_weights,
            rhs,
            feedback if feedback is not None else 0,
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
    extra = np.atleast_1d(b["frequencies"]).astype(float) if b.get("frequencies") is not None else np.empty(0)
    threshold = float(b.get("spectral_threshold", 1e-3))
    if (
        not 0 < fmin <= fmax < 0.5 / dt
        or points < 1
        or not 0 < threshold < 1
        or np.any((extra < fmin) | (extra > fmax))
        or not np.isfinite(extra).all()
    ):
        raise ValueError("DG EigenmodeBand requires positive frequencies below Nyquist and a valid threshold")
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


def validate_modal_options(objects):
    """Check options even when a geometry-only run stops before constructing a backend."""
    from .virtual_guide import configurations

    virtual = configurations(objects)
    for obj in objects:
        if type(obj).__name__ == "EigenmodePort":
            p = obj.kwargs
            if "launch_offset" in p and "pml_backing" not in p:
                raise ValueError("launch_offset requires a PML-backed numerical port")
            indices = mode_indices(p["modes"])
            if "pml_backing" in p or p["port"] in virtual:
                if p.get("tracking", "auto") != "auto" or p.get("verification", "fast") != "fast":
                    raise ValueError("DG vector ports use automatic FEM tracking and fast verification")
                continue
            if p.get("plot_fields"):
                raise ValueError("Native DG port field plots require a numerical eigenmode port")
            if indices != (1,):
                raise ValueError("Native DG rectangular end faces use TE10. Add VirtualWaveguide or pml_backing for multiple modes")
            tracking = str(p.get("tracking", "legacy")).lower()
            if (
                tracking != "legacy"
                or str(p.get("verification", "fast")).lower() != "fast"
                or p.get("tracking_config") is not None
                or p.get("degenerate") is not None
                or p.get("mode_polarizations") is not None
            ):
                raise ValueError(
                    "Native DG rectangular end faces use a fixed TE10 polarization. "
                    "Use a numerical port with VirtualWaveguide or pml_backing for FEM mode tracking."
                )
        if type(obj).__name__ == "EigenmodeExcitation" and obj.kwargs.get("plot_waveform") not in (None, False):
            raise ValueError("Native DG modal ports do not implement plot_waveform=True")


def _modal_waveform(excitation, band, dt, iterations, waveforms, modes=(1,)):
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
        band.resolve_spectrum(SimpleNamespace(dt=dt, iterations=iterations), waveform, generated_waveform=False)
    time = np.arange(iterations) * dt
    samples = np.array([waveform.calculate_value(t, dt) for t in time], dtype=float)
    if phase:
        samples = (hilbert(samples) * np.exp(1j * phase)).real
    samples *= amplitude
    return lambda t: np.interp(t - delay, time, samples, left=0.0, right=0.0)


def _check_guide_rim(op, feed, all_face_vertices, lo, hi, direction, tol):
    """Require the complete feed perimeter to meet the guide-side PEC walls."""
    edge_pattern = [[0, 1], [1, 2], [0, 2]]
    edge_ids, counts = np.unique(np.sort(feed[:, edge_pattern].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    rim = {tuple(edge) for edge in edge_ids[counts == 1]}
    unmatched = rim.copy()
    interior_edges = {tuple(edge) for edge in edge_ids[counts > 1]}
    wall_k, wall_f = np.nonzero(op.plus[:, :, 0] < 0)
    walls = op.tets[wall_k[:, None], all_face_vertices[wall_f]]
    axial = (op.vertices[walls] - lo) @ direction
    crossing = (np.sum(np.abs(axial) < tol, axis=1) == 2) & (axial > tol).any(axis=1)
    ends = np.argsort(np.abs(axial[crossing]), axis=1)[:, :2]
    cuts = np.sort(np.take_along_axis(walls[crossing], ends, axis=1), axis=1)
    if any(tuple(edge) in interior_edges for edge in cuts):
        raise ValueError("DG TE10 cannot model an internal conductor or boundary cutting the feed cross section")
    pec = (op.plus[:, :, 0] == -1) & (op.wall[:, :, 0] == 0)
    for axis in np.flatnonzero(direction == 0):
        for sign, limit in ((-1, lo[axis]), (1, hi[axis])):
            k, f = np.nonzero(pec & (sign * op.faces[:, :, axis] > 1 - 1e-9))
            faces = op.tets[k[:, None], all_face_vertices[f]]
            xyz = op.vertices[faces]
            # One or more vertices must extend into the guide, away from the cap.
            selected = (np.abs(xyz[:, :, axis] - limit) <= tol).all(axis=1) & (((xyz - lo) @ direction) > tol).any(
                axis=1
            )
            wall_edges = np.sort(faces[selected][:, edge_pattern].reshape(-1, 2), axis=1)
            unmatched.difference_update(map(tuple, wall_edges))
    if unmatched or not rim:
        raise ValueError(
            "DG TE10 feed must meet straight PEC guide walls along all four sides of its rectangular perimeter"
        )


class _ModalPort:
    def __init__(self, obj, excitation, band, op, backend, state, rhs, dt, iterations, waveforms):
        p = obj.kwargs
        corners = np.asarray([p["p1"], p["p2"]], dtype=float)
        if corners.shape != (2, 3) or not np.isfinite(corners).all():
            raise ValueError("DG TE10 port requires two finite 3D corners")
        if p["direction"] not in ("+", "-"):
            raise ValueError("EigenmodePort direction must be + or -")
        self.number, self.direction = int(p["port"]), p["direction"]
        self.band = band
        self.corners = corners
        self.drive_parameters = excitation.kwargs if excitation is not None else {}
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        span = hi - lo
        axes = np.argsort(span)
        normal, short, broad = axes
        tol = max(64 * np.finfo(float).eps * np.max(np.abs(op.xyz)), 1e-9 * span[broad])
        if span[normal] > tol or span[short] <= tol or span[broad] - span[short] <= tol:
            raise ValueError("TE10 needs a nondegenerate, axis-aligned, nonsquare rectangular guide")
        direction = np.eye(3)[normal] * (1 if self.direction == "+" else -1)
        self.normal = "xyz"[normal]
        e = np.eye(3)[short]
        h = np.cross(direction, e)
        h_axis = np.flatnonzero(h)[0]

        # Select the side looking into the device. A sheet can also have a
        # second DG trace on its back; that trace keeps its original wall law.
        is_pec = (op.plus[:, :, 0] == -1) & (op.wall[:, :, 0] == 0) & (op.faces[:, :, :3] @ direction < -1 + 1e-9)
        k, f = np.nonzero(is_pec)
        fv = np.array([np.delete(np.arange(4), a) for a in range(4)])
        face_points = op.xyz[k[:, None], fv[f]]
        in_box = np.all((face_points >= lo - tol) & (face_points <= hi + tol), axis=(1, 2))
        k, f, face_points = k[in_box], f[in_box], face_points[in_box]
        double_area = np.linalg.norm(
            np.cross(face_points[:, 1] - face_points[:, 0], face_points[:, 2] - face_points[:, 0]), axis=1
        )
        if not len(k) or not np.isclose(double_area.sum() / 2, span[broad] * span[short], rtol=1e-7, atol=0):
            raise ValueError("DG TE10 port rectangle must be tiled by outward-facing conformal PEC triangles")
        _check_guide_rim(op, op.tets[k[:, None], fv[f]], fv, lo, hi, direction, tol)
        self.elements = np.unique(k)
        medium = op.medium[k[0]]
        if getattr(op, "bulk", None) is not None and op.bulk.special[k].any():
            raise ValueError("Use the backed vector eigenmode port for anisotropic or dispersive guide media")
        if medium[2] or medium[3] or not np.allclose(op.medium[k], medium, rtol=1e-10, atol=0):
            raise ValueError("DG TE10 port requires a homogeneous lossless waveguide cross section")
        self.eta = medium[4]
        speed = np.sqrt(medium[0] * medium[1])
        self.cutoff = speed / (2 * span[broad])
        self.next_cutoff = min(2 * self.cutoff, speed / (2 * span[short]))
        anchors = p.get("anchors", "auto")
        if isinstance(anchors, str) and anchors.lower() != "auto":
            raise ValueError("DG TE10 port anchors must be auto or a frequency")
        if not isinstance(anchors, str) and np.size(anchors) != 1:
            raise ValueError("DG TE10 termination accepts a single matching anchor frequency")
        self.anchor = (band.fmin + band.fmax) / 2 if isinstance(anchors, str) else float(np.ravel(anchors)[0])
        if not self.cutoff < self.anchor < self.next_cutoff:
            raise ValueError("DG TE10 termination anchor must lie inside its single-mode band")
        self.zref = self.eta / np.sqrt(1 - (self.cutoff / self.anchor) ** 2)
        offset = len(op.wall_coeff)
        op.wall_coeff = np.append(op.wall_coeff, self.zref)
        op.wall[k, f, 0] = offset

        nodes = op.ref.faces[f]
        x = np.einsum("fna,fa->fn", op.ref.nodes[nodes], op.xyz[k, :, broad])
        phi = np.sin(np.pi * (x - lo[broad]) / span[broad])
        mass_phi = (phi @ op.ref.triangle.mass.T) * double_area[:, None]
        norm = np.sqrt(np.sum(phi * mass_phi))
        if not np.isfinite(norm) or norm <= 1e-12 * np.sqrt(span[broad] * span[short]):
            raise ValueError("DG aperture has no resolved TE10 electric DOF; refine the feed mesh")
        phi, mass_phi = phi / norm, mass_phi / norm
        ids = (k[:, None] * op.n + nodes) * 6
        rows = [_row(ids + short, mass_phi, state.size), _row(ids + 3 + h_axis, h[h_axis] * mass_phi, state.size)]
        self.projection = _Projection(backend, state, rows, iterations)
        self.waveform = _modal_waveform(excitation, band, dt, iterations, waveforms)
        if self.waveform is not None:
            # E*=D q* + 2 E_inc, w+=E_t+eta q; the forced flux adds
            # delta_q=2 E_inc/(eta+D), delta_H_flux=−n×eta*delta_q.
            lifted = np.einsum("fnj,fj->fn", op.ref.lift[f], phi)
            lifted *= (2 * np.sqrt(2 * self.zref) * op.faces[k, f, 3] / (medium[4] + self.zref))[:, None]
            dest = (k[:, None] * op.n + np.arange(op.n)) * 6
            vector = _row(
                np.r_[dest + short, dest + 3 + h_axis],
                np.r_[medium[0] * lifted, medium[1] * medium[4] * h[h_axis] * lifted],
                rhs.size,
            )
            self.add = _lift(backend, rhs, vector)

    def stage(self, time):
        if self.waveform is not None:
            self.add(self.waveform(time))

    def spectra(self, dt):
        v, i = self.projection.read()
        f = np.asarray(self.band.dft_frequencies)
        V, I = engineering_dft(np.column_stack((v, i)), f, dt).T
        valid = (f > self.cutoff) & (f < self.next_cutoff)
        impedance = np.full(f.shape, np.nan)
        impedance[valid] = self.eta / np.sqrt(1 - (self.cutoff / f[valid]) ** 2)
        a = np.full(f.shape, complex(np.nan, np.nan))
        b = a.copy()
        a[valid], b[valid] = _frequency_waves(V[valid], I[valid], impedance[valid])
        valid &= np.isfinite(a) & np.isfinite(b)
        return v, i, a, b, valid, impedance


def _gap(op, obj, axis):
    point = np.asarray(obj.point, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("DG lumped terminal needs a finite 3D position")
    local = np.einsum("kij,kj->ki", op.inverse, point - op.xyz[:, 0])
    bary = np.column_stack((1 - local.sum(axis=1), local))
    inside = np.all(bary >= -1e-8, axis=1)
    inside[op.physical_count :] = False
    if obj.gap is None:
        # The input gives one point. Choose the element whose interior most
        # strongly contains it (at a tie the Gmsh element index breaks ties).
        if not inside.any():
            raise ValueError("DG lumped terminal p1 is outside the mesh")
        k = np.array([np.argmax(bary[: op.physical_count].min(axis=1))])
    else:
        k = np.flatnonzero(op.volume_names[: op.physical_count] == obj.gap)
        if not k.size or not inside[k].any():
            raise ValueError(f"DG lumped terminal point must lie in physical volume {obj.gap!r}")
    length = np.ptp(op.xyz[k, :, axis])
    jac = np.abs(np.linalg.det(op.xyz[k, 1:] - op.xyz[k, :1]))
    return k, length, jac


def _terminal_rows(op, obj):
    if obj.polarisation.lower() not in ("x", "y", "z"):
        raise ValueError("DG terminal polarisation must be x, y or z")
    axis = "xyz".index(obj.polarisation.lower())
    k, length, jac = _gap(op, obj, axis)
    volume = jac.sum() / 6
    ids = 6 * (k[:, None] * op.n + np.arange(op.n)) + axis
    # V = -L <E_axis>. The reciprocal current lift does work V * I into the mesh.
    measure = -length / volume * jac[:, None] * op.ref.mass.sum(axis=0)
    inverse = op.bulk.inverse_mass(k)[:, axis] if op.bulk else op.medium[k, 0]
    response = -length / volume * np.broadcast_to(inverse[:, None], ids.shape)
    return k, length, _row(ids, measure, op.size), _row(ids, response, op.size), np.sum(measure * response)


class _Lumped:
    def __init__(self, obj, number, op, backend, state, rhs, dt, iterations, waveforms, integration_dt):
        self.obj = obj
        self.tl = type(obj).__name__ == "TransmissionLine"
        self.name = f"tls/tl{number}" if self.tl else f"ports/{obj.id or 'port'+str(number)}"
        self.R = float(obj.resistance)
        self.ref = getattr(obj, "reference_impedance", None)
        if self.R < 0 or not np.isfinite(self.R) or (self.tl and self.R <= 0):
            raise ValueError("DG terminal requires positive resistance, or zero for hard VoltageSource")
        if self.ref is not None and (self.R != 0 or not np.isfinite(self.ref) or self.ref <= 0):
            raise ValueError("reference_impedance requires a hard voltage source and a positive value")
        self.ref = self.R or self.ref or 50.0
        self.elements, self.length, V, lift, self.beta = _terminal_rows(op, obj)
        self.voltage_row = V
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
        # Use the largest local edge as a conservative broadband reporting limit.
        max_edge = np.maximum.reduce(
            [np.linalg.norm(op.xyz[:, i] - op.xyz[:, j], axis=1) for i in range(4) for j in range(i)]
        )
        self.mesh_rate = np.min(np.sqrt(op.medium[:, 0] * op.medium[:, 1]) / max_edge)
        if self.R:
            if self.beta * integration_dt / self.R > 2.7:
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
        return self.drive.calculate_value(t - self.start, self.integration_dt) if self.start <= t <= self.stop else 0.0

    def sample(self, index, time):
        if self.R == 0:
            self.impose(time)
        self.projection.sample(index)
        if self.R == 0:
            self.pending_sample = (index, time)

    def stage(self, t):
        if self.R:
            self.observe()
            # A matched semi-infinite line with specified incident voltage
            # delivers I=(2 V_inc−V)/Z0 at its device reference plane.
            self.add((2 if self.tl else 1) * self.voltage(t) / self.R)
        else:
            self.free.project()
            driven = self.start <= t <= self.stop
            d = self.integration_dt * 0.001
            if driven:
                d = min(d, (self.stop - self.start) / 4)
                if t - d < self.start:
                    derivative = (-3 * self.voltage(t) + 4 * self.voltage(t + d) - self.voltage(t + 2 * d)) / (2 * d)
                elif t + d > self.stop:
                    derivative = (3 * self.voltage(t) - 4 * self.voltage(t - d) + self.voltage(t - 2 * d)) / (2 * d)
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

    def write(self, h5, times):
        group = h5.create_group(self.name)
        v = self.projection.read()[0]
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
            current = ((2 if self.tl else 1) * generator - v) / self.R
        else:
            # The constraint force (I) enforces the prescribed dV/dt. An
            # endpoint without a subsequent RK RHS evaluation has no current.
            count = self.last_current_sample + 1
            if not count:
                return
            derivative = self.drive_derivatives[:count]
            current = np.where(np.isnan(derivative), 0, (derivative - self.free.read()[0, :count]) / self.beta)
            group["time_current"] = times[:count]
            times, v, generator = times[:count], v[:count], generator[:count]
        group["Itotal"] = current
        if self.tl:
            group["Vinc"], group["Iinc"] = generator, generator / self.R
        freq = np.fft.rfftfreq(len(times), self.dt)
        V, I = np.fft.rfft(v) * self.dt, np.fft.rfft(current) * self.dt
        a, b = _frequency_waves(V, I, self.ref)
        peak = np.max(np.abs(a), initial=0)
        source_valid = (
            np.isfinite(b) & np.isfinite(a) & (peak > 0) & (np.abs(a) >= peak * 10 ** (DEFAULT_INCIDENT_FLOOR_DB / 20))
        )
        group.attrs["IncidentFloorDB"] = DEFAULT_INCIDENT_FLOOR_DB
        mesh_valid = np.ones(freq.shape, dtype=bool)
        resolution = np.divide(self.mesh_rate, freq, out=np.full_like(freq, np.inf), where=freq > 0)
        if self.limit != "nyquist":
            mesh_valid = resolution >= self.limit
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
                tail = 20 * np.log10(np.max(np.abs(v[-max(1, len(v) // 20) :])) / vpeak) if vpeak else -np.inf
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
        self, scene, op, backend, state, rhs, dt, iterations, waveforms, *, integration_dt=None, network_models=None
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
            numbers = set()
            for obj in by_type.get("EigenmodePort", []):
                number = int(obj.kwargs["port"])
                if number in numbers or number <= 0:
                    raise ValueError("DG eigenmode port numbers must be unique and positive")
                numbers.add(number)
                mode = _ModalPort
                if obj.kwargs.get("pml_backing") is not None or number in op.virtual_guides:
                    from .vector_port import VectorPort

                    mode = VectorPort
                self.modal.append(
                    mode(obj, drives.pop(number, None), band, op, backend, state, rhs, dt, iterations, waveforms)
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
                term = _Lumped(obj, number, op, backend, state, rhs, dt, iterations, waveforms, integration_dt)
                self.lumped.append(term)
        from .native_networks import bind_networks

        self.networks = bind_networks(
            by_type, op, backend, state, rhs, waveforms, dt, iterations, integration_dt, network_models
        )
        voltage_ids = {p.name.split("/")[-1] for p in self.lumped if not p.tl}
        if any(p.output and p.obj.ID in voltage_ids for p in self.networks):
            raise ValueError("DG voltage and network port outputs require distinct IDs")
        self.all = self.modal + self.lumped + self.networks
        from .plane_wave import PLANE_WAVES

        self.additional_drive = bool(
            self.lumped or any(p.drive_id for p in self.networks) or any(isinstance(o, PLANE_WAVES) for o in objects)
        )
        layers = [p.pml for p in self.modal if hasattr(p, "pml")]
        self.backing_nodes = np.concatenate([q.node_ids for q in layers]) if layers else np.empty(0, int)
        if len(np.unique(self.backing_nodes)) != len(self.backing_nodes):
            raise ValueError("Port backing layers overlap")
        for layer in layers:
            if integration_dt > layer.dt_limit * (1 + 8 * np.finfo(float).eps):
                raise ValueError(
                    f"DGTD port backing requires an RK step <= {layer.dt_limit:g} s, "
                    f"received {integration_dt:g} s. Reduce DGTDSolver(courant=...) "
                    "or increase the backing PML thickness."
                )
        self.backing_stages = [q.bind(backend, state, rhs) for q in layers]
        self.hard = [port for port in self.lumped if port.R == 0]
        backing_elements = np.unique(self.backing_nodes // op.n)
        for terminal in self.lumped + self.networks:
            if np.intersect1d(terminal.elements, backing_elements).size:
                raise ValueError("DG terminal gap overlaps an eigenmode port backing PML")
            if any(np.intersect1d(terminal.elements, mode.elements).size for mode in self.modal):
                raise ValueError("DG terminal gap overlaps an eigenmode port measurement or launch plane")
        for port in self.hard + self.networks:
            for other in self.lumped + self.networks:
                if (
                    other is not port
                    and port.obj.polarisation.lower() == other.obj.polarisation.lower()
                    and np.intersect1d(port.elements, other.elements).size
                ):
                    raise ValueError("A DG network or hard voltage constraint requires its own gap and polarization")

    def assert_outside_pml(self, op, node_ids):
        if np.intersect1d(self.backing_nodes, node_ids).size:
            raise ValueError("Domain and port backing PML overlap")
        if len(node_ids):
            pml_elements = np.unique(node_ids // op.n)
            for port in self.all:
                if np.intersect1d(port.elements, pml_elements).size:
                    raise ValueError("The DG port elements overlap the native PML")

    def pre_stage(self, time):
        for port in self.hard:
            port.impose(time)

    def stage(self, time, a=0.0, b=0.0, dt=0.0):
        for port in self.modal + self.lumped:
            port.stage(time)
        for port in self.networks:
            port.stage(time, a, b, dt)

    def bind_interval_fields(self, backend, mean):
        """Bind terminal feedback to the AB predictor's mean over this interval."""
        if self.backing_stages:
            raise ValueError("Numerical DG port backing requires RK4")
        if self.networks:
            raise ValueError("DG rational network terminals require time_integrator='rk4'")
        for port in self.lumped:
            if port.R == 0:
                raise ValueError("A constrained zero-resistance DG voltage source requires RK4")
            if port.beta * port.integration_dt / port.R >= 6 / 11:
                raise ValueError(
                    "DG terminal loading exceeds the AB3 negative-real stability interval; enlarge the gap or reduce Courant"
                )
            port.observe_mean = backend.matrix(port.voltage_row, mean, port.projection.values)

    def interval(self, time, dt):
        """Integrate the prescribed characteristic and Thevenin drive over an AB step."""
        offset = np.sqrt(3.0) / 6
        t1, t2 = time + (0.5 - offset) * dt, time + (0.5 + offset) * dt
        for port in self.modal:
            if port.waveform is not None:
                port.add(0.5 * (port.waveform(t1) + port.waveform(t2)))
        for port in self.lumped:
            port.observe_mean()
            mean_drive = 0.5 * (port.voltage(t1) + port.voltage(t2))
            port.add((2 if port.tl else 1) * mean_drive / port.R)

    def sample(self, index, time):
        for port in self.modal:
            port.projection.sample(index)
        for port in self.lumped + self.networks:
            port.sample(index, time)

    def write_hdf5(self, h5):
        times = self.dt * np.arange(self.iterations)
        for port in self.lumped + self.networks:
            port.write(h5, times)
        spectra = {p.number: p.spectra(self.dt) for p in self.modal}
        driven = [p for p in self.modal if p.waveform is not None]
        for port in self.modal:
            v, i, a, b, physical, impedance = spectra[port.number]
            vector = getattr(port, "mode_name", None) == "vector_FEM"
            a, b, physical = map(np.atleast_2d, (a, b, physical))
            power = port.power_valid if vector else physical
            indices = getattr(port, "indices", (1,))
            g = h5.create_group(f"eigenmode_ports/port{port.number}")
            g.attrs.update(
                Direction=port.direction,
                Normal=port.normal,
                ModeIndices=indices,
                IsSource=port in driven,
                Mode=getattr(port, "mode_name", "rectangular_TE10"),
                P1=port.corners[0],
                P2=port.corners[1],
                BandMinHz=port.band.fmin,
                BandMaxHz=port.band.fmax,
                SpectralThreshold=port.band.spectral_threshold,
                IncidentFloorDB=INCIDENT_FLOOR_DB,
            )
            if vector:
                g["beta_rad_per_m"] = port.beta
                g["tracking_overlap"] = port.overlap
                g["tracking_frequency"] = port.tracking_frequencies
                if np.any(np.isfinite(port.line_impedance)):
                    g["line_impedance"] = port.line_impedance
                g.attrs.update(
                    Tracking="auto",
                    CrossSectionElement="Nedelec-1 / P1",
                    Normalization="reciprocal traveling-wave coefficients",
                )
            else:
                g.attrs.update(
                    CutoffFrequency=port.cutoff,
                    NextCutoffFrequency=port.next_cutoff,
                    TerminationAnchorHz=port.anchor,
                    TerminationImpedance=port.zref,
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
            if hasattr(port, "pml"):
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
                g.attrs["CrossSectionFEMOrder"] = 1
            if vector:
                g["electric_coefficient_spectrum"], g["magnetic_coefficient_spectrum"] = v, i
            else:
                g["time"], g["voltage"], g["current"] = times, v, i
            for key, values in dict(
                frequency=port.band.dft_frequencies,
                mode_impedance=impedance,
                incident=a,
                outgoing=b,
                coefficient_valid=physical,
                power_wave_valid=power,
            ).items():
                g[key] = values
            g["incident_valid"] = np.array([_incident_ratio_valid(*vals) for vals in zip(a, physical, power)])
            single_drive = len(driven) == 1 and not self.additional_drive
            reference = driven[0] if single_drive else port if port in driven else None
            if reference is None:
                continue
            _, _, incident, _, propagation, _ = spectra[reference.number]
            source_mode = getattr(reference, "driven_index", 1)
            row = getattr(reference, "indices", (1,)).index(source_mode)
            incident, propagation = np.atleast_2d(incident)[row], np.atleast_2d(propagation)[row]
            ref_power = reference.power_valid[row] if hasattr(reference, "power_valid") else propagation
            valid = physical & _incident_ratio_valid(incident, propagation, ref_power)
            S = _divide(b, incident, valid)
            power_valid = valid & power & ref_power
            if single_drive:
                g["S"], g["power_wave_valid_S"], g["coefficient_valid_S"] = S, power_valid, valid
                if len(indices) == 1:
                    key = f"S{port.number}{reference.number}"
                    g[key], g[f"valid_{key}"] = S[0], valid[0]
            elif port in driven:
                g["active_S"], g["power_wave_valid_active_S"], g["coefficient_valid_active_S"] = S, power_valid, valid
