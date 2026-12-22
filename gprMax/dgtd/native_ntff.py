"""Frequency-domain Love currents on a box cutting a tetrahedral DG mesh."""

from functools import lru_cache
from itertools import combinations

import numpy as np

from gprMax.ntff.antenna import (
    directivity_from_intensity,
    radiation_intensity,
    spherical_quadrature,
)
from gprMax.ntff.conventions import engineering_dft
from gprMax.ntff.equivalent_currents import EquivalentCurrentPhasors, evaluate_love_currents
from gprMax.ntff.evaluator import project_cartesian_to_spherical, spherical_directions
from gprMax.ntff.frequency_domain import _window
from gprMax.ntff.interface import validate_identifier
from gprMax.user_objects.cmds_output import (
    NTFFAntennaPorts,
    NTFFFarField,
    NTFFFarFieldArray,
    NTFFFrequencyTransform,
    NTFFSurface,
)

from .geometry import control_points, reference_points


@lru_cache(None)
def _subtets(order):
    """Tessellate a Lagrange lattice with identical splits on both sides of each face."""
    from .reference import multiindices

    lattice = multiindices(order, 3)[:, 1:]
    indices = {tuple(p): i for i, p in enumerate(lattice)}
    pieces = []
    for p in lattice:
        depth = order - p.sum()
        if not depth:
            continue
        a, b, c = p + np.eye(3, dtype=int)
        pieces.append((p, a, b, c))
        if depth >= 2:
            # The interior diagonal of this octahedron does not affect its faces.
            bc, ac, ab = p + (1 - np.eye(3, dtype=int))
            ring = [b, c, ac, ab, b]
            pieces.extend((a, bc, i, j) for i, j in zip(ring, ring[1:]))
            if depth >= 3:
                pieces.append((p + 1, bc, ac, ab))
    return np.array([[indices[tuple(x)] for x in tet] for tet in pieces])


def _partition(op, possible):
    """Partition the physical integration plane only, without flattening the field map."""
    curved = getattr(op, "curved", None)
    for k in np.flatnonzero(possible):
        if curved is None or curved.lookup[k] < 0:
            yield k, op.xyz[k]
        else:
            for piece in op.geometry_nodes[k, _subtets(op.geometry_order)]:
                yield k, piece


def _trace_basis(op, owners, xyz):
    """Use the exact inverse map and correct ownership near a curved cell boundary."""
    bary = np.empty((len(owners), 4))
    for start in range(0, len(owners), 4096):
        indices = slice(start, start + 4096)
        bary[indices] = reference_points(op, owners[indices], xyz[indices])
    curved = getattr(op, "curved", None)
    if curved is not None:
        from .field_monitors import FieldLocator

        # A physical quadrature point can lie across the true curved face
        # from its partition triangle. Never extrapolate the neighboring DG field.
        outside = np.flatnonzero(~(bary >= -1e-10).all(axis=1))
        if len(outside):
            owners[outside], bary[outside] = FieldLocator(op).coordinates(xyz[outside])
            if np.any(owners[outside] < 0):
                raise ValueError("The NTFF surface leaves the curved DGTD field volume")
    return op.ref.basis(bary)


def _clip(polygon, axis, bound, sign):
    """Clip an ordered convex polygon to one half-space."""
    out = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        da, db = sign * (a[axis] - bound), sign * (b[axis] - bound)
        if da >= 0:
            out.append(a)
        if (da > 0 and db < 0) or (da < 0 and db > 0):
            out.append(a + da / (da - db) * (b - a))
    return np.asarray(out)


def _surface_rule(op, surface):
    lower, upper = np.asarray(surface.lower_bound), np.asarray(surface.upper_bound)
    labels = {a + suffix for a in "xyz" for suffix in ("0", "max")}
    if (
        lower.shape != (3,)
        or upper.shape != (3,)
        or not np.all(upper > lower)
        or not set(surface.omit_faces) < labels
        or len(set(surface.omit_faces)) != len(surface.omit_faces)
    ):
        raise ValueError("Invalid DGTD NTFF box bounds or omitted faces")
    eps = 64 * np.finfo(float).eps * max(np.abs(op.xyz).max(), (upper - lower).max())
    physical = control_points(op, slice(op.physical_count))
    lo, hi = physical.min(axis=1), physical.max(axis=1)
    # A Duffy product rule integrates the P4 trace times a smooth far-zone phase.
    points, weights = np.polynomial.legendre.leggauss(max(3, int(op.ref.powers[0].sum())))
    s, t = np.meshgrid((points + 1) / 2, (points + 1) / 2, indexing="ij")
    area_rule = (np.outer(weights, weights) * (1 - s) / 4).ravel()
    s, t = s.ravel(), t.ravel()
    positions, areas, normals, elements = [], [], [], []
    for axis in range(3):
        u, v = [i for i in range(3) if i != axis]
        for sign, plane, suffix in ((-1, lower[axis], "0"), (1, upper[axis], "max")):
            if "xyz"[axis] + suffix in surface.omit_faces:
                continue
            possible = (
                (hi[:, axis] >= plane - eps)
                & (lo[:, axis] <= plane + eps)
                & (hi[:, u] > lower[u])
                & (lo[:, u] < upper[u])
                & (hi[:, v] > lower[v])
                & (lo[:, v] < upper[v])
            )
            start = len(areas)
            for k, tet in _partition(op, possible):
                d = tet[:, axis] - plane
                d[np.abs(d) < eps] = 0.0
                # At a conforming face take the interior trace exactly once.
                if np.min(sign * d) >= 0.0:
                    continue
                cuts = list(tet[d == 0])
                for a, b in combinations(range(4), 2):
                    if d[a] * d[b] < 0:
                        cuts.append(tet[a] + (tet[b] - tet[a]) * d[a] / (d[a] - d[b]))
                if len(cuts) < 3:
                    continue
                poly = np.asarray(cuts)
                center = poly.mean(axis=0)
                poly = poly[np.argsort(np.arctan2(poly[:, v] - center[v], poly[:, u] - center[u]))]
                for ax, bound, direction in (
                    (u, lower[u], 1),
                    (u, upper[u], -1),
                    (v, lower[v], 1),
                    (v, upper[v], -1),
                ):
                    poly = _clip(poly, ax, bound, direction)
                    if len(poly) < 3:
                        break
                for i in range(1, len(poly) - 1):
                    a, b, c = poly[0], poly[i], poly[i + 1]
                    jac = np.linalg.norm(np.cross(b - a, c - a))
                    if jac <= eps**2:
                        continue
                    positions.append(a + s[:, None] * (b - a) + ((1 - s) * t)[:, None] * (c - a))
                    areas.append(jac * area_rule)
                    normals.append(np.broadcast_to(sign * np.eye(3)[axis], (s.size, 3)))
                    elements.append(np.full(s.size, k))
            covered = sum(np.sum(w) for w in areas[start:])
            expected = (upper[u] - lower[u]) * (upper[v] - lower[v])
            if not np.isclose(covered, expected, rtol=1e-8, atol=0):
                raise ValueError(
                    f"DGTD mesh covers {covered:g} of {expected:g} m² on NTFF face {'xyz'[axis]}{suffix}"
                )
    xyz, owners = np.concatenate(positions), np.concatenate(elements)
    basis = _trace_basis(op, owners, xyz)
    return xyz, np.concatenate(normals), np.concatenate(areas), owners, basis


def _cuda_surface_dft(indices, frequencies):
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
        __global__ void dgtd_surface_dft(const int *ids, const double *fields,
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
        options=[f"-DBINS={batch}"],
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


class _SurfaceDFT:
    def __init__(self, op, surface, transform, dt, steps, incident=(), pml_nodes=()):
        self.xyz, self.normals, self.area, owners, self.basis = _surface_rule(op, surface)
        elements, self.rows = np.unique(owners, return_inverse=True)
        if np.intersect1d(elements, np.asarray(pml_nodes, dtype=int) // op.n).size:
            raise ValueError("DGTD NTFF traces overlap a domain or port backing PML element")
        media = op.medium[elements]
        bulk = getattr(op, "bulk", None)
        if bulk is not None and np.any(bulk.special[elements]):
            raise ValueError("DGTD NTFF traces require an isotropic nondispersive exterior")
        if np.any(media[:, 2:4]) or not np.all(media == media[0]):
            raise ValueError("DGTD NTFF surface must be in one lossless medium")
        if not surface.omit_faces:
            walls = op.scatterer_vertices
            if np.any((walls <= surface.lower_bound) | (walls >= surface.upper_bound)):
                raise ValueError(
                    "A closed DGTD NTFF surface must strictly enclose all physical PEC, PMC and SIBC faces"
                )
            physical = control_points(op, slice(op.physical_count))
            outside = np.any(
                (physical < surface.lower_bound) | (physical > surface.upper_bound), axis=(1, 2)
            )
            if not np.all(op.medium[: op.physical_count][outside] == media[0]) or (
                bulk is not None and np.any(bulk.special[: op.physical_count][outside])
            ):
                raise ValueError(
                    "A closed homogeneous DGTD NTFF box must enclose all material contrasts"
                )
        self.speed = np.sqrt(media[0, 0] * media[0, 1])
        self.impedance = media[0, 4]
        self.indices = (elements[:, None] * op.n * 6 + np.arange(op.n * 6)).ravel().astype(np.int32)
        self.n = op.n
        self.origin = (
            (np.asarray(surface.lower_bound) + surface.upper_bound) / 2
            if surface.origin is None
            else np.asarray(surface.origin)
        )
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
        enclosed = [
            i
            for i, wave in enumerate(incident)
            if np.all(np.asarray(surface.lower_bound) < wave.lo)
            and np.all(np.asarray(surface.upper_bound) > wave.hi)
        ]
        index = transform.plane_wave_index
        if index is not None and (
            not isinstance(index, (int, np.integer)) or index not in enclosed
        ):
            raise ValueError(
                "DGTD plane_wave_index must identify a TF/SF box enclosed by the NTFF surface"
            )
        if index is None and len(enclosed) == 1:
            index = enclosed[0]
        self.incident = incident[index] if index is not None else None
        self.dt, self.window = dt, _window(transform.window, steps, np.float64)
        self.total = None
        self.kernel = None

    def record(self, fields, time):
        index = int(round(time / self.dt))
        # Accept samples at 0 ... (N-1)dt or dt ... Ndt, per caller.
        if self.total is None:
            self.offset = index
            if hasattr(fields, "bind_surface_dft"):
                self.total = fields.bind_surface_dft(self.indices, len(self.frequencies))
                self.kernel = self.total.record
            elif hasattr(fields, "gpudata"):
                from .cuda_observations import SurfaceSpectrum

                self.total = SurfaceSpectrum(self.indices, len(self.frequencies))
                self.kernel = self.total.record
            else:
                self.total = np.zeros((len(self.frequencies), self.indices.size), complex)
        coeff = (
            self.dt
            * self.window[index - self.offset]
            * np.exp(-2j * np.pi * self.frequencies * time)
        )
        if self.kernel is not None:
            self.kernel(fields, coeff)
        else:
            sampled = np.asarray(fields).reshape(-1)[self.indices]
            self.total += coeff[:, None] * sampled

    def currents(self):
        if self.total is None:
            raise ValueError("DGTD NTFF transform has no field samples")
        if hasattr(self.total, "currents"):
            return self.total.currents(self)
        dft = self.total.get() if self.kernel is not None else self.total
        dft = dft.reshape(len(self.frequencies), -1, self.n, 6)
        if not np.isfinite(dft).all():
            raise FloatingPointError("Nonfinite DGTD NTFF field spectrum")
        fields = np.stack([np.einsum("qn,qnc->qc", self.basis, f[self.rows]) for f in dft])
        return EquivalentCurrentPhasors(
            self.xyz,
            self.normals,
            self.area,
            np.cross(self.normals, fields[:, :, 3:]),
            -np.cross(self.normals, fields[:, :, :3]),
        )


def _port_power(root, association, frequencies):
    """Incident and accepted spectral power at the same reference planes as S."""
    incident, accepted = [], []
    valid = np.ones(len(frequencies), dtype=bool)
    for identifier in association.port_ids:
        validate_identifier("DGTD antenna port", identifier)
        paths = [
            path
            for path in (
                f"eigenmode_ports/{identifier}",
                f"ports/{identifier}",
                f"tls/{identifier}",
            )
            if path in root
        ]
        if len(paths) != 1:
            raise ValueError(f"DGTD antenna port {identifier!r} is missing or ambiguous")
        port = root[paths[0]]
        if "incident" in port:
            band = port["frequency"][:]
            indices = np.searchsorted(band, frequencies)
            if np.any(indices >= len(band)) or not np.allclose(
                band[indices], frequencies, rtol=1e-12, atol=0
            ):
                raise ValueError(
                    "DGTD antenna frequencies must be present in every associated modal band"
                )
            a, b = port["incident"][:][:, indices], port["outgoing"][:][:, indices]
            inc = np.sum(np.abs(a) ** 2, axis=0)
            acc = inc - np.sum(np.abs(b) ** 2, axis=0)
            valid &= port["power_wave_valid"][:][:, indices].all(axis=0)
            if port.attrs.get("IsSource", False):
                # Use the incident spectrum over the full excitation band. An
                # NTFF request can be a single bin at a source-spectrum zero.
                if "incident_valid" in port:
                    modes = np.asarray(port.attrs.get("ModeIndices", [1]))
                    driven = np.isin(modes, port.attrs.get("ExcitationModes", modes))
                    valid &= (
                        port["incident_valid"][:]
                        .reshape(-1, len(band))[driven][:, indices]
                        .all(axis=0)
                    )
                elif "power_wave_valid_S" in port:
                    valid &= port["power_wave_valid_S"][:][:, indices].all(axis=0)
            else:
                # A passive modal termination can absorb accepted power but
                # supplies no external illumination to the antenna.
                inc = np.zeros_like(inc)
        else:
            network = "Inetwork" in port
            i = -port["Inetwork"][:] if network else port["Itotal"][:]
            v = port["Vtotal"][: len(i)]
            t = port["time"][:]
            V, I = engineering_dft(np.column_stack((v, i)), frequencies, t[1] - t[0]).T
            z = port.attrs["ReferenceImpedance"]
            inc = np.abs(V + z * I) ** 2 / (8 * z)
            acc = 0.5 * (V * I.conj()).real
            if network and not port.attrs.get("WaveformID", ""):
                inc = np.zeros_like(inc)
            elif "Vincident_spectrum" in port:
                peak = np.max(np.abs(port["Vincident_spectrum"][:]), initial=0.0)
                if peak > 0:
                    valid &= np.abs((V + z * I) / 2) >= 0.01 * peak
        incident.append(inc)
        accepted.append(acc)
    if not incident or len(set(association.port_ids)) != len(incident):
        raise ValueError("DGTD antenna normalization requires a nonempty list of distinct ports")
    inc = np.sum(incident, axis=0)
    peak = np.max(inc, initial=0.0)
    valid &= (inc > 0) & (inc >= peak * 1e-4)
    return inc, np.sum(accepted, axis=0), valid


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
        other_sources=False,
        incident_floor_db=-40.0,
        nthreads=1,
    ):
        self.nthreads = nthreads

        def named(kind):
            result = {}
            for obj in children:
                if isinstance(obj, kind):
                    validate_identifier(kind.__name__, obj.ID)
                    if obj.ID in result:
                        raise ValueError(f"Duplicate {kind.__name__} ID {obj.ID}")
                    result[obj.ID] = obj
            return result

        surfaces, self.transforms = named(NTFFSurface), named(NTFFFrequencyTransform)
        self.monitors, self.requests = {}, {}
        for key, transform in self.transforms.items():
            if transform.surface_id not in surfaces:
                raise ValueError(f"Unknown DGTD NTFF surface {transform.surface_id}")
            self.monitors[key] = _SurfaceDFT(
                op, surfaces[transform.surface_id], transform, dt, steps, incident, pml_nodes
            )
            self.requests[key] = []
        self.associations = {}
        for obj in children:
            if isinstance(obj, (NTFFFarField, NTFFFarFieldArray, NTFFAntennaPorts)):
                if obj.transform_id not in self.requests:
                    raise ValueError(f"Unknown DGTD NTFF transform {obj.transform_id}")
                if isinstance(obj, NTFFAntennaPorts):
                    if obj.transform_id in self.associations:
                        raise ValueError("Duplicate antenna port association for DGTD NTFF")
                    self.associations[obj.transform_id] = obj
                else:
                    if "rcs" in (obj.outputs or ()) and (
                        len(incident) != 1
                        or self.monitors[obj.transform_id].incident is None
                        or other_sources
                    ):
                        raise ValueError(
                            "DGTD RCS requires exactly one enclosed TF/SF source and no other excitation"
                        )
                    self.requests[obj.transform_id].append(obj)
        self.incident_floor_db = incident_floor_db
        self.single_source = len(incident) == 1 and not other_sources
        self.active = bool(self.monitors)

    def record(self, fields, t):
        for monitor in self.monitors.values():
            monitor.record(fields, t)

    def write(self, h5, selections=()):
        embedded = {}
        selected = {(s.transform_id, s.output_id): s.key for s in selections}
        for key, monitor in self.monitors.items():
            transform = self.transforms[key]
            group = h5.require_group(f"ntff/{transform.surface_id}/frequency/{key}")
            group["frequencies"] = monitor.frequencies
            group.attrs["window"] = transform.window
            group.attrs["formulation"] = "equivalent_current"
            group.attrs["solver"] = "DGTD"
            group.attrs["wave_speed"] = monitor.speed
            group.attrs["impedance"] = monitor.impedance
            if hasattr(monitor.total, "validate"):
                monitor.total.validate()
            device_evaluate = getattr(monitor.total, "evaluate", None)
            if device_evaluate is None or transform.save_surface_dft:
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
                # A weak single requested bin still needs a full-band reference.
                fft = monitor.dt * np.fft.rfft(samples * monitor.window, n=4 * len(times))
                peak = max(abs(fft).max() ** 2, incident_power.max())
                if not np.isfinite(peak) or not np.isfinite(incident_power).all():
                    raise FloatingPointError("Nonfinite DGTD incident spectrum")
                with np.errstate(divide="ignore"):
                    relative_db = (
                        10 * np.log10(incident_power / peak)
                        if peak > 0
                        else np.full_like(incident_power, -np.inf)
                    )
                valid = (relative_db >= self.incident_floor_db) & self.single_source
                group["incident_relative_power_db"] = relative_db
                group["rcs_valid"] = valid
                group.attrs["rcs_incident_floor_db"] = self.incident_floor_db
                group.attrs["incident_peak_spectral_power"] = peak
                group["incident_electric"] = spectrum[:, None] * wave.electric
                group["incident_electric"].attrs["position"] = reference
            port_power = None
            if key in self.associations:
                if transform.window != "rectangular":
                    raise ValueError(
                        "DGTD antenna power normalization requires a rectangular DFT window"
                    )
                port_power = _port_power(h5, self.associations[key], monitor.frequencies)
            if transform.save_surface_dft:
                for name in (
                    "positions",
                    "normals",
                    "area_weights",
                    "electric_current",
                    "magnetic_current",
                ):
                    group.require_group("surface_dft")[name] = getattr(currents, name)

            def evaluate(theta, phi):
                directions = spherical_directions(theta, phi, degrees=True)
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
                return directions, electric

            power = None
            for i, request in enumerate(self.requests[key], start=1):
                theta, phi = request._angles(np.float64)
                directions, electric = evaluate(theta, phi)
                magnetic = np.cross(directions, electric) / monitor.impedance
                fields = {}
                for label, values in (("E", electric), ("H", magnetic)):
                    spherical = project_cartesian_to_spherical(values, theta, phi, degrees=True)
                    for j, component in enumerate(("r", "theta", "phi")):
                        fields[label + component] = spherical[:, :, j]
                        fields[label + "xyz"[j]] = values[:, :, j]
                intensity = radiation_intensity(electric, theta, phi, monitor.impedance)
                fields["radiation_intensity"] = intensity
                outputs = request.outputs or ("Etheta", "Ephi")
                if "rcs" in outputs:
                    fields["rcs"] = (
                        8
                        * np.pi
                        * monitor.impedance
                        * intensity
                        / np.where(valid, incident_power, np.nan)[:, None]
                    )
                ident = validate_identifier("DGTD NTFF far field", request.ID or f"ff{i}")
                far = group.create_group(f"far_field/{ident}")
                far["theta"], far["phi"], far["directions"] = theta, phi, directions
                far.attrs["range_normalized"] = True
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
                metrics = {
                    "gain",
                    "gain_dbi",
                    "realized_gain",
                    "realized_gain_dbi",
                    "radiation_efficiency",
                    "total_efficiency",
                }
                selection = selected.get((key, ident))
                if selection is not None or (metrics | {"directivity", "directivity_dbi"}) & set(
                    outputs
                ):
                    if power is None:
                        radius = np.max(np.linalg.norm(monitor.xyz - monitor.origin, axis=1))
                        quad = spherical_quadrature(
                            radius, 2 * np.pi * max(monitor.frequencies) / monitor.speed, float
                        )
                        _, e = evaluate(quad.theta, quad.phi)
                        power = (
                            radiation_intensity(e, quad.theta, quad.phi, monitor.impedance)
                            @ quad.weights
                        )
                    if selection is not None:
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
                            impedance=monitor.impedance,
                            theta_order=quad.theta_order,
                            phi_order=quad.phi_order,
                            enclosure_radius=radius,
                            valid=np.logical_and.reduce(
                                [np.isfinite(w).all(axis=1) for w in waves]
                            ),
                        )
                    far["radiated_power"] = power
                    fields["directivity"], fields["directivity_dbi"] = directivity_from_intensity(
                        intensity, power
                    )
                if metrics & set(outputs):
                    if port_power is None:
                        raise ValueError("DGTD gain and efficiency require NTFFAntennaPorts")
                    inc, acc, valid = port_power
                    powers = far.require_group("port_power")
                    powers["incident_power"], powers["accepted_power"] = inc, acc
                    for label, efficiency, denominator in (
                        ("gain", "radiation_efficiency", acc),
                        ("realized_gain", "total_efficiency", inc),
                    ):
                        significant = np.max(np.abs(denominator), initial=0) * 1e-12
                        mask = valid & np.isfinite(denominator) & (denominator > significant)
                        usable = np.where(mask, denominator, np.nan)
                        fields[label], fields[label + "_dbi"] = directivity_from_intensity(
                            intensity, usable
                        )
                        fields[efficiency] = power / usable
                        powers[label + "_valid"] = mask
                for name in outputs:
                    if name not in fields:
                        raise ValueError(f"Unsupported native DGTD NTFF output {name!r}")
                    far.require_group("fields")[name] = fields[name]
        if embedded.keys() != set(selected.values()):
            raise ValueError(
                "Each embedded far-field selection must identify a DGTD far-field request"
            )
        return embedded
