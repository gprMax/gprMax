"""Radiation and finite-distance observers on a box cutting a tetrahedral DG mesh."""

from functools import lru_cache
from itertools import combinations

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
    SPHERICAL_OUTPUTS,
    validate_identifier,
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
    NTFFFrequencyTransform,
    NTFFLayeredBackground,
    NTFFLayeredFrequencyTransform,
    NTFFLayeredTimeTransform,
    NTFFSurface,
    _ksir_outputs,
)

from . import ksir, layered_ntff
from .radiation_sources import active_drives, check_enclosure
from .geometry import control_points, reference_points
from .saved_ntff import write_conventions
from .symmetry import Completion
from .time_ntff import compile_observers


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
                    # Roundoff at a shared box edge can create an extra sliver
                    # on the wrong owner. Use the plane tolerance on all axes.
                    poly[np.abs(poly[:, ax] - bound) < eps, ax] = bound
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

    def __init__(
        self, op, surface, pml_nodes=(), *, derivative=False, medium=None, trace="interior"
    ):
        self.images = Completion(surface, getattr(op, "symmetry_planes", ()), medium)
        self.surface = surface = self.images.completed
        self.medium = medium
        self.omitted = surface.omit_faces
        self.xyz, self.normals, self.area, owners, self.basis = _surface_rule(
            op, self.images.physical
        )
        elements, self.rows = np.unique(owners, return_inverse=True)
        if np.intersect1d(elements, np.asarray(pml_nodes, dtype=int) // op.n).size:
            raise ValueError("DGTD NTFF traces overlap a domain or port backing PML element")
        media = op.medium[elements]
        bulk = getattr(op, "bulk", None)
        if medium is None:
            if bulk is not None and np.any(bulk.special[elements]):
                raise ValueError("DGTD NTFF traces require an isotropic nondispersive exterior")
            if np.any(media[:, 2:4]) or not np.all(media == media[0]):
                raise ValueError("DGTD NTFF surface must be in one lossless medium")
        if medium is not None or not surface.omit_faces:
            walls = op.scatterer_vertices
            if medium is not None and medium.termination is not None:
                ax = "xyz".index(medium.axis)
                walls = walls[walls[:, ax] != medium.termination.position]
            if np.any((walls <= surface.lower_bound) | (walls >= surface.upper_bound)):
                raise ValueError(
                    "A closed DGTD NTFF surface must strictly enclose all physical PEC, PMC and SIBC faces"
                )
            physical = control_points(op, slice(op.physical_count))
            outside = np.any(
                (physical < surface.lower_bound) | (physical > surface.upper_bound), axis=(1, 2)
            )
            if medium is not None:
                layered_ntff.check_trace(op, self, owners, outside, physical)
            elif not np.all(op.medium[: op.physical_count][outside] == media[0]) or (
                bulk is not None and np.any(bulk.special[: op.physical_count][outside])
            ):
                raise ValueError(
                    "A closed homogeneous DGTD NTFF box must enclose all material contrasts"
                )
        self.speed = np.sqrt(media[0, 0] * media[0, 1])
        self.impedance = media[0, 4]
        self.upwind = None
        if trace == "upwind":
            from .upwind_ntff import UpwindTrace

            self.upwind = UpwindTrace(op, owners, self.xyz, self.normals, self.basis, pml_nodes)
            self.indices = self.rows = self.basis = None
        else:
            indices = elements[:, None] * op.n * 6 + np.arange(op.n * 6)
            self.indices = indices.ravel().astype(np.int32)
        self.n = op.n
        self.origin = (
            (np.asarray(surface.lower_bound) + surface.upper_bound) / 2
            if surface.origin is None
            else np.asarray(surface.origin)
        )
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("DGTD NTFF origin must contain three finite coordinates")
        self.derivative = None
        if derivative:
            if self.omitted:
                raise ValueError("DGTD KSIR requires a closed integration surface")
            self.derivative = ksir.normal_weights(op, owners, self.xyz, self.basis, self.normals)
        self.images.geometry(self)


class _SurfaceDFT(_SurfaceTrace):
    def __init__(
        self, op, surface, transform, dt, steps, incident=(), pml_nodes=(), medium=None,
        trace="interior",
    ):
        self.ksir = type(transform) is KSIRFrequencyTransform
        if trace == "upwind" and type(transform) is not NTFFFrequencyTransform:
            raise ValueError("Upwind NTFF requires a homogeneous equivalent-current transform")
        super().__init__(op, surface, pml_nodes, derivative=self.ksir, medium=medium, trace=trace)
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
        enclosed = [
            i
            for i, wave in enumerate(incident)
            if getattr(wave, "active", True)
            and np.all(np.asarray(surface.lower_bound) < wave.lo)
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
        self.incident = incident[index] if index is not None and medium is None else None
        if getattr(self.incident, "profile", None) is not None:
            raise ValueError("RCS normalization requires lossless homogeneous illumination")
        self.dt = dt
        # A long convergence cap need not allocate a vector of identical
        # weights. Keep slicing and incident-spectrum normalization unchanged.
        if transform.window.lower() in ("rectangular", "boxcar", "none"):
            self.window = np.broadcast_to(np.float64(1), (steps,))
        else:
            self.window = _window(transform.window, steps, np.float64)
        self.total = None
        self.kernel = None

    def record(self, fields, time):
        index = int(round(time / self.dt))
        # Accept samples at 0 ... (N-1)dt or dt ... Ndt, per caller.
        if self.total is None:
            self.offset = index
            if self.upwind is not None:
                self.total, self.kernel = self.upwind.bind(fields, len(self.frequencies))
            elif hasattr(fields, "bind_surface_dft"):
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
        if self.upwind is not None:
            return self.upwind.currents(self)
        if not self.images.active and hasattr(self.total, "currents"):
            return self.total.currents(self)
        (fields,) = ksir.trace_phasors(self, include_derivative=False)
        return EquivalentCurrentPhasors(
            self.xyz,
            self.normals,
            self.area,
            np.cross(self.normals, fields[:, :, 3:]),
            -np.cross(self.normals, fields[:, :, :3]),
        )


def _port_power(root, association, frequencies, *, floor_db=-40.0):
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
                f"frills/{identifier}",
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
                    valid &= np.abs((V + z * I) / 2) >= 10 ** (floor_db / 20) * peak
        incident.append(inc)
        accepted.append(acc)
    if not incident or len(set(association.port_ids)) != len(incident):
        raise ValueError("DGTD antenna normalization requires a nonempty list of distinct ports")
    inc = np.sum(incident, axis=0)
    peak = np.max(inc, initial=0.0)
    valid &= (inc > 0) & (inc >= peak * 10 ** (floor_db / 10))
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
        waveforms=None,
        other_sources=False,
        incident_floor_db=-40.0,
        nthreads=1,
        trace="interior",
    ):
        self.nthreads = nthreads
        if trace not in ("interior", "upwind"):
            raise ValueError("Unknown DGTD NTFF trace")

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
                trace=trace,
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
                    if "rcs" in outputs and (
                        not self.single_source or monitor.incident is None or monitor.images.active
                    ):
                        raise ValueError(
                            "DGTD RCS requires exactly one enclosed TF/SF source and no other excitation"
                        )
                    requests[identifier] = theta, phi, outputs
        self.incident_floor_db = incident_floor_db
        for monitor in self.monitors.values():
            check_enclosure(monitor.surface, drives)

        def make_trace(surface, derivative, transform):
            medium = None if transform is None else time_media[transform.ID]
            trace = _SurfaceTrace(op, surface, pml_nodes, derivative=derivative, medium=medium)
            check_enclosure(trace.surface, drives)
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
            group.attrs["formulation"] = "ksir" if monitor.ksir else "equivalent_current"
            group.attrs["solver"] = "DGTD"
            if not monitor.ksir:
                group.attrs["trace"] = "upwind" if monitor.upwind is not None else "interior"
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
                traces = ksir.trace_phasors(monitor)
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
                valid = (relative_db >= floor) & self.single_source
                group["incident_relative_power_db"] = relative_db
                group["rcs_valid"] = valid
                group.attrs["rcs_incident_floor_db"] = floor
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
                if monitor.images.active:
                    # Every independent feed in the reduced model has one
                    # copy in each image. Preserve the per-bin validity mask.
                    incident, accepted, mask = port_power
                    n = monitor.images.count
                    port_power = n * incident, n * accepted, mask
            if transform.save_surface_dft:
                surface = group.create_group("surface_dft")
                surface["positions"] = monitor.xyz
                surface["normals"] = monitor.normals
                surface["area_weights"] = monitor.area
                if monitor.ksir:
                    surface["field"], surface["normal_derivative"] = traces
                    surface.attrs["components"] = np.asarray(
                        ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), "S2"
                    )
                else:
                    surface["electric_current"] = currents.electric_current
                    surface["magnetic_current"] = currents.magnetic_current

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
                far["theta"], far["phi"], far["directions"] = theta, phi, directions
                far.attrs["range_normalized"] = True
                if medium is not None:
                    far.attrs["normalization"] = "r * exp(+j*k_observation_halfspace*r) * field"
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
                metrics = {
                    "gain",
                    "gain_dbi",
                    "realized_gain",
                    "realized_gain_dbi",
                    "radiation_efficiency",
                    "total_efficiency",
                    "exterior_efficiency",
                }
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
                        power = quad_intensity @ quad.weights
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
                    far["radiated_power"] = power
                    fields["directivity"], fields["directivity_dbi"] = directivity_from_intensity(
                        intensity, power
                    )
                if metrics & set(outputs):
                    if port_power is None:
                        raise ValueError("DGTD gain and efficiency require NTFFAntennaPorts")
                    inc, acc, power_valid = port_power
                    powers = far.require_group("port_power")
                    powers["incident_power"], powers["accepted_power"] = inc, acc
                    for label, efficiency, denominator in (
                        ("gain", "radiation_efficiency", acc),
                        ("realized_gain", "total_efficiency", inc),
                    ):
                        significant = np.max(np.abs(denominator), initial=0) * 1e-12
                        mask = power_valid & np.isfinite(denominator) & (denominator > significant)
                        usable = np.where(mask, denominator, np.nan)
                        fields[label], fields[label + "_dbi"] = directivity_from_intensity(
                            intensity, usable
                        )
                        fields[efficiency] = power / usable
                        powers[label + "_valid"] = mask
                if exterior:
                    layered_ntff.write_exteriors(
                        far, outputs, medium, quad, quad_intensity, power, theta, phi, intensity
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
