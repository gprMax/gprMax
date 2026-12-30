"""DG modal port on a material-conformal triangular aperture."""

import numpy as np
from scipy import linalg, sparse

from gprMax.eigenmode_config import EigenmodeTrackingConfig

from .geometry import face_lifts, geometry_basis
from .modal_drives import base_samples
from .modal_drives import drive_signals as _drive_signals
from .native_pml import NativePML
from .native_ports import _lift, _Projection, _row, mode_indices
from .port_projection import trace_projection
from .port_verification import (
    VerificationMesh,
    padded_windows,
    refine_triangles,
    verify_frame,
    write_verification,
)
from .vector_modes import ApertureFEM, port_order


def _launch_section(op, k, f, lo, hi, direction, offset, tol):
    """Validate just the shielded section between two physical port cuts."""
    axis = np.flatnonzero(direction)[0]
    sign = direction[axis]
    shift = direction * offset
    end, _, _ = _trace(op, lo - shift, hi - shift, -direction, tol)
    axes = np.flatnonzero(hi > lo)
    neighbors = op.plus[:, :, 0] // op.n
    blocked = set(k).union(end)
    seen = set()
    pending = list(neighbors[k, f])
    while pending:
        elem = pending.pop()
        if elem in seen or elem in blocked or elem < 0:
            continue
        seen.add(elem)
        pending.extend(neighbors[elem])
    backing = np.array(sorted(seen))
    if not len(backing):
        raise ValueError("The launch and reference planes must enclose a feed section")
    back_xyz = (op.xyz if op.geometry_nodes is None else op.geometry_nodes)[backing]
    backing_faces = op.plus[backing, :, 0]
    exterior = backing_faces < 0
    if np.any(backing_faces[exterior] != -1):
        raise ValueError("Port launch section requires PEC or passive impedance conductor walls")
    if np.any((back_xyz[:, :, axis] - lo[axis]) * sign > tol) or np.any(
        (back_xyz[:, :, axes] < lo[axes] - tol) | (back_xyz[:, :, axes] > hi[axes] + tol)
    ):
        raise ValueError("Port launch section must be a straight shielded feed")
    validate_uniform_backing(op, k, f, backing, axis)
    return np.union1d(backing, end)


def validate_uniform_backing(op, owners, faces, backing, axis):
    """A straight extruded material cross section can jump only across longitudinal faces."""
    laws = op.bulk.law_ids
    opposite = op.plus[owners, faces, 0] // op.n
    if np.any(opposite < 0) or np.any(laws[owners] != laws[opposite]):
        raise ValueError("Port material cross section changes at the reference plane")
    other = op.plus[backing, :, 0] // op.n
    internal = (other >= 0) & np.isin(other, backing)
    jump = laws[backing, None] != laws[np.maximum(other, 0)]
    rows, faces = np.nonzero(internal & jump)
    cells = np.asarray(backing)[rows]
    axial = np.abs(op.faces[cells, faces, axis])
    curved = getattr(op, "curved", None)
    if curved is not None:
        # A face can bow along the guide even when its three corners lie
        # in a longitudinal plane.
        ids = curved.lookup[cells]
        mask = ids >= 0
        normals = curved.normals[ids[mask], faces[mask], :, axis]
        axial[mask] = np.maximum(axial[mask], np.abs(normals).max(axis=1))
    if np.any(axial > 1e-8):
        raise ValueError("Port backing requires an axially uniform material cross section")


def _rim_laws(op, faces, ids, axis, window=None, *, matched_sign=None):
    """Identify conducting sidewalls longitudinal to the port at each rim edge."""
    pairs = [[0, 1], [1, 2], [2, 0]]
    edges, counts = np.unique(
        np.sort(faces[:, pairs].reshape(-1, 2), axis=1), axis=0, return_counts=True
    )
    rim = {tuple(edge): {} for edge in edges[counts == 1]}
    fv = np.array([np.delete(np.arange(4), j) for j in range(4)])
    # A cylindrical conductor is faceted independently above and below the cut.
    # Its facet normal can have an axial component even on a straight guide.
    # Select walls by their shared rim edges and exclude coplanar end caps.
    plane = op.vertices[ids[0], axis]
    tol = np.ptp(op.vertices[ids], axis=0).max() * 1e-8
    wk, wf = np.nonzero(np.isin(op.plus[:, :, 0], (-1, -2)))
    triangles = op.tets[wk[:, None], fv[wf]]
    side = np.max(np.abs(op.vertices[triangles, axis] - plane), axis=1) > tol
    if matched_sign is not None:
        # The matched extension replaces the physical rear trace. Only its
        # walls and the device side may contribute an aperture rim law.
        outward = matched_sign * (op.vertices[triangles, axis] - plane)
        side &= (wk >= op.physical_count) | (outward.max(axis=1) > tol)
    for k, f, triangle in zip(wk[side], wf[side], triangles[side]):
        for edge in np.sort(triangle[pairs], axis=1):
            key = tuple(edge)
            if key not in rim:
                continue
            if op.plus[k, f, 0] == -2:
                rim[key]["pmc"] = "pmc"
                continue
            offset = op.wall[k, f, 0]
            if offset in op.dynamic_laws:
                law = op.dynamic_laws[offset][0]
                rim[key][law.model_hash] = law
            else:
                resistance = op.wall_coeff[offset] if offset >= 0 else 0.0
                rim[key][resistance] = resistance or None
    result = {}
    for edge, laws in rim.items():
        if window is not None and not laws:
            # The finite mode window is an artificial PEC truncation. The
            # spatial operator has no corresponding sidewall on these edges.
            coords = op.vertices[list(edge)]
            if any(np.any(np.all(np.abs(coords - bound) <= tol, axis=0) & (np.arange(3) != axis))
                   for bound in window):
                continue
        if len(laws) != 1:
            raise ValueError(
                "Aperture rim must continue into one PEC, PMC or impedance sidewall on both sides"
            )
        law = next(iter(laws.values()))
        if law is not None:
            result[tuple(np.searchsorted(ids, edge))] = law
    return result


def _trace(op, lo, hi, direction, tol, elements=None):
    k, f = np.nonzero((op.plus[:, :, 0] >= 0) & (op.faces[:, :, :3] @ direction < -1 + 1e-8))
    keep = k < op.physical_count if elements is None else np.isin(k, elements)
    k, f = k[keep], f[keep]
    face_vertices = np.array([np.delete(np.arange(4), i) for i in range(4)])
    triangles = op.tets[k[:, None], face_vertices[f]]
    xyz = op.vertices[triangles]
    inside = np.all((xyz >= lo - tol) & (xyz <= hi + tol), axis=(1, 2))
    if not np.any(inside):
        raise ValueError("Vector FEM port requires a conformal interior plane through the guide")
    return k[inside], f[inside], triangles[inside]


def _face_nodes(op, elements, faces, axis, plane, tol):
    if op.geometry_nodes is None:
        return None
    nodes = op.geometry_nodes[elements[:, None], geometry_basis(op.geometry_order).faces[faces]]
    if np.max(abs(nodes[..., axis] - plane)) > tol:
        raise ValueError("The entire curved DG port cross section must lie in the port plane")
    return nodes


def _window_edges(op, triangles, axes, lo, hi, tol):
    """Require every side of the artificial truncation to lie on the mesh."""
    xyz = op.vertices[triangles]
    touches = []
    for axis in axes:
        for end in (lo[axis], hi[axis]):
            incident = np.abs(xyz[..., axis] - end) <= tol
            if not np.any(incident.sum(axis=1) >= 2):
                raise ValueError("Open DG port needs conformal 25% and 50% wider windows inside the domain")
            touches.append(incident.any(axis=1))
    return np.logical_or.reduce(touches)


def _trace_cells(op, cells, faces):
    opposite = op.plus[cells, faces, 0] // op.n
    if np.any(op.bulk.law_ids[cells] != op.bulk.law_ids[opposite]):
        raise ValueError("A port needs matching material across its full reference cut")
    return np.union1d(cells, opposite)


def _window_check(name, op, k, faces, lower, upper, direction, tol, axes, axis, order):
    cells, normal, triangles = _trace(op, lower, upper, direction, tol)
    ids, conn = np.unique(triangles, return_inverse=True)
    rim = _rim_laws(op, triangles, ids, axis, (lower, upper))
    nodes = _face_nodes(op, cells, normal, axis, lower[axis], tol)
    crop = np.searchsorted(cells, k)
    if np.any(crop >= len(cells)) or not np.array_equal(triangles[crop], faces):
        raise ValueError("Open DG aperture verification requires nested conformal cuts")
    profile = None
    if np.any(op.bulk.special[cells]):
        def profile(frequency):
            eps, mu = op.bulk.frequency_tensors(cells, frequency)
            return eps[:, [*axes, axis]], mu[:, [*axes, axis]]

    trial = ApertureFEM(
        op.vertices[ids][:, axes], conn.reshape(-1, 3), op.medium[cells], op.ref.triangle.nodes,
        order=order, symmetry=None, wall_impedances=rim, frequency_tensors=profile,
        geometry=None if nodes is None else nodes[..., axes],
    )
    edge = _window_edges(op, triangles, axes, lower, upper, tol)
    return VerificationMesh(name, trial, crop=crop, edge=edge), _trace_cells(op, cells, normal)


class _PortGeometry:
    """Resolve a domain cut or a matched extension before selecting the time step."""

    def __init__(self, op, p):
        self.corners = np.asarray((p["p1"], p["p2"]), dtype=float)
        if self.corners.shape != (2, 3) or not np.isfinite(self.corners).all():
            raise ValueError("Vector port requires two finite three-dimensional corners")
        lo, hi = self.corners.min(axis=0), self.corners.max(axis=0)
        normal_axes = np.flatnonzero(lo == hi)
        self.direction = p["direction"]
        if len(normal_axes) != 1 or self.direction not in ("+", "-"):
            raise ValueError("Vector port requires an axis-aligned aperture and signed direction")
        axis = normal_axes[0]
        self.axis = axis
        sign = 1 if self.direction == "+" else -1
        direction = np.eye(3)[axis] * sign
        tol = np.max(hi - lo) * 1e-8
        self.virtual_guide = guide = op.virtual_guides.get(int(p["port"]))
        if guide is None:
            # An inline cut samples the physical domain. Its outer walls,
            # absorbers and any devices beyond the feed remain untouched.
            self.reference = _trace(op, lo, hi, direction, tol)
            k, f, _ = self.reference
            self.elements = _trace_cells(op, k, f)
            self.launch_offset = float(p.get("launch_offset", 0))
            if self.launch_offset and not p.get("open_aperture"):
                section = _launch_section(op, k, f, lo, hi, direction, self.launch_offset, tol)
                self.elements = np.union1d(self.elements, section)
            self.pml = NativePML(op, np.zeros((2, 3)))
            return
        k, f, faces = guide.reference
        backing = guide.elements
        width = guide.spacing * guide.pml
        self.launch_offset = guide.spacing * (guide.length - guide.pml - guide.clearance)
        if width + self.launch_offset >= np.ptp(op.xyz[backing, :, axis]) + tol:
            raise ValueError("Port launch plane must lie between the reference plane and its PML")
        widths = np.zeros((2, 3))
        widths[int(sign < 0), axis] = width
        self.reference = k, f, faces
        self.elements = backing
        profiles = getattr(op, "pml_profiles", None)
        options = {} if profiles is None else {"profile": profiles.port(int(p["port"]))}
        self.pml = NativePML(op, widths, elements=backing, **options)


def backing_profile(op, objects, *, protect_apertures=False):
    """Peak directional damping per element and the guide synchronization mask."""
    peak = np.zeros(op.k)
    fast = np.zeros(op.k, bool)
    for obj in objects:
        if type(obj).__name__ == "EigenmodePort":
            layout = _PortGeometry(op, obj.kwargs)
            np.maximum(peak, layout.pml.peak, out=peak)
            fast[layout.elements] = True
            fast[layout.reference[0]] = True
            if protect_apertures and obj.kwargs.get("open_aperture"):
                # An open port has no backing volume. Reserve both traces
                # of the aperture, its verification cuts and any launch
                # sheet, even before the first excitation in a port study.
                lo, hi = np.sort(layout.corners, axis=0)
                sign = 1 if layout.direction == "+" else -1
                direction = np.eye(3)[layout.axis] * sign
                tol = np.max(hi - lo) * 1e-8
                k, f, _ = layout.reference
                fast[_trace_cells(op, k, f)] = True
                for _, lower, upper in padded_windows(lo, hi):
                    k, f, _ = _trace(op, lower, upper, direction, tol)
                    fast[_trace_cells(op, k, f)] = True
                if layout.launch_offset:
                    shift = layout.launch_offset * direction
                    k, f, _ = _trace(op, lo - shift, hi - shift, direction, tol)
                    fast[_trace_cells(op, k, f)] = True
    return peak, fast


def _factor_rows(rows):
    """Store independent real aperture functionals, allowing complex frequency-dependent profiles."""
    matrix = sparse.vstack(rows, format="csr")
    cols = np.unique(matrix.indices)
    local = matrix[:, cols].toarray()
    real = np.concatenate((local.real, local.imag))
    norms = np.linalg.norm(real, axis=1)
    # Preserve the relative accuracy of weak functionals and E/H with different units.
    scaled = real / np.where(norms > 0, norms, 1)[:, None]
    _, r, piv = linalg.qr(scaled.T, pivoting=True, mode="economic")
    diag = abs(r.diagonal())
    rank = np.count_nonzero(diag > diag.max(initial=0) * 1e-11)
    if not rank:
        raise ValueError("Port fields have zero aperture rank")
    basis = scaled[piv[:rank]]
    coeff = np.empty((len(scaled), rank))
    coeff[piv] = linalg.solve_triangular(r[:rank, :rank], r[:rank]).T
    coeff *= norms[:, None]
    n = len(rows)
    return [_row(cols, row, matrix.shape[1]) for row in basis], coeff[:n] + 1j * coeff[n:]


def _power_and_duals(e, h, mass):
    """Normalize traces and construct the reciprocal (unconjugated) modal projectors."""

    def reaction(a, b):
        return np.einsum("mfq,nfq->mn", a[..., 0], (mass @ b)[..., 1]) - np.einsum(
            "mfq,nfq->mn", a[..., 1], (mass @ b)[..., 0]
        )

    flux = reaction(e, h.conj()).diagonal().copy()
    transporting = flux.real > 1e-7 * abs(flux)
    norm = np.sqrt(0.5 * np.where(transporting, flux.real, abs(flux)))
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("Singular modal flux near cutoff; move the port frequency")
    e, h = e / norm[:, None, None, None], h / norm[:, None, None, None]
    gram = reaction(e, h)
    if np.linalg.cond(gram) > 1e10:
        raise ValueError(
            "Ill-conditioned reciprocal port basis; refine the aperture or move the frequency"
        )
    inverse = np.linalg.inv(gram)
    # V_j = integral Eobs x Hdual_j, I_j = integral Edual_j x Hobs.
    hdual = np.einsum("ji,ifqd->jfqd", inverse.T, h)
    edual = np.einsum("ji,ifqd->jfqd", inverse, e)
    edual, hdual = (edual[..., ::-1] * [-1, 1], hdual[..., ::-1] * [1, -1])
    power = reaction(e, h.conj())
    diagonal = np.diag(power)
    impedance = np.einsum("mfqd,mfqd->m", e.conj(), mass @ e) / diagonal.conj()
    orthogonal = np.max(abs(power - np.diag(diagonal)), axis=1) < 1e-6 * abs(diagonal)
    valid_power = transporting & orthogonal & (abs(diagonal.imag) < 1e-6 * abs(diagonal))
    return e, h, hdual, edual, impedance, valid_power


def _sheet_lift(op, axes, direction, sign, launches, e, h, size):
    drive = None
    for side, k, f, evaluate in launches:
        et = np.zeros((len(k), op.nf, 3), complex)
        ht = np.zeros_like(et)
        et[:, :, axes], ht[:, :, axes] = evaluate(e), sign * evaluate(h)
        medium = op.medium[k]
        impedance = medium[:, None, 4:5]
        # Apply only the cross-field jumps on centered faces. Upwind traces
        # also include tangential jump penalties on both launch faces.
        centered = op.wall[k, f, 0, None, None] < 0
        penalty = ~centered
        ht_cross = np.cross(ht, direction)
        dq = 0.5 * (penalty * side * et / impedance + ht_cross)
        de = 0.5 * np.cross(direction, et + penalty * side * impedance * ht_cross)
        profiles = np.concatenate((medium[:, None, 0:1] * dq, medium[:, None, 1:2] * de), axis=-1)
        # The Verlet material solve applies the directional inverse mass
        # after the sheet has been added to the scalar Maxwell rate.
        if getattr(op, "bulk", None) is not None and not np.any(centered):
            profiles = op.bulk.inverse_mass(k)[:, None, :] * np.concatenate((dq, de), axis=-1)
        lifted = face_lifts(op, k, f) @ profiles
        dest = 6 * (k[:, None] * op.n + np.arange(op.n))
        row = _row(dest[:, :, None] + np.arange(6), lifted, size)
        drive = row if drive is None else drive + row
    return drive


def _launch_channel(frame, electric, magnetic, mode, offset):
    """Back-propagate relative phases to launch a pure channel at the reference cut.

    The common phase and loss of the reference root are measured with the
    incident wave. Only compensate differential delay and loss in a mixed block.
    """
    group = next((g for g in frame.groups if mode in g), None)
    if group is None:
        return electric[mode], magnetic[mode]
    ids = list(group)
    transform = frame.transform[np.ix_(ids, ids)]
    phase = np.exp(1j * (frame.beta[ids] - frame.beta[mode]) * offset)
    amplitudes = np.linalg.solve(transform, phase * transform[:, ids.index(mode)])
    return (
        np.einsum("i,ifqd->fqd", amplitudes, electric[ids]),
        np.einsum("i,ifqd->fqd", amplitudes, magnetic[ids]),
    )


def _refine_anchors(frequencies, solve, profile, config, ntrack):
    """Track in frequency order and test linear interpolation of both launch fields.

    Re-track the upper half after subdivision because a new predecessor can
    change the modal assignment. Keep every accepted midpoint in the launch
    basis. Only explicitly requested frequencies get measurement rows.
    """

    def interval(left, high, depth):
        low = left[0].frequency
        mid = (low + high) / 2
        if not low < mid < high:
            raise ValueError("Vector port midpoint cannot be resolved in floating point")
        middle = solve(mid, left[0])
        if np.min(middle.overlap[:ntrack]) >= config.tracking_overlap:
            right = solve(high, middle)
            if np.min(right.overlap[:ntrack]) >= config.tracking_overlap:
                center, end = profile(middle), profile(right)
                residual = center - (left[1] + end) / 2
                error = np.linalg.norm(residual, axis=-1) / np.maximum(
                    np.linalg.norm(center, axis=-1), np.finfo(float).tiny
                )
                if np.max(error) <= config.midpoint_tolerance:
                    yield middle
                    yield right
                    return right, end
        if depth >= config.max_depth or (high - low) / high <= config.min_relative_step:
            raise ValueError(
                f"Vector port midpoint refinement unresolved in [{low:g}, {high:g}] Hz"
            )
        left = yield from interval(left, mid, depth + 1)
        return (yield from interval(left, high, depth + 1))

    first = solve(frequencies[0], None)
    left = first, profile(first)
    yield first
    for high in frequencies[1:]:
        left = yield from interval(left, high, 0)


class VectorPort:
    mode_name = "vector_FEM"

    def __init__(
        self,
        obj,
        drives,
        band,
        op,
        backend,
        state,
        rhs,
        dt,
        iterations,
        waveforms,
        *,
        fields_only=False,
    ):
        p = obj.kwargs
        self.number, self.band = int(p["port"]), band
        self.indices = mode_indices(p["modes"])
        self.drives = drives or ()
        if any(d.mode not in self.indices for d in self.drives):
            raise ValueError("Native DG waveguide excitation requires a mode included at the port")
        layout = _PortGeometry(op, p)
        self.corners, self.direction = layout.corners, layout.direction
        self.virtual_guide = guide = layout.virtual_guide
        self.pml, self.launch_offset = layout.pml, layout.launch_offset
        k, f, faces = layout.reference
        axis = layout.axis
        axes = [(axis + 1) % 3, (axis + 2) % 3]
        self.normal = "xyz"[axis]
        sign = 1 if self.direction == "+" else -1
        direction = np.eye(3)[axis] * sign
        lo, hi = np.sort(self.corners, axis=0)
        tol = np.max(hi - lo) * 1e-8
        law_ids = op.bulk.law_ids
        ids, conn = np.unique(faces, return_inverse=True)
        self.open_aperture = p.get("open_aperture", False)
        self.verification = p.get("verification", "fast")
        self.checks = []
        wall_laws = _rim_laws(
            op, faces, ids, axis, (lo, hi) if self.open_aperture else None,
            matched_sign=sign if guide is not None else None,
        )
        bulk = getattr(op, "bulk", None)
        frequency_tensors = None
        if bulk is not None and np.any(bulk.special[k]):

            def frequency_tensors(frequency):
                eps, mu = bulk.frequency_tensors(k, frequency)
                return eps[:, [*axes, axis]], mu[:, [*axes, axis]]

        self.element_order = port_order(p.get("element_order", "auto"), op.ref.order)
        self.mode_solver = p.get("mode_solver", "cpu")
        nodes_xyz = _face_nodes(op, k, f, axis, lo[axis], tol)
        cut = None if nodes_xyz is None else nodes_xyz[..., axes]
        fem = ApertureFEM(
            op.vertices[ids][:, axes],
            conn.reshape(-1, 3),
            op.medium[k],
            op.ref.triangle.nodes,
            order=self.element_order,
            symmetry=p.get("symmetry", "auto"),
            wall_impedances=wall_laws,
            frequency_tensors=frequency_tensors,
            geometry=cut,
        )
        checks, edge = [], None
        if self.verification == "full":
            checks.append(refine_triangles(fem, op.vertices[ids][:, axes], wall_laws, cut))
        # A physical port samples both sides even when this case is passive.
        # An auxiliary guide has its own PML, separate from the domain.
        self.elements = layout.elements if guide is None else np.unique(k)
        if self.open_aperture:
            edge = (fem.mass, _window_edges(op, faces, axes, lo, hi, tol))
            for name, lower, upper in padded_windows(lo, hi):
                trial, cells = _window_check(
                    name, op, k, faces, lower, upper, direction, tol, axes, axis, self.element_order
                )
                checks.append(trial)
                self.elements = np.union1d(self.elements, cells)
        self.geometry_order = op.geometry_order
        self.mode_unknowns = len(fem.free)
        self.transverse_unknowns = int(np.searchsorted(fem.free, fem.ne))
        # Keep the launch section on the same clock when a study changes drives.
        self.backing_elements = layout.elements
        mass = fem.mass
        nodes = 6 * (k[:, None] * op.n + op.ref.faces[f])
        launches = []
        if self.drives:
            shift = self.launch_offset * direction
            for side in (1, -1):
                lk, lf, lt = _trace(
                    op,
                    lo - shift,
                    hi - shift,
                    side * direction,
                    tol,
                    guide.elements if guide is not None else None,
                )
                launch = _face_nodes(op, lk, lf, axis, lo[axis] - shift[axis], tol)
                evaluate, (target, source) = trace_projection(
                    op, faces, lt, axes, cut, None if launch is None else launch[..., axes]
                )
                if np.any(law_ids[lk[target]] != law_ids[k[source]]):
                    raise ValueError(
                        "Material cross section differs between mode and launch planes"
                    )
                launches.append((side, lk, lf, evaluate))
                self.elements = np.union1d(self.elements, lk)
        freq = np.asarray(band.dft_frequencies)
        extra = p.get("anchors", "auto")
        if isinstance(extra, str):
            if extra != "auto":
                raise ValueError("Vector port anchors must be auto or frequencies in the band")
            extra = []
        extra = np.atleast_1d(extra).astype(float)
        if extra.ndim != 1 or not np.isfinite(extra).all():
            raise ValueError("Expected a finite list of vector port anchor frequencies")
        # The same nominal frequency can be entered in GHz and generated
        # independently by linspace. Do not try to bisect a one-ULP interval.
        for j, hz in enumerate(extra):
            nearest = freq[np.argmin(abs(freq - hz))]
            if abs(nearest - hz) <= 8 * np.spacing(nearest):
                extra[j] = nearest
        if np.any((extra < band.fmin) | (extra > band.fmax)):
            raise ValueError("Vector port tracking anchors must lie inside the measurement band")
        frequencies = np.union1d(freq, extra)
        config = EigenmodeTrackingConfig.from_value(p.get("tracking_config"))
        controls = {
            "midpoint_refinement",
            "midpoint_tolerance",
            "residual_tolerance",
            "verification_overlap",
            "beta_drift_tolerance",
            "edge_fraction_max",
            "extra_candidates",
            "cluster_gap",
            "subspace_margin",
            "tracking_overlap",
            "max_depth",
            "min_relative_step",
            "max_solves",
        }
        defaults = EigenmodeTrackingConfig()
        unsupported = [
            key
            for key in vars(defaults)
            if key not in controls and getattr(config, key) != getattr(defaults, key)
        ]
        if unsupported:
            raise ValueError(f"Unsupported DG vector tracking controls: {', '.join(unsupported)}")
        budget = (
            max(config.max_solves, len(frequencies) * (1 + len(checks)))
            if p.get("tracking_config") is None
            else config.max_solves
        )
        # The shared FDTD config keeps its default. Only the low-order FEM
        # search window is wider, unless the caller supplies an explicit gap.
        settings = p.get("tracking_config")
        gap = config.cluster_gap
        if self.element_order == 1 and (
            settings is None or (hasattr(settings, "items") and "cluster_gap" not in settings)
        ):
            gap = 1e-3
        selection = np.array(self.indices) - 1
        ntrack = self.indices[-1]
        count = min(ntrack + max(1, config.extra_candidates), len(fem.free) - 1)
        if self.mode_solver in ("cuda", "metal"):
            from .port_modes import DIRECT_LIMIT, mode_capacity

            count = min(count, mode_capacity(self.transverse_unknowns))
            self.mode_algorithm = (
                "transverse-direct"
                if self.transverse_unknowns <= DIRECT_LIMIT
                else "transverse-refined-arnoldi"
            )
        else:
            self.mode_algorithm = "dense" if self.mode_unknowns < max(90, count + 4) else "arpack"
        if count < ntrack:
            raise ValueError("Refine the aperture mesh for the requested mode count")
        # Include neighbouring modes before basis selection, even for a one-mode port.
        rows, sheets, beta, impedance, overlap, valid = [], [], [], [], [], []
        line_impedances = []
        self.tracking_frequencies = []
        self.diagnostics = []
        if fields_only:
            self.field_mesh = (op.vertices[ids], conn.reshape(-1, 3), fem.bary)
            self.field_geometry = nodes_xyz
            self.field_samples = []

        solves = 0

        def solve_at(hz, last):
            nonlocal solves
            solves += 1
            if solves > budget:
                raise ValueError(
                    "Vector port exceeded its solve budget; increase tracking_config.max_solves"
                )
            return fem.track(
                fem.solve(hz, count, config.residual_tolerance, mode_solver=self.mode_solver),
                last,
                gap=gap,
                subspace_margin=config.subspace_margin,
                tracking_overlap=config.tracking_overlap,
                residual_tolerance=config.residual_tolerance,
                degenerate=p.get("degenerate"),
                mode_polarizations=p.get("mode_polarizations"),
                normal_axis=axis,
                requested_modes=self.indices,
            )

        def track_at(hz, last, depth=0):
            frame = solve_at(hz, last)
            if last is not None and np.min(frame.overlap[:ntrack]) < config.tracking_overlap:
                start = self.tracking_frequencies[-1]
                if depth >= config.max_depth or (hz - start) / hz <= config.min_relative_step:
                    raise ValueError(
                        f"Mode tracking lost overlap at {hz:g} Hz; inspect the aperture mesh and band"
                    )
                midpoint = track_at((start + hz) / 2, last, depth + 1)
                return track_at(hz, midpoint, depth + 1)
            self.tracking_frequencies.append(hz)
            return frame

        def calibration(frame):
            volts = fem.terminal_voltages(frame)
            calibrated = np.isfinite(volts) & (abs(volts) > 0)
            volts[~calibrated] = np.nan
            phase = np.ones(len(volts), complex)
            phase[calibrated] = volts[calibrated].conj() / abs(volts[calibrated])
            return volts, phase

        def tracked():
            # Preserve overlap-only tracking unless midpoint checks were requested.
            explicit = isinstance(settings, EigenmodeTrackingConfig) or (
                settings is not None and "midpoint_refinement" in settings
            )
            if explicit and config.midpoint_refinement:
                # L L^T = M, so the Euclidean norm of L^T E is the aperture L2
                # norm. Use the same power and TEM phase as the launch sheets.
                weight = np.linalg.cholesky(mass).swapaxes(-1, -2)

                def profile(frame):
                    e, h = _power_and_duals(
                        frame.electric[selection], frame.magnetic[selection], mass
                    )[:2]
                    _, phase = calibration(frame)
                    fields = (weight @ np.stack((e, h))).reshape(2, len(selection), -1)
                    return fields * phase[selection, None]

                for frame in _refine_anchors(frequencies, solve_at, profile, config, ntrack):
                    self.tracking_frequencies.append(frame.frequency)
                    yield frame
            else:
                last = None
                for value in frequencies:
                    last = track_at(value, last)
                    yield last

        launch_frequencies = []
        for frame in tracked():
            hz = frame.frequency
            launch_frequencies.append(hz)
            if checks and (fields_only or hz in freq):
                solves += len(checks)
                if solves > budget:
                    raise ValueError("Full port verification exceeded tracking_config.max_solves")
                self.checks.append(
                    verify_frame(checks, frame, config, selection, self.mode_solver, edge)
                )
            volts, phase = calibration(frame)
            for field in frame.fields():
                field *= phase[:, None, None, None]
            frame.transform *= phase[None, :]
            # Include an unrequested partner in both the dual projection and
            # the power test. A one-channel output still needs the full span.
            width = max([ntrack] + [max(g) + 1 for g in frame.groups if min(g) < ntrack])
            E, H, dual_h, dual_e, z, power = _power_and_duals(
                frame.electric[:width], frame.magnetic[:width], mass
            )
            norm = np.linalg.norm(frame.electric[:width].reshape(width, -1), axis=1)
            norm /= np.linalg.norm(E.reshape(width, -1), axis=1)
            frame.transform[:, :width] /= norm[None, :]
            if fields_only or hz in freq:
                # Both the field export and the projected waves report power
                # only for channels that passed every requested check.
                power_valid = power[selection]
                if checks:
                    power_valid &= self.checks[-1]["passed"]
                self.diagnostics.append(
                    dict(
                        native_beta_rad_per_m=frame.beta,
                        native_from_channel=frame.transform,
                        native_residual=frame.residual,
                        channel_residual=frame.channel_residual,
                        channel_divergence=frame.divergence,
                        individual_overlap=frame.individual_overlap,
                        span_overlap=frame.overlap,
                        candidate_gap=frame.gap,
                        channel_is_eigenmode=frame.is_eigenmode,
                        aperture_symmetry_order=frame.symmetry,
                        mesh_symmetry_order=frame.mesh_symmetry,
                        aperture_symmetry_group=frame.aperture_group.name.encode("ascii"),
                        mesh_symmetry_group=frame.mesh_group.name.encode("ascii"),
                        mirror_angle_rad=frame.aperture_group.mirror_angle,
                        mirror_point_m=(
                            op.vertices[ids][:, axes].min(axis=0) + fem.length * fem.symmetry.center
                            if frame.aperture_group.mirror is not None else np.full(2, np.nan)
                        ),
                        mirror_parity=frame.mirror_parity,
                        angular_index=frame.angular_index,
                    )
                )
            if fields_only:
                # Retain the positive-normal basis, including longitudinal
                # components, with the same normalization as port projection.
                norm = norm[selection]
                shape = (*E[selection].shape[:-1], 3)
                e, h = np.zeros(shape, complex), np.zeros(shape, complex)
                e[..., axes], h[..., axes] = E[selection], H[selection]
                e[..., axis] = frame.longitudinal_e[selection, ..., 0] / norm[:, None, None]
                h[..., axis] = frame.longitudinal_h[selection, ..., 0] / norm[:, None, None]
                self.field_samples.append(
                    (hz, frame.beta[selection], frame.overlap[selection], power_valid, e, h)
                )
                continue
            if hz in freq:
                # The field impedance z is Et²/conj(flux). Replace its numerator
                # with the squared terminal voltage to obtain the line impedance.
                electric = frame.electric[selection]
                norm = np.einsum("mfqd,mfqd->m", electric.conj(), mass @ electric).real
                line_impedances.append(abs(volts[selection]) ** 2 * z[selection] / norm)
                beta.append(frame.beta[selection])
                overlap.append(frame.overlap[selection])
                impedance.append(z[selection])
                valid.append(power_valid)
                for m in selection:
                    for offset, weights in ((0, dual_h[m]), (3, sign * dual_e[m])):
                        rows.append(
                            _row(nodes[:, :, None] + offset + axes, mass @ weights, state.size)
                        )
            for drive in self.drives:
                m = drive.mode - 1
                e, h = _launch_channel(frame, E, H, m, self.launch_offset)
                sheets.append(_sheet_lift(op, axes, direction, sign, launches, e, h, rhs.size))
        if fields_only:
            return
        self.beta, self.impedance, self.overlap, self.power_valid = (
            np.asarray(x).T for x in (beta, impedance, overlap, valid)
        )
        self.line_impedance = np.asarray(line_impedances).T
        basis, coeff = _factor_rows(rows)
        self.coeff = coeff.reshape(len(freq), len(selection), 2, -1)
        self.projection = _Projection(backend, state, basis, iterations)
        self.lifts = []
        if sheets:
            basis, coeff = _factor_rows(sheets)
            # A column of the frequency interpolation can have a long tail
            # that cancels in the physical right-hand side. Keep the sparse
            # spatial rows so the stopping check can evaluate their sum.
            self.lift_basis = basis
            self.time = dt * np.arange(iterations)
            samples = base_samples(self.drives, band, dt, iterations, waveforms)
            if any(d.plot_waveform for d in self.drives):
                self.plot_samples = samples
            signals = _drive_signals(
                samples, dt, np.asarray(launch_frequencies), coeff, self.drives
            )
            for row, drive_samples in zip(basis, signals):
                self.lifts.append((_lift(backend, rhs, row), drive_samples))

    def write_termination(self, group):
        group.attrs["Termination"] = "Domain boundary"
        if self.virtual_guide is not None:
            guide = self.virtual_guide
            group.attrs.update(
                Termination="Matched",
                AxialSpacing_m=guide.spacing,
                LengthCells=guide.length,
                PMLCells=guide.pml,
                SourceClearanceCells=guide.clearance,
            )
        group.attrs["PMLThickness_m"] = self.pml.thickness.max()
        if self.pml.thickness.any():
            self.pml.profile.write(group.create_group("pml"))

    def write_diagnostics(self, group):
        write_verification(group, self)
        group.attrs.update(
            CrossSectionFEMOrder=self.element_order,
            CrossSectionModeSolver=self.mode_solver,
            CrossSectionModeAlgorithm=self.mode_algorithm,
            CrossSectionUnknowns=self.mode_unknowns,
            CrossSectionTransverseUnknowns=self.transverse_unknowns,
            CrossSectionGeometryOrder=self.geometry_order,
            CrossSectionElement=f"Nedelec-{self.element_order} / P{self.element_order}",
        )
        # All arrays are frequency-first. The full candidate set preserves
        # native roots even for an output containing only one polarization.
        diagnostic = group.create_group("modal_basis")
        for key in self.diagnostics[0]:
            diagnostic[key] = np.asarray([sample[key] for sample in self.diagnostics])

    def stage(self, time):
        for lift, signal in self.lifts:
            lift(np.interp(time, self.time, signal, left=0, right=0))

    def spectra(self, dt, count=None):
        measured = self.projection.spectrum(self.band.dft_frequencies, dt, stop=count)
        v, i = np.einsum("fmvr,fr->vmf", self.coeff, measured)
        return v, i, (v + i) / 2, (v - i) / 2, np.isfinite(v) & np.isfinite(i), self.impedance
