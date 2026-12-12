"""PML-backed DG modal port on a material-conformal triangular aperture."""

import numpy as np
from scipy import linalg, sparse

from gprMax.eigenmode_config import EigenmodeTrackingConfig
from gprMax.ntff.conventions import engineering_dft

from .native_pml import NativePML
from .native_ports import _lift, _modal_waveform, _Projection, _row, mode_indices
from .vector_modes import ApertureFEM


def backing_elements(op, k, f, faces, lo, hi, axis, sign, tol):
    """Find the connected conducting-wall backing behind an internal port cut."""
    axes = np.flatnonzero(hi > lo)
    # The backing component is isolated by PEC sidewalls and the selected cut.
    neighbors = op.plus[:, :, 0] // op.n
    blocked = set(k)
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
        raise ValueError("The port cut has no backing volume")
    back_xyz = op.xyz[backing]
    backing_faces = op.plus[backing, :, 0]
    exterior = backing_faces < 0
    if np.any(backing_faces[exterior] != -1):
        raise ValueError("Port backing requires PEC or passive impedance conductor walls")
    if np.any((back_xyz[:, :, axis] - lo[axis]) * sign > tol) or np.any(
        (back_xyz[:, :, axes] < lo[axes] - tol) | (back_xyz[:, :, axes] > hi[axes] + tol)
    ):
        raise ValueError("Port backing must be a straight shielded feed")
    return backing


def validate_uniform_backing(op, owners, faces, backing, axis):
    """A straight extruded material cross section can jump only across longitudinal faces."""
    laws = op.bulk.law_ids
    opposite = op.plus[owners, faces, 0] // op.n
    if np.any(opposite < 0) or np.any(laws[owners] != laws[opposite]):
        raise ValueError("Port material cross section changes at the reference plane")
    other = op.plus[backing, :, 0] // op.n
    internal = (other >= 0) & np.isin(other, backing)
    jump = laws[backing, None] != laws[np.maximum(other, 0)]
    if np.any(internal & jump & (np.abs(op.faces[backing, :, axis]) > 1e-8)):
        raise ValueError("Port backing requires an axially uniform material cross section")


def _rim_laws(op, faces, ids, axis):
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
    wk, wf = np.nonzero(op.plus[:, :, 0] == -1)
    triangles = op.tets[wk[:, None], fv[wf]]
    side = np.max(np.abs(op.vertices[triangles, axis] - plane), axis=1) > tol
    for k, f, triangle in zip(wk[side], wf[side], triangles[side]):
        for edge in np.sort(triangle[pairs], axis=1):
            key = tuple(edge)
            if key not in rim:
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
        if len(laws) != 1:
            raise ValueError(
                "Aperture rim must continue into one PEC or impedance sidewall on both sides"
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


class _PortGeometry:
    """Resolve both types of modal feed before selecting the time step."""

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
            if "pml_backing" not in p:
                raise ValueError(
                    "DG eigenmode port requires a physical backing or VirtualWaveguide"
                )
            k, f, faces = _trace(op, lo, hi, direction, tol)
            backing = backing_elements(op, k, f, faces, lo, hi, axis, sign, tol)
            width, self.launch_offset = float(p["pml_backing"]), float(p["launch_offset"])
        else:
            k, f, faces = guide.reference
            backing = guide.elements
            width = guide.spacing * guide.pml
            self.launch_offset = guide.spacing * (guide.length - guide.pml - guide.clearance)
        if guide is None:
            validate_uniform_backing(op, k, f, backing, axis)
        if width + self.launch_offset >= np.ptp(op.xyz[backing, :, axis]) + tol:
            raise ValueError("Port launch plane must lie between the reference plane and its PML")
        widths = np.zeros((2, 3))
        widths[int(sign < 0), axis] = width
        self.reference = k, f, faces
        self.elements = backing
        self.pml = NativePML(op, widths, elements=backing)


def backing_profile(op, objects):
    """Peak directional damping per element and the guide synchronization mask."""
    peak = np.zeros(op.k)
    fast = np.zeros(op.k, bool)
    for obj in objects:
        if type(obj).__name__ == "EigenmodePort":
            layout = _PortGeometry(op, obj.kwargs)
            np.maximum(peak, layout.pml.peak, out=peak)
            fast[layout.elements] = True
            fast[layout.reference[0]] = True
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


def _drive_signals(samples, dt, frequencies, coefficients):
    """Apply the complex sheet profiles to the positive-frequency source spectrum."""
    nfft = 1 << (2 * len(samples) - 1).bit_length()
    bins = np.fft.rfftfreq(nfft, dt)
    spectrum = np.fft.rfft(samples, nfft)
    for profile in coefficients.T:
        # irfft supplies the conjugate negative-frequency image for the real DG state.
        transfer = np.interp(bins, frequencies, profile)
        yield np.fft.irfft(spectrum * transfer, nfft)[: len(samples)]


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
        lifted = (op.ref.lift[f] * op.faces[k, f, 3, None, None]) @ profiles
        dest = 6 * (k[:, None] * op.n + np.arange(op.n))
        row = _row(dest[:, :, None] + np.arange(6), lifted, size)
        drive = row if drive is None else drive + row
    return drive


def _interpolator(op, source_faces, target_faces, axes):
    """Map affine transverse fields between triangulations of a straight guide."""
    from matplotlib.tri import Triangulation

    ids, triangles = np.unique(source_faces, return_inverse=True)
    triangles = triangles.reshape(-1, 3)
    points = op.vertices[ids][:, axes]
    tri = Triangulation(*points.T, triangles=triangles.copy())
    xy = op.vertices[target_faces][:, :, axes]
    bary = op.ref.triangle.nodes
    targets = ((1 - 1e-8) * bary + 1e-8 / 3) @ xy
    origin = points[triangles[:, 0]]
    jac = points[triangles[:, 1:]] - origin[:, None, :]
    cells = tri.get_trifinder()(targets[..., 0], targets[..., 1])
    if np.any(cells < 0):
        raise ValueError("Port launch and reference planes must have the same cross section")
    local = np.einsum("fqi,fqij->fqj", targets - origin[cells], np.linalg.inv(jac)[cells])
    coordinates = np.concatenate((1 - local.sum(axis=-1, keepdims=True), local), axis=-1)
    # Both transverse fields of this mixed element are affine on each triangle.
    weights = coordinates @ np.linalg.pinv(bary)

    def evaluate(field):
        return np.einsum("fqi,fqid->fqd", weights, field[cells])

    return evaluate, cells


class VectorPort:
    mode_name = "vector_FEM"

    def __init__(
        self,
        obj,
        excitation,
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
        self.drive_parameters = excitation.kwargs if excitation else {}
        self.driven_index = self.drive_parameters.get("mode", self.indices[0])
        self.waveform = _modal_waveform(excitation, band, dt, iterations, waveforms, self.indices)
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
        wall_laws = _rim_laws(op, faces, ids, axis)
        bulk = getattr(op, "bulk", None)
        frequency_tensors = None
        if bulk is not None and np.any(bulk.special[k]):

            def frequency_tensors(frequency):
                eps, mu = bulk.frequency_tensors(k, frequency)
                return eps[:, [*axes, axis]], mu[:, [*axes, axis]]

        fem = ApertureFEM(
            op.vertices[ids][:, axes],
            conn.reshape(-1, 3),
            op.medium[k],
            op.ref.triangle.nodes,
            wall_impedances=wall_laws,
            frequency_tensors=frequency_tensors,
        )
        self.elements = np.unique(k)
        mass = (2 * fem.area * fem.length**2)[:, None, None] * op.ref.triangle.mass
        nodes = 6 * (k[:, None] * op.n + op.ref.faces[f])
        launches = []
        if excitation:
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
                evaluate, cells = _interpolator(op, faces, lt, axes)
                if np.any(law_ids[lk, None] != law_ids[k[cells]]):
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
        if not np.isfinite(extra).all() or np.any((extra < band.fmin) | (extra > band.fmax)):
            raise ValueError("Vector port tracking anchors must lie inside the measurement band")
        frequencies = np.union1d(freq, extra)
        config = EigenmodeTrackingConfig.from_value(p.get("tracking_config"))
        controls = {
            "residual_tolerance",
            "extra_candidates",
            "cluster_gap",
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
            max(config.max_solves, len(frequencies))
            if p.get("tracking_config") is None
            else config.max_solves
        )
        selection = np.array(self.indices) - 1
        ntrack = self.indices[-1]
        count = min(ntrack + config.extra_candidates, len(fem.free) - 1)
        if count < ntrack:
            raise ValueError("Refine the aperture mesh for the requested mode count")
        # Include neighbouring modes before basis selection, even for a one-mode port.
        previous = None
        rows, drives, beta, impedance, overlap, valid = [], [], [], [], [], []
        line_impedances = []
        self.tracking_frequencies = []
        if fields_only:
            self.field_mesh = (op.vertices[ids], conn.reshape(-1, 3), fem.bary)
            self.field_samples = []

        solves = 0

        def track_at(hz, last, depth=0):
            nonlocal solves
            solves += 1
            if solves > budget:
                raise ValueError(
                    "Vector port exceeded its solve budget; increase tracking_config.max_solves"
                )
            frame = fem.track(
                fem.solve(hz, count, config.residual_tolerance),
                last,
                gap=min(config.cluster_gap, config.residual_tolerance),
                degenerate=p.get("degenerate"),
                mode_polarizations=p.get("mode_polarizations"),
                normal_axis=axis,
                requested_modes=self.indices,
            )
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

        for hz in frequencies:
            previous = frame = track_at(hz, previous)
            volts = fem.terminal_voltages(frame)
            calibrated = np.isfinite(volts) & (abs(volts) > 0)
            volts[~calibrated] = np.nan
            phase = np.ones(len(volts), complex)
            phase[calibrated] = volts[calibrated].conj() / abs(volts[calibrated])
            for field in (
                frame.electric,
                frame.magnetic,
                frame.longitudinal_e,
                frame.longitudinal_h,
            ):
                field *= phase[:, None, None, None]
            E, H, dual_h, dual_e, z, power = _power_and_duals(
                frame.electric[:ntrack], frame.magnetic[:ntrack], mass
            )
            if fields_only:
                # Retain the positive-normal basis, including longitudinal
                # components, with the same normalization as port projection.
                norm = np.linalg.norm(frame.electric[selection].reshape(len(selection), -1), axis=1)
                norm /= np.linalg.norm(E[selection].reshape(len(selection), -1), axis=1)
                shape = (*E[selection].shape[:-1], 3)
                e, h = np.zeros(shape, complex), np.zeros(shape, complex)
                e[..., axes], h[..., axes] = E[selection], H[selection]
                e[..., axis] = frame.longitudinal_e[selection, ..., 0] / norm[:, None, None]
                h[..., axis] = frame.longitudinal_h[selection, ..., 0] / norm[:, None, None]
                self.field_samples.append(
                    (hz, frame.beta[selection], frame.overlap[selection], power[selection], e, h)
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
                valid.append(power[selection])
                for m in selection:
                    for offset, weights in ((0, dual_h[m]), (3, sign * dual_e[m])):
                        rows.append(
                            _row(nodes[:, :, None] + offset + axes, mass @ weights, state.size)
                        )
            if excitation:
                m = self.driven_index - 1
                drives.append(
                    _sheet_lift(op, axes, direction, sign, launches, E[m], H[m], rhs.size)
                )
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
        if drives:
            basis, coeff = _factor_rows(drives)
            self.time = dt * np.arange(iterations)
            samples = np.array([self.waveform(t) for t in self.time])
            for row, drive_samples in zip(basis, _drive_signals(samples, dt, frequencies, coeff)):
                self.lifts.append((_lift(backend, rhs, row), drive_samples))

    def stage(self, time):
        for lift, signal in self.lifts:
            lift(np.interp(time, self.time, signal, left=0, right=0))

    def spectra(self, dt, count=None):
        measured = engineering_dft(
            self.projection.read(stop=count).T, self.band.dft_frequencies, dt
        )
        v, i = np.einsum("fmvr,fr->vmf", self.coeff, measured)
        return v, i, (v + i) / 2, (v - i) / 2, np.isfinite(v) & np.isfinite(i), self.impedance
