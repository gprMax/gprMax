"""Numerical fundamental TEM port on a homogeneous two-conductor cross section."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, spsolve

from .native_pml import NativePML
from .native_ports import _ModalPort, _Projection, _lift, _modal_waveform, _row


def transverse_mode(points, faces, bary_nodes):
    """Quadratic electrostatic FEM with 1 V on the inner rim and ground on the outer rim."""
    xy = points[faces]
    jac = xy[:, 1:] - xy[:, :1]
    area = abs(np.linalg.det(jac)) / 2
    grad = np.linalg.inv(jac) @ np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    rows = np.broadcast_to(faces[:, :, None], (len(faces), 3, 3)).ravel()
    cols = np.broadcast_to(faces[:, None, :], (len(faces), 3, 3)).ravel()

    def assemble(local):
        return sparse.coo_matrix((local.ravel(), (rows, cols)), shape=(len(points),) * 2).tocsr()

    stiffness = assemble(area[:, None, None] * (grad.transpose(0, 2, 1) @ grad))
    mass = assemble(area[:, None, None] * (1 + np.eye(3)) / 12)
    edges, counts = np.unique(
        np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True
    )
    if connected_components(stiffness, directed=False, return_labels=False) != 1 or np.any(counts > 2):
        raise ValueError("A TEM aperture must be a single connected cross section")
    rim = edges[counts == 1]
    vertices, pairs = np.unique(rim, return_inverse=True)
    pairs = pairs.reshape(-1, 2)
    graph = sparse.coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(vertices),) * 2)
    n, label = connected_components(graph, directed=False)
    if n != 2 or np.any(np.bincount(pairs.ravel()) != 2):
        raise ValueError("TEM aperture requires two disjoint closed PEC conductor rims")
    loops = [vertices[label == i] for i in range(n)]
    inner = min(loops, key=lambda ids: np.prod(np.ptp(points[ids], axis=0)))
    # Nedelec's gradient subspace contains gradients of continuous quadratic
    # potentials. This TEM specialization also fixes the voltage convention.
    local_edges = ((0, 1), (1, 2), (2, 0))
    lookup = {tuple(e): i + len(points) for i, e in enumerate(edges)}
    mids = np.array([[lookup[tuple(sorted((t[i], t[j])))] for i, j in local_edges] for t in faces])
    dofs = np.column_stack((faces, mids))
    count = len(points) + len(edges)

    def gradients(bary):
        vertex = grad[:, None, :, :] * (4 * bary - 1)[None, :, None, :]
        edge_grad = np.stack(
            [
                4 * (grad[:, None, :, j] * bary[None, :, None, i] + grad[:, None, :, i] * bary[None, :, None, j])
                for i, j in local_edges
            ],
            axis=-1,
        )
        return np.concatenate((vertex, edge_grad), axis=-1)

    quad = np.full((3, 3), 1 / 6) + np.eye(3) / 2
    dq = gradients(quad)
    local = area[:, None, None] * np.einsum("fqdi,fqdj->fij", dq, dq) / 3
    rr, cc = np.broadcast_arrays(dofs[:, :, None], dofs[:, None, :])
    K = sparse.coo_matrix((local.ravel(), (rr.ravel(), cc.ravel())), shape=(count, count)).tocsr()
    fixed = np.r_[vertices, [lookup[tuple(e)] for e in rim]]
    free = np.setdiff1d(np.arange(count), fixed)
    potential = np.zeros(count)
    inner_edges = rim[np.isin(rim[:, 0], inner)]
    potential[np.r_[inner, [lookup[tuple(e)] for e in inner_edges]]] = 1
    potential[free] = spsolve(K[free][:, free], -(K @ potential)[free])
    # Conservative reporting should exclude frequencies near the first higher
    # mode; these Ritz cutoffs are finite-mesh estimates.
    te = np.sort(eigsh(stiffness, k=2, M=mass, sigma=-1.0, return_eigenvectors=False))[1]
    interior = np.setdiff1d(np.arange(len(points)), vertices)
    tm = (
        eigsh(
            stiffness[interior][:, interior],
            k=1,
            M=mass[interior][:, interior],
            sigma=0.0,
            return_eigenvectors=False,
        )[0]
        if len(interior) > 1
        else np.inf
    )
    energy = potential @ (K @ potential)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("The TEM potential solve did not yield positive electric energy")
    field = -np.einsum("fqdi,fi->fqd", gradients(bary_nodes), potential[dofs])
    return field, energy, np.sqrt(min(te, tm))


def backing_elements(op, k, f, faces, lo, hi, axis, sign, tol):
    """Find the shielded component behind an internal port cut and check its PEC rim."""
    axes = np.flatnonzero(hi > lo)
    fv = np.array([np.delete(np.arange(4), j) for j in range(4)])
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
    if np.any(backing_faces[exterior] != -1) or np.any(op.wall[backing, :, 0][exterior] != 0):
        raise ValueError("Port backing requires PEC conductor walls and a PEC end cap")
    if np.any((back_xyz[:, :, axis] - lo[axis]) * sign > tol) or np.any(
        (back_xyz[:, :, axes] < lo[axes] - tol) | (back_xyz[:, :, axes] > hi[axes] + tol)
    ):
        raise ValueError("Port backing must be a straight shielded feed")
    edge = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, counts = np.unique(edge, axis=0, return_counts=True)
    wk, wf = np.nonzero((op.plus[:, :, 0] == -1) & (op.wall[:, :, 0] == 0))
    walls = op.tets[wk[:, None], fv[wf]]
    wall_edges = set(map(tuple, np.sort(walls[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)))
    if any(tuple(x) not in wall_edges for x in edges[counts == 1]):
        raise ValueError("Port aperture rims must terminate on PEC conductors")
    return backing


class TEMPort(_ModalPort):
    mode_name = "numerical_TEM"

    def __init__(
        self, obj, excitation, band, op, backend, state, rhs, dt, iterations, waveforms, *, launch_only=False
    ):
        p = obj.kwargs
        self.corners = np.asarray([p["p1"], p["p2"]], dtype=float)
        lo, hi = self.corners.min(axis=0), self.corners.max(axis=0)
        axes = np.flatnonzero(hi > lo)
        if len(axes) != 2 or p["direction"] not in ("+", "-"):
            raise ValueError("TEM port requires an axis-aligned aperture and signed normal")
        axis = int(3 - sum(axes))
        self.direction, self.normal = p["direction"], "xyz"[axis]
        sign = 1 if self.direction == "+" else -1
        direction = sign * np.eye(3)[axis]
        tol = max(hi - lo) * 1e-8
        self.number, self.band = int(p["port"]), band
        self.drive_parameters = excitation.kwargs if excitation else {}
        k, f = np.nonzero((op.plus[:, :, 0] >= 0) & (op.faces[:, :, :3] @ direction < -1 + 1e-8))
        fv = np.array([np.delete(np.arange(4), j) for j in range(4)])
        faces = op.tets[k[:, None], fv[f]]
        xyz = op.vertices[faces]
        mask = np.all((xyz >= lo - tol) & (xyz <= hi + tol), axis=(1, 2))
        k, f, faces = k[mask], f[mask], faces[mask]
        if not len(k):
            raise ValueError("TEM port needs an interior, conformal plane in the guide")
        ids, conn = np.unique(faces, return_inverse=True)
        planar, energy, cutoff_k = transverse_mode(
            op.vertices[ids][:, axes], conn.reshape(-1, 3), op.ref.triangle.nodes
        )
        backing = backing_elements(op, k, f, faces, lo, hi, axis, sign, tol)
        back_xyz = op.xyz[backing]
        medium = op.medium[k[0]]
        if medium[2] or medium[3] or not np.allclose(op.medium[np.r_[k, backing]], medium, rtol=1e-10, atol=0):
            raise ValueError("TEM mode and backing require one lossless homogeneous material")
        width = float(p["pml_backing"])
        if not np.isfinite(width) or width <= 0:
            raise ValueError("pml_backing must be a positive physical thickness in metres")
        widths = np.zeros((2, 3))
        widths[int(sign < 0), axis] = width
        if not launch_only:
            self.pml = NativePML(op, widths, elements=backing)
        self.elements = np.unique(k)
        self.cutoff = 0.0
        self.next_cutoff = np.sqrt(medium[0] * medium[1]) * cutoff_k / (2 * np.pi)
        self.eta = self.zref = medium[4] / energy
        self.anchor = np.nan
        field = np.zeros((len(k), op.nf, 3))
        field[:, :, axes] = planar
        h_shape = np.cross(direction, field)
        nodes = op.ref.faces[f]
        global_nodes = (k[:, None] * op.n + nodes) * 6
        area2 = np.linalg.norm(
            np.cross(
                op.vertices[faces[:, 1]] - op.vertices[faces[:, 0]],
                op.vertices[faces[:, 2]] - op.vertices[faces[:, 0]],
            ),
            axis=1,
        )
        mass = area2[:, None, None] * op.ref.triangle.mass

        def project(offset, profile):
            return _row(global_nodes[:, :, None] + offset + np.arange(3), mass @ profile, state.size)

        if not launch_only:
            self.projection = _Projection(
                backend, state, [project(0, field / energy), project(3, h_shape)], iterations
            )
        offset = float(p.get("launch_offset", 0.0))
        self.launch_offset = offset
        if not np.isfinite(offset) or offset < 0 or offset + width >= np.ptp(back_xyz[:, :, axis]) + tol:
            raise ValueError("TEM launch plane must lie between the reference plane and its PML")
        if offset and excitation:
            from types import SimpleNamespace

            launch = SimpleNamespace(
                kwargs=dict(p, p1=lo - offset * direction, p2=hi - offset * direction, launch_offset=0)
            )
            source = TEMPort(
                launch, excitation, band, op, backend, state, rhs, dt, iterations, waveforms, launch_only=True
            )
            self.waveform, self.add = source.waveform, source.add
            return
        self.waveform = _modal_waveform(excitation, band, dt, iterations, waveforms)
        if self.waveform is not None:
            # One-sided upwind sheet launch into the device. The undriven interface stays transparent.
            lifted = op.ref.lift[f] * op.faces[k, f, 3, None, None] * np.sqrt(2 * self.zref)
            profile = np.concatenate((medium[0] * field / medium[4], medium[1] * h_shape), axis=2)
            dest = (k[:, None] * op.n + np.arange(op.n)) * 6
            self.add = _lift(backend, rhs, _row(dest[:, :, None] + np.arange(6), lifted @ profile, rhs.size))
