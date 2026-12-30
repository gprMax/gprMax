"""Mixed triangular Nédélec / continuous scalar Maxwell aperture eigenproblem.

Phasors use exp(+i omega t - i beta z). The unknowns are transverse E and
w = E_longitudinal/(i beta L), with transverse coordinates scaled by L.
"""

from dataclasses import dataclass
from math import isqrt

import numpy as np
from scipy import linalg, sparse
from scipy.constants import c, epsilon_0, mu_0
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import LinearOperator, eigs, splu

from . import MAX_FIELD_ORDER
from .coupling import _quadrature
from .port_projection import _TRACES, _derivatives, curved_nodes, triangle_map
from .port_symmetry import ApertureSymmetry, PlanarGroup
from .reference import Simplex, bernstein, multiindices


def _candidate_count(values, center, half_loss, count, current, dimension):
    """Expand nearest-root searches to cover a lossy material's expected branches.

    The distance to the kth rightmost candidate only sets the real span.
    Include the imaginary spread of the bulk wavenumbers too. This estimates
    a search window, not a spectral bound for arbitrary inhomogeneous rims.
    """
    if half_loss == 0:
        return current
    finite = values[np.isfinite(values)]
    if len(finite) >= count:
        cutoff = np.sort(finite.real)[-count]
        radius = np.hypot(center.real - cutoff, half_loss)
        if np.max(np.abs(finite - center)) >= radius * (1 - 1e-10):
            return current
    # Limit the projected workspace for large cuts. A small residual
    # cannot certify that the requested set of modes was found.
    limit = min(dimension - 2, max(64, count + 16))
    if current >= limit:
        raise ValueError("The port eigensolver could not cover the material loss range")
    return min(2 * current, limit)


def _rim_ritz_values(lhs, rhs, transverse):
    """Estimate outlying beta² values when an inductive rim nearly cancels axial mass.

    Stack the transverse mass rows above the static equations. Applying
    A C^-1 to transverse loads recovers the unshifted finite spectrum. A
    small projection locates distant poles without a dense Schur complement.
    These values only choose the shift. Both solvers still check the full
    pencil on every reported eigenpair.
    """
    constraints = sparse.vstack((rhs[:transverse], lhs[transverse:]), format="csc")
    try:
        factor = splu(constraints)
    except RuntimeError as exc:
        raise ValueError("Singular inductive port rim. Refine the aperture mesh.") from exc
    a = lhs[:transverse, :transverse]

    def apply(loads):
        padded = np.zeros((lhs.shape[0], loads.shape[1]), complex)
        padded[:transverse] = loads
        return a @ factor.solve(padded)[:transverse]

    blocks = [np.random.default_rng(0).standard_normal((transverse, 2))]
    for _ in range(8):
        trial = apply(blocks[-1])
        scale = np.linalg.norm(trial, axis=0)
        blocks.append(trial / np.where(scale > 0, scale, 1))
    basis = linalg.orth(np.column_stack(blocks))
    return linalg.eigvals(basis.conj().T @ apply(basis))


def port_order(value, field_order):
    """Nq has polynomial superdegree q on the reference triangle and needs at least a Pq trace."""
    # The aperture eigenproblem has its own degree limit, independent of
    # the higher-degree Maxwell trace on the volume side of the port.
    maximum = min(field_order, 4)
    if isinstance(value, str):
        if value == "auto":
            return min(field_order, 2)
        if value == "match" and field_order <= maximum:
            return field_order
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and 1 <= value <= maximum:
        return int(value)
    options = "'auto', 'match'" if field_order <= maximum else "'auto'"
    raise ValueError(f"DGTD element_order must be {options} or an integer from 1 to {maximum}")


@dataclass
class ModeFrame:
    beta: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    overlap: np.ndarray
    longitudinal_e: np.ndarray
    longitudinal_h: np.ndarray
    frequency: float
    residual: np.ndarray
    symmetry: int
    mesh_symmetry: int
    actions: tuple
    # beta always describes native roots, even in a rotated channel basis.
    transform: np.ndarray = None
    groups: tuple = ()
    individual_overlap: np.ndarray = None
    channel_residual: np.ndarray = None
    divergence: np.ndarray = None
    gap: np.ndarray = None
    is_eigenmode: np.ndarray = None

    aperture_group: PlanarGroup = PlanarGroup(0)
    mesh_group: PlanarGroup = PlanarGroup(0)
    mirror_parity: np.ndarray = None
    angular_index: np.ndarray = None
    electric_dofs: np.ndarray = None
    propagating: np.ndarray = None

    def fields(self):
        return self.electric, self.magnetic, self.longitudinal_e, self.longitudinal_h

    def physical_fields(self):
        e = np.concatenate((self.electric, self.longitudinal_e), axis=-1)
        h = np.concatenate((self.magnetic, self.longitudinal_h), axis=-1)
        return e, h

    def propagation(self, distance):
        """Translate channel amplitudes through a uniform length in metres."""
        phase = np.exp(-1j * self.beta * distance)
        if self.transform is None:
            return np.diag(phase)
        return np.linalg.solve(self.transform, phase[:, None] * self.transform)


def _line_mass(order):
    # Bernstein controls on a unit edge, in increasing order from vertex 0 to 1.
    x, w = np.polynomial.legendre.leggauss(order + 1)
    phi = bernstein(np.c_[1 - x, 1 + x] / 2, multiindices(order, 1))
    return phi.T @ (w[:, None] * phi) / 2


class ApertureFEM:
    """First-family Nédélec N1–N4 paired with continuous P1–P4 on a planar aperture."""

    pairs = np.array(((0, 1), (1, 2), (2, 0)))

    def __init__(
        self,
        points,
        triangles,
        medium,
        bary,
        *,
        order=1,
        symmetry="auto",
        wall_impedances=None,
        frequency_tensors=None,
        geometry=None,
    ):
        p_trace = (isqrt(8 * len(bary) + 1) - 3) // 2
        if not 1 <= p_trace <= MAX_FIELD_ORDER or (p_trace + 1) * (p_trace + 2) // 2 != len(bary):
            raise ValueError(f"Aperture samples must span a P1 to P{MAX_FIELD_ORDER} triangular trace")
        self.order = port_order(order, p_trace)
        self.ref = Simplex(self.order, 2)
        self.trace = Simplex(p_trace, 2)
        self.bary = np.asarray(bary)
        self.to_nodes = np.linalg.inv(self.trace.basis(bary))
        self.trace_mass = self.to_nodes.T @ self.trace.mass @ self.to_nodes
        self.frequency_tensors = frequency_tensors
        self.medium = medium
        self.length = np.max(np.ptp(points, axis=0))
        xy = (points - points.min(axis=0)) / self.length
        t = self.tri = np.asarray(triangles, dtype=int)
        self.geometry = curved_nodes(points[t], geometry)
        if self.geometry is not None:
            self.geometry = (geometry - points.min(axis=0)) / self.length
        jac = xy[t[:, 1:]] - xy[t[:, :1]]
        self.area = abs(np.linalg.det(jac)) / 2
        self.grad = np.linalg.inv(jac) @ np.array([[-1, 1, 0], [-1, 0, 1]])
        directed = t[:, self.pairs]
        edges, ids, counts = np.unique(
            np.sort(directed, axis=2).reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
        )
        if np.any(counts > 2) or not np.any(counts == 1):
            raise ValueError("The port aperture must be a bounded conformal triangle mesh")
        self.edge = ids.reshape(t.shape)
        self.sign = np.sign(directed[:, :, 1] - directed[:, :, 0])
        self.nedge = len(edges)
        wall_impedances = wall_impedances or {}
        edge_nodes = centres = None
        if self.geometry is not None:
            ref = _TRACES[self.geometry.shape[1]]
            edge_ids = []
            for a, b in self.pairs:
                ids = np.flatnonzero(
                    (ref.powers[:, a] > 0)
                    & (ref.powers[:, b] > 0)
                    & (ref.powers[:, a] + ref.powers[:, b] == ref.order)
                )
                edge_ids.append(ids[np.argsort(ref.powers[ids, b])])
            edge_ids = np.asarray(edge_ids)
            slots = np.where(self.sign[..., None] > 0, edge_ids, edge_ids[:, ::-1])
            local = self.geometry[np.arange(len(t))[:, None, None], slots]
            _, first = np.unique(self.edge, return_index=True)
            edge_nodes = local.reshape(-1, ref.order - 1, 2)[first]
            if np.max(abs(edge_nodes[self.edge] - local)) > 1e-10:
                raise ValueError("Nonconforming curved edges on the DGTD port")
            if ref.order == 3:
                centres = self.geometry[:, np.flatnonzero((ref.powers > 0).all(axis=1))[0]]
        self.symmetry = ApertureSymmetry(
            xy, t, edges, counts, wall_impedances, symmetry, edge_nodes, centres
        )
        self.robin = []
        # A boundary edge has exactly one adjacent material triangle.
        face = np.empty(len(edges), int)
        face[self.edge] = np.arange(len(t))[:, None]
        self.rim_faces = []
        conductors = counts == 1
        pec = conductors.copy()
        for i in np.flatnonzero(pec):
            a, b = edges[i]
            law = wall_impedances.get((a, b))
            if law == "pmc":
                # Natural magnetic boundary. Neither an electric constraint
                # nor a conductor contributing to the TEM voltage path.
                pec[i] = conductors[i] = False
            elif law is not None:
                self.robin.append((i, np.linalg.norm(xy[b] - xy[a]), law))
                self.rim_faces.append(face[i])
                pec[i] = False
        self._number_dofs(len(points), edges, pec, counts == 1)
        self._build_shapes()
        self.mass = (2 * self.area * self.length**2)[:, None, None] * self.trace_mass
        self.port_xy = bary @ xy[t]
        if self.geometry is not None:
            self._map_shapes(jac)
            if self.robin:
                selected = [i for i, _, _ in self.robin]
                self._rim_mass(xy[edges[selected]], edge_nodes[selected])
        self.voltage_path = self._voltage_path(points, edges, conductors)

    def _map_shapes(self, affine):
        # Affine shapes are exact polynomials. Transform these evaluations by
        # the covariant Piola map to preserve tangential line integrals. The
        # scalar curl acquires the signed inverse determinant. A curved shape
        # is generally rational, so its DG trace is a physical L2 projection.
        q, wt = _quadrature(2 * self.trace.order + 6)
        _, jac = triangle_map(self.geometry, q)
        det = np.linalg.det(jac)
        original = np.linalg.det(affine)
        if np.any(original[:, None] * det <= 0):
            raise ValueError("Degenerate or inverted curved aperture triangle")
        piola = np.linalg.solve(jac, affine[:, None])
        basis = self.ref.basis(q)

        def transform(values):
            components = np.stack([basis @ values[..., d] for d in range(2)], axis=-1)
            return components @ piola.swapaxes(-2, -1)

        self.vector = transform(self.vector)
        gradient = transform(np.stack(self.grad_s, axis=-1))
        self.grad_s = gradient[..., 0], gradient[..., 1]
        self.curl = (basis @ self.curl) * (original[:, None] / det)[..., None]
        self.scalar = basis @ self.scalar
        self.weights = abs(det) * wt
        self.area = self.weights.sum(axis=1)
        trace = self.trace.basis(q) @ self.to_nodes
        weighted = trace.T * self.weights[:, None]
        gram = weighted @ trace
        self.sample = np.linalg.solve(gram, weighted)
        self.mass = gram * self.length**2
        self.port_xy, _ = triangle_map(self.geometry, self.bary)

    def _weighted(self, values):
        if self.geometry is None:
            return self.measure @ values
        return self.weights[..., None] * values

    def _rim_mass(self, ends, mids):
        # A longitudinal scalar uses arc length. The two tangential covariant
        # test/trial factors together replace it by reciprocal arc length.
        x, wt = np.polynomial.legendre.leggauss(self.order + 5)
        line = np.c_[1 - x, 1 + x] / 2
        nodes = np.concatenate((ends[:, :1], mids, ends[:, 1:]), axis=1)
        degree = nodes.shape[1] - 1
        controls = Simplex(degree, 1).coeff @ nodes
        tangents = degree * bernstein(line, multiindices(degree - 1, 1)) @ np.diff(controls, axis=1)
        speed = np.linalg.norm(tangents, axis=-1)
        et = bernstein(line, multiindices(self.order - 1, 1))
        ez = bernstein(line, multiindices(self.order, 1))
        self.et_mass = (et.T * (wt / speed / 2)[:, None]) @ et
        self.ez_mass = (ez.T * (wt * speed / 2)[:, None]) @ ez

    def _number_dofs(self, nv, edges, pec, rim):
        p, nt = self.order, len(self.tri)
        # Globally orient edge polynomials by increasing endpoint number. A
        # reversed Whitney edge needs both the sign and the reversed controls.
        slots = np.arange(p)
        edge = p * self.edge[..., None] + np.where(self.sign[..., None] > 0, slots, p - 1 - slots)
        bubbles = np.arange(nt * p * (p - 1)).reshape(nt, -1)
        self.et = np.hstack((edge.reshape(nt, -1), p * self.nedge + bubbles))
        self.ne = p * self.nedge + bubbles.size
        self.et_line = np.arange(p * self.nedge).reshape(-1, p)
        interior = np.arange(self.nedge * (p - 1)).reshape(self.nedge, -1) + nv
        self.ez_line = np.column_stack((edges[:, 0], interior, edges[:, 1]))
        self.ez = np.empty((nt, self.ref.count), int)
        next_id = nv + interior.size
        for k, powers in enumerate(self.ref.powers):
            active = np.flatnonzero(powers)
            if len(active) == 1:
                self.ez[:, k] = self.tri[:, active[0]]
            elif len(active) == 2:
                i = next(i for i, pair in enumerate(self.pairs) if set(pair) == set(active))
                a, b = self.pairs[i]
                slot = np.where(self.sign[:, i] > 0, powers[b], powers[a])
                self.ez[:, k] = self.ez_line[self.edge[:, i], slot]
            else:
                self.ez[:, k] = next_id + np.arange(nt)
                next_id += nt
        self.nv = next_id
        self.ndof = self.ne + self.nv
        fixed = np.r_[self.et_line[pec].ravel(), self.ne + self.ez_line[pec].ravel()]
        self.free = np.setdiff1d(np.arange(self.ndof), fixed)
        self.interior = np.setdiff1d(np.arange(self.nv), self.ez_line[rim])

    def _build_shapes(self):
        # Edge Whitney forms times degree p-1 Bernstein polynomials. Two
        # independent Whitney bubbles per P(p-2) polynomial complete Np.
        ref, p = self.ref, self.order
        grad = self.grad.transpose(0, 2, 1)
        a, b = self.pairs.T
        w = self.sign[:, None, :, None] * (
            ref.nodes[None, :, a, None] * grad[:, None, b] - ref.nodes[None, :, b, None] * grad[:, None, a]
        )
        shapes = []
        for i, pair in enumerate(self.pairs):
            edge = bernstein(ref.nodes[:, pair], multiindices(p - 1, 1))
            shapes.append(w[:, :, i : i + 1] * edge[None, :, :, None])
        if p > 1:
            bubble = bernstein(ref.nodes, multiindices(p - 2, 2))
            for i in (0, 1):
                shape = bubble * ref.nodes[:, [(i + 2) % 3]]
                shapes.append(w[:, :, i : i + 1] * shape[None, :, :, None])
        self.vector = np.concatenate(shapes, axis=2)
        self.scalar = bernstein(ref.nodes, ref.powers)
        D = _derivatives(ref)
        dx, dy = (np.einsum("fi,ijk->fjk", self.grad[:, k], D) for k in range(2))
        self.curl = dx @ self.vector[..., 1] - dy @ self.vector[..., 0]
        self.grad_s = dx @ self.scalar, dy @ self.scalar
        self.sample = ref.basis(self.bary)
        self.measure = (2 * self.area)[:, None, None] * ref.mass

    def _voltage_path(self, points, edges, conductors):
        """An inner-to-outer integration path for a two-conductor cross section."""
        rim = edges[conductors]
        vertices, links = np.unique(rim, return_inverse=True)
        a, b = links.reshape(-1, 2).T
        boundary = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(vertices),) * 2)
        count, groups = connected_components(boundary, directed=False)
        if count != 2:
            return None
        rims = [vertices[groups == i] for i in range(2)]
        inner, outer = sorted(rims, key=lambda ids: np.prod(np.ptp(points[ids], axis=0)))
        weights = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
        graph = sparse.coo_matrix((weights, edges.T), shape=(len(points),) * 2).tocsr()
        dist, pred, _ = dijkstra(
            graph, directed=False, indices=inner, min_only=True, return_predecessors=True
        )
        dest = outer[np.argmin(dist[outer])]
        if not np.isfinite(dist[dest]):
            return None
        path = [dest]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        path = np.asarray(path[::-1])
        by_edge = {tuple(edge): i for i, edge in enumerate(edges)}
        ids = [by_edge[tuple(sorted(pair))] for pair in zip(path[:-1], path[1:])]
        _, first = np.unique(self.edge, return_index=True)
        cells, local = np.divmod(first[ids], 3)
        # The path follows mesh edges. Integrate each polynomial trace along
        # its own edge, with the physical tangent carrying the voltage sign.
        ends = np.eye(3)[self.pairs[local]]
        q = 1 if self.geometry is None else _TRACES[self.geometry.shape[1]].order
        # Trace times mapped tangent has degree P + Q - 1, even for N2 modes.
        points_needed = (self.trace.order + q + 1) // 2
        x, wt = np.polynomial.legendre.leggauss(max(self.order + 1, points_needed))
        line = (
            ends[:, 0, None, :] * (1 - x[None, :, None]) / 2
            + ends[:, 1, None, :] * (1 + x[None, :, None]) / 2
        )
        shape = self.trace.basis(line) @ self.to_nodes
        tangent = np.diff(points[path], axis=0)[:, None, :]
        if self.geometry is not None:
            _, jac = triangle_map(self.geometry[cells], line)
            orient = np.where(self.tri[cells, self.pairs[local, 0]] == path[:-1], 1, -1)
            db = ends[:, 1, 1:] - ends[:, 0, 1:]
            tangent = np.einsum("fi,fqid->fqd", db, jac) * (self.length * orient)[:, None, None]
        return cells, np.einsum("q,fqi,fqd->fid", wt / 2, shape, tangent)

    def terminal_voltages(self, frame):
        """Integrate only transverse TEM fields, for which voltage is path independent."""
        volts = np.full(len(frame.beta), np.nan + 0j)
        if self.voltage_path is None:
            return volts
        transverse = np.ones(len(volts), dtype=bool)
        for axial, field in ((frame.longitudinal_e, frame.electric), (frame.longitudinal_h, frame.magnetic)):
            axial_scale = np.max(abs(axial), axis=(1, 2, 3))
            transverse &= axial_scale < 1e-7 * np.max(abs(field), axis=(1, 2, 3))
        cells, line = self.voltage_path
        volts[transverse] = np.einsum("fqd,mfqd->m", line, frame.electric[transverse][:, cells])
        return volts

    def matrix(self, local, rows, cols, shape):
        i, j = np.broadcast_arrays(rows[:, :, None], cols[:, None, :])
        return sparse.coo_matrix((local.ravel(), (i.ravel(), j.ravel())), shape=shape).tocsc()

    def _rim_search(self, omega, eps, mu, impedance, lhs, rhs, transverse, center, half_loss):
        """Extend the bulk search interval for waves localized on an impedance wall."""
        z = np.asarray(impedance)[:, None]
        # Scaled decay constants of the two half-space polarizations.
        electric = -1j * omega * self.length * mu_0 * mu[self.rim_faces] / z
        magnetic = -1j * omega * self.length * epsilon_0 * eps[self.rim_faces] * z
        decay = np.concatenate((electric, magnetic))
        # A decay length longer than the aperture is covered by the bulk search.
        localized = decay[decay.real > 1]
        if not localized.size:
            return center, half_loss
        # beta² gains one squared decay constant per transverse direction.
        # Allow two at a corner. Include the imaginary spread in the search.
        target = center.real + 2 * 1.03 * localized.real.max() ** 2
        spread = 4 * localized.real * localized.imag
        lower = center.imag - half_loss + min(0, spread.min())
        upper = center.imag + half_loss + max(0, spread.max())
        if np.any(magnetic.real > 1):
            poles = _rim_ritz_values(lhs, rhs, transverse)
            right = poles[poles.real > 0]
            if len(right):
                target = max(target, 1.03 * right.real.max())
                lower = min(lower, right.imag.min())
        return target + 0.5j * (lower + upper), 0.5 * (upper - lower)

    def _pencil(self, frequency):
        """Assemble the material and rim terms without solving the eigenproblem."""
        omega = 2 * np.pi * frequency
        if self.frequency_tensors is None:
            eps = np.repeat(
                ((1 - 1j * self.medium[:, 2] / omega) / (epsilon_0 * self.medium[:, 0]))[:, None], 3, axis=1
            )
            mu = np.repeat(
                ((1 - 1j * self.medium[:, 3] / omega) / (mu_0 * self.medium[:, 1]))[:, None], 3, axis=1
            )
        else:
            eps, mu = self.frequency_tensors(frequency)
            eps, mu = eps / epsilon_0, mu / mu_0
        k2 = (omega * self.length / c) ** 2
        self.symmetry.check(eps, mu)
        e, n, ne, nv = self.et, self.ez, self.ne, self.nv

        def dot(a, b):
            return np.swapaxes(a, -1, -2) @ self._weighted(b)

        dielectric = mass = cross = stiffness = 0
        inv_rot = (1 / mu[:, [1, 0]])[:, :, None, None]
        for i in range(2):
            u, d = self.vector[..., i], self.grad_s[i]
            base = dot(u, u)
            dielectric += eps[:, i, None, None] * base
            mass += inv_rot[:, i] * base
            cross += inv_rot[:, i] * dot(u, d)
            stiffness += inv_rot[:, i] * dot(d, d)
        A = self.matrix(k2 * dielectric - dot(self.curl, self.curl) / mu[:, 2, None, None], e, e, (ne, ne))
        M = self.matrix(mass, e, e, (ne, ne))
        G = self.matrix(cross, e, n, (ne, nv))
        Q = self.matrix(
            stiffness - k2 * eps[:, 2, None, None] * dot(self.scalar, self.scalar), n, n, (nv, nv)
        )
        impedances = []
        if self.robin:
            for index, length, law in self.robin:
                if hasattr(law, "impedance"):
                    law.require_fit_frequency(frequency, purpose="DGTD eigenmode port")
                    impedance = complex(law.impedance(frequency))
                else:
                    impedance = complex(law)
                if impedance == 0 or not np.isfinite(impedance):
                    raise ValueError("Use PEC for zero impedance and finite impedance on a modal rim")
                impedances.append(impedance)
            edge, lengths, _ = zip(*self.robin)
            length = np.asarray(lengths)
            et, ez = self.et_line[list(edge)], self.ez_line[list(edge)]
            if self.geometry is None:
                transverse = _line_mass(self.order - 1) / length[:, None, None]
                axial = _line_mass(self.order) * length[:, None, None]
            else:
                transverse, axial = self.et_mass, self.ez_mass
            coeff = 1j * omega * mu_0 * self.length / np.asarray(impedances)[:, None, None]
            A -= self.matrix(coeff * transverse, et, et, (ne, ne))
            Q += self.matrix(coeff * axial, ez, ez, (nv, nv))
        # The bottom block enforces the longitudinal equation without introducing
        # a zero-beta eigenspace of arbitrary nodal potentials.
        lhs = sparse.bmat([[A, None], [G.T, Q]], format="csc")[self.free][:, self.free]
        rhs = sparse.bmat([[M, G], [None, sparse.csc_matrix((nv, nv))]], format="csc")[self.free][
            :, self.free
        ]
        return lhs, rhs, eps, mu, impedances

    def solve(self, frequency, count, residual_tolerance=1e-7, *, mode_solver="cpu"):
        lhs, rhs, eps, mu, impedances = self._pencil(frequency)
        omega = 2 * np.pi * frequency
        k2 = (omega * self.length / c) ** 2
        e, n, ne = self.et, self.ez, self.ne
        if lhs.shape[0] < count + 1:
            raise ValueError("Refine the port aperture to resolve the requested modes")
        # A purely real shift can miss the dominant branch of an anisotropic
        # lossy guide, even if every computed pair has a tiny residual. Centre
        # the search over the range of complex material wavenumbers squared.
        material_k2 = k2 * eps[:, :, None] * mu[:, None, :]
        target = material_k2.real.max() * 1.03 + 0.01
        center = target + 0.5j * (material_k2.imag.min() + material_k2.imag.max())
        half_loss = 0.5 * np.ptp(material_k2.imag)
        transverse = int(np.searchsorted(self.free, ne))
        if self.robin:
            from .port_modes import DIRECT_LIMIT

            iterative = (
                transverse > DIRECT_LIMIT if mode_solver in ("cuda", "metal")
                else lhs.shape[0] >= max(90, count + 4)
            )
            if iterative:
                center, half_loss = self._rim_search(
                    omega, eps, mu, impedances, lhs, rhs, transverse, center, half_loss
                )
        if mode_solver in ("cuda", "metal"):
            from .port_modes import port_solver

            values, vectors = port_solver(mode_solver)(
                lhs, rhs, transverse, center, count, residual_tolerance, half_loss
            )
        elif mode_solver != "cpu":
            raise ValueError("mode_solver must be 'cpu', 'cuda' or 'metal'")
        elif lhs.shape[0] < max(90, count + 4):
            values, vectors = linalg.eig(lhs.toarray(), rhs.toarray())
        else:
            lu = splu((lhs - center * rhs).astype(complex, copy=False))
            op = LinearOperator(lhs.shape, matvec=lambda x: lu.solve(rhs @ x), dtype=complex)
            candidates = min(count + 4, lhs.shape[0] - 2)
            while True:
                roots, vectors = eigs(
                    op,
                    k=candidates,
                    which="LM",
                    tol=1e-10,
                    v0=np.random.default_rng(0).normal(size=lhs.shape[0]),
                )
                values = center + 1 / roots
                needed = _candidate_count(
                    values, center, half_loss, count, candidates, lhs.shape[0]
                )
                if needed == candidates:
                    break
                candidates = needed
        good = np.flatnonzero(np.isfinite(values) & (np.abs(values) < 1e12 * max(1, target)))
        order = good[np.argsort(-values[good].real, kind="stable")[:count]]
        if len(order) < count:
            raise ValueError("The aperture has too few finite FEM eigenpairs")
        left = lhs @ vectors[:, order]
        right = (rhs @ vectors[:, order]) * values[order]
        residual = np.linalg.norm(left - right, axis=0) / np.maximum(
            np.linalg.norm(left, axis=0) + np.linalg.norm(right, axis=0), np.finfo(float).tiny
        )
        if not np.all(residual <= residual_tolerance):
            raise ValueError("Vector aperture eigenpair residual exceeded the requested tolerance")
        fields = np.zeros((self.ndof, count), complex)
        fields[self.free] = vectors[:, order]
        beta = np.sqrt(values[order]) / self.length
        beta = np.where(
            (beta.real < 0) | ((abs(beta.real) < 1e-10 / self.length) & (beta.imag > 0)), -beta, beta
        )
        if np.any(abs(beta) < 1e-12 / self.length):
            raise ValueError("A port frequency coincides with modal cutoff")
        E = np.einsum("fqid,fim->mfqd", self.vector, fields[e])
        scalar = fields[ne + n]
        grad = np.stack([np.einsum("fqi,fim->mfq", d, scalar) for d in self.grad_s], axis=-1)
        rotated = (E + grad)[..., ::-1] * [-1, 1]
        H = rotated * beta[:, None, None, None] / (omega * mu_0 * mu[None, :, None, :2])
        w = np.einsum("qi,fim->mfq", self.scalar, scalar)
        ez = 1j * beta[:, None, None] * self.length * w
        hz = (
            1j
            * np.einsum("fqi,fim->mfq", self.curl, fields[e])
            / (omega * mu_0 * self.length * mu[None, :, 2, None])
        )
        # Store physical Ez, since the auxiliary potential varies with beta.
        fields[ne:] *= 1j * self.length * beta
        # Never retain sparse LU factors across anchors.
        actions = left, rhs @ vectors[:, order], self._gauss(E, w, eps)
        return ModeFrame(
            beta,
            self.sample @ E,
            self.sample @ H,
            np.ones(count),
            self.sample @ ez[..., None],
            self.sample @ hz[..., None],
            frequency,
            residual,
            self.symmetry.physical,
            self.symmetry.mesh,
            actions,
            electric_dofs=fields,
            aperture_group=self.symmetry.aperture,
            mesh_group=self.symmetry.mesh_group,
        )

    def midpoint_residual(self, low, high, modes):
        """Test interpolated physical fields, including the full split-pair operator."""
        from .modal_refinement import relative_error

        hz = (low.frequency + high.frequency) / 2
        omega = 2 * np.pi * hz
        lhs, rhs, _, mu, _ = self._pencil(hz)
        # Rotation can couple a selected polarization to an unrequested partner.
        involved = set(modes)
        for frame in (low, high):
            for group in frame.groups:
                if involved.intersection(group):
                    involved.update(group)
        ids = sorted(involved)
        columns = np.searchsorted(ids, modes)

        def propagation(frame):
            transform = frame.transform[np.ix_(ids, ids)]
            native = frame.beta[ids] * (hz / frame.frequency)
            return np.linalg.solve(transform, native[:, None] * transform)

        beta = (propagation(low) + propagation(high)) / 2
        trial = (low.electric_dofs[:, ids] + high.electric_dofs[:, ids]) / 2
        # Recover w from physical longitudinal E only after interpolating.
        scaled = self.length * beta
        trial[self.ne:] = np.linalg.solve((1j * scaled).T, trial[self.ne:].T).T
        free = trial[self.free]
        left = (lhs @ free)[:, columns]
        right = (rhs @ free) @ (scaled @ scaled[:, columns])
        pencil = relative_error(left, right)
        scalar = trial[self.ne + self.ez]
        grad = np.stack([d @ scalar for d in self.grad_s], axis=-2)
        electric = np.einsum("fqid,fim->fqdm", self.vector, trial[self.et])
        rotated = (electric + grad)[:, :, ::-1] * np.array([-1, 1])[:, None]
        ht = (rotated @ beta[:, columns]) / (omega * mu_0 * mu[:, None, :2, None])
        hz_field = 1j * (self.curl @ trial[self.et][:, :, columns])
        hz_field /= omega * mu_0 * self.length * mu[:, None, 2, None]
        reconstructed = np.concatenate(
            (self.sample @ ht.transpose(3, 0, 1, 2),
             self.sample @ hz_field.transpose(2, 0, 1)[..., None]), axis=-1
        )
        interpolated = np.concatenate(
            ((low.magnetic[modes] + high.magnetic[modes]) / 2,
             (low.longitudinal_h[modes] + high.longitudinal_h[modes]) / 2), axis=-1
        )
        # A combined field norm remains well scaled when Hz vanishes.
        magnetic = relative_error(
            reconstructed.reshape(len(modes), -1).T, interpolated.reshape(len(modes), -1).T
        )
        return np.maximum(pencil, magnetic).max()

    def _gauss(self, E, w, eps):
        """Weak div(epsilon E) on interior scalar test functions, in scaled coordinates."""

        def assemble(local):
            out = np.zeros((self.nv, len(E)), complex)
            np.add.at(out, self.ez, local)
            return out[self.interior]

        a = sum(
            np.einsum("fqi,mfq->fim", self._weighted(d), E[..., i] * eps[None, :, None, i])
            for i, d in enumerate(self.grad_s)
        )
        b = np.einsum("fqi,mfq->fim", self._weighted(self.scalar), w * eps[None, :, None, 2])
        # Normalize by uncancelled element contributions, including for TE fields.
        return assemble(a), assemble(b), np.linalg.norm(a, axis=(0, 1)), np.linalg.norm(b, axis=(0, 1))

    def track(self, frame, previous=None, gap=None, min_overlap=0.0, **options):
        from .port_tracking import track_modes

        return track_modes(self, frame, previous, gap, min_overlap, **options)
