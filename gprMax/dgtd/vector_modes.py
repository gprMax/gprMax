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

from gprMax.eigenmode_ritz import UnresolvedSubspace, mode_blocks, orientation, project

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
    mixed_dofs: np.ndarray = None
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
        # A sheet has two material neighbours even though it is a boundary
        # for the field. Preserve its geometry for symmetry and voltage paths.
        boundary = counts == 1
        if wall_impedances:
            boundary |= np.array([tuple(edge) in wall_impedances for edge in edges])
        self.symmetry = ApertureSymmetry(
            xy, t, edges, boundary, wall_impedances, symmetry, edge_nodes, centres
        )
        corners, traces, ends, physical_edge = self._wall_traces(edges, counts, boundary)
        self.nedge = len(ends)
        face = np.empty(self.nedge, int)
        face[traces] = np.arange(len(t))[:, None]
        self.robin = []
        self.rim_faces = []
        conductors = boundary.copy()
        pec = boundary[physical_edge]
        for i in np.flatnonzero(pec):
            index = physical_edge[i]
            a, b = edges[index]
            law = wall_impedances.get((a, b))
            if law == "pmc":
                # Natural magnetic boundary. Neither an electric constraint
                # nor a conductor contributing to the TEM voltage path.
                pec[i] = conductors[index] = False
            elif law is not None:
                self.robin.append((i, np.linalg.norm(xy[b] - xy[a]), law))
                self.rim_faces.append(face[i])
                pec[i] = False
        self._number_dofs(corners, traces, ends, pec, boundary[physical_edge])
        self._build_shapes()
        self.mass = (2 * self.area * self.length**2)[:, None, None] * self.trace_mass
        self.port_xy = bary @ xy[t]
        if self.geometry is not None:
            self._map_shapes(jac)
            if self.robin:
                selected = [physical_edge[i] for i, _, _ in self.robin]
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

    def _wall_traces(self, edges, counts, boundary):
        """Separate field traces on opposite sides of an opaque, zero-thickness sheet.

        Duplicate the edge samples. At a vertex, adjacent triangle corners
        share one longitudinal value only if the material connects around
        that vertex without crossing a wall. This keeps a free tip joined
        and separates the two faces at an interior point of the strip.
        """
        sheets = np.flatnonzero(boundary & (counts == 2))
        physical = np.arange(len(edges))
        if not len(sheets):
            return self.tri, self.edge, edges, physical

        order = np.argsort(self.edge.ravel(), kind="stable")
        first = np.cumsum(counts) - counts
        second = order[first[sheets] + 1]
        traces = self.edge.copy()
        traces.flat[second] = len(edges) + np.arange(len(sheets))

        # Orient each local pair by its original global vertex numbers.
        corners = np.arange(self.tri.size).reshape(self.tri.shape)[:, self.pairs]
        pairs = np.where(self.sign[..., None] > 0, corners, corners[..., ::-1]).reshape(-1, 2)
        shared = first[~boundary]
        left = pairs[order[shared]].ravel()
        right = pairs[order[shared + 1]].ravel()
        links = sparse.coo_matrix((np.ones(len(left)), (left, right)), shape=(self.tri.size,) * 2)
        _, labels = connected_components(links, directed=False)
        ends = labels[pairs[np.r_[order[first], second]]]
        return labels.reshape(self.tri.shape), traces, ends, np.r_[physical, sheets]

    def _number_dofs(self, corners, traces, edges, pec, rim):
        p, nt = self.order, len(self.tri)
        nv = int(corners.max()) + 1
        # Globally orient edge polynomials by increasing endpoint number. A
        # reversed Whitney edge needs both the sign and the reversed controls.
        slots = np.arange(p)
        edge = p * traces[..., None] + np.where(self.sign[..., None] > 0, slots, p - 1 - slots)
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
                self.ez[:, k] = corners[:, active[0]]
            elif len(active) == 2:
                i = next(i for i, pair in enumerate(self.pairs) if set(pair) == set(active))
                a, b = self.pairs[i]
                slot = np.where(self.sign[:, i] > 0, powers[b], powers[a])
                self.ez[:, k] = self.ez_line[traces[:, i], slot]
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
        if lhs.shape[0] < count + 1:
            raise ValueError("Refine the port aperture to resolve the requested modes")
        # A purely real shift can miss the dominant branch of an anisotropic
        # lossy guide, even if every computed pair has a tiny residual. Centre
        # the search over the range of complex material wavenumbers squared.
        material_k2 = k2 * eps[:, :, None] * mu[:, None, :]
        target = material_k2.real.max() * 1.03 + 0.01
        center = target + 0.5j * (material_k2.imag.min() + material_k2.imag.max())
        half_loss = 0.5 * np.ptp(material_k2.imag)
        transverse = int(np.searchsorted(self.free, self.ne))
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
        return self._reconstruct(frequency, lhs, rhs, eps, mu, values[order], vectors[:, order],
                                 residual_tolerance)

    def _reconstruct(self, frequency, lhs, rhs, eps, mu, values, vectors, tolerance=None):
        """Evaluate the full pencil and recover physical fields from (Et, w)."""
        from .modal_refinement import pencil_error

        count = len(values)
        omega = 2 * np.pi * frequency
        e, n, ne = self.et, self.ez, self.ne
        left, mass = lhs @ vectors, rhs @ vectors
        residual = pencil_error(left, mass, values, (omega * self.length / c)**2)
        if tolerance is not None and not np.all(residual <= tolerance):
            raise ValueError("Vector aperture eigenpair residual exceeded the requested tolerance")
        fields = np.zeros((self.ndof, count), complex)
        fields[self.free] = vectors
        beta = np.sqrt(values.astype(complex)) / self.length
        beta = np.where(
            (beta.real < 0) | ((abs(beta.real) < 1e-10 / self.length) & (beta.imag > 0)), -beta, beta
        )
        cutoff = abs(values) <= 64 * np.finfo(float).eps * max(1., (omega * self.length / c)**2)
        beta[cutoff] = 0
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
        # At a TM cutoff the mixed vector can have only a scalar part.
        # Retain the finite limit after dividing all fields by beta*L.
        if cutoff.any():
            tm = cutoff & (np.linalg.norm(fields[:ne], axis=0) < 1e-9 * np.linalg.norm(fields, axis=0))
            E[tm], hz[tm] = 0, 0
            H[tm] = rotated[tm] / (self.length * omega * mu_0 * mu[None, :, None, :2])
            ez[tm] = 1j * w[tm]
        actions = None if tolerance is None else (left, mass, self._gauss(E, w, eps))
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
            mixed_dofs=vectors,
            aperture_group=self.symmetry.aperture,
            mesh_group=self.symmetry.mesh_group,
        )

    def ritz(self, low, high, modes, frequency, offset=0.0):
        """Project each tracked span, retaining the roots of split partners."""
        from .port_tracking import _flux, _tracking_vectors, _weighted

        lhs, rhs, eps, mu, _ = self._pencil(frequency)
        t = (frequency - low.frequency) / (high.frequency - low.frequency)
        s = t * (frequency + low.frequency) / (high.frequency + low.frequency)
        error, profiles = 0., {}
        for ids in mode_blocks(modes, low.groups + high.groups):
            expected = self.length**2 * ((1 - s) * low.beta[ids]**2 + s * high.beta[ids]**2)
            values, vectors = project(lhs, rhs, low.mixed_dofs[:, ids], high.mixed_dofs[:, ids], expected)
            frame = self._reconstruct(frequency, lhs, rhs, eps, mu, values, vectors)
            error = max(error, frame.residual.max())
            if offset is None:
                continue
            e, h = frame.electric, frame.magnetic
            power = _flux(self, e, h)
            diagonal = power.diagonal()
            active = (diagonal.real > 1e-7 * abs(diagonal)) & (frame.beta != 0)
            scale = np.where(active, diagonal.real, abs(diagonal))
            supported = (frame.beta != 0) & (scale > 0)
            # Align the complete power-orthonormal span before taking any
            # requested column. In a split block each native root propagates
            # independently to the launch plane.
            mix = np.eye(len(ids), dtype=complex)
            if len(ids) == 1 and supported[0]:
                mode = ids[0]
                voltage = self.terminal_voltages(frame)[0]
                if np.isfinite(voltage) and voltage:
                    phase = voltage.conjugate()
                elif low.propagating[mode] == active[0]:
                    phase = np.vdot(_tracking_vectors(self, frame)[:, 0],
                                    _tracking_vectors(self, low)[:, mode])
                else:
                    phase = np.vdot(e[0], self.mass @ low.electric[mode])
                mix[0, 0] = np.exp(1j * np.angle(phase)) / np.sqrt(scale[0])
            elif supported.all() and (active.all() or (
                not active.any() and np.all(diagonal.imag * diagonal[0].imag > 0)
            )):
                # The reactive form has opposite signs for TE and TM.
                # A same-branch doublet admits a positive magnitude metric.
                metric = power if active.all() else -1j * np.sign(diagonal[0].imag) * power
                weights, axes = np.linalg.eigh((metric + metric.conj().T) / 2)
                if weights[0] <= 1e-12 * weights[-1]:
                    raise UnresolvedSubspace("Indefinite power metric in projected aperture")
                mix = (axes / np.sqrt(weights)) @ axes.conj().T

                def columns(fields):
                    return _weighted(self, fields).reshape(len(ids), -1).T

                if np.any(low.beta[ids] == 0) or np.any(high.beta[ids] == 0):
                    mix = mix @ orientation(_tracking_vectors(self, frame) @ mix,
                                            _tracking_vectors(self, low)[:, ids],
                                            _tracking_vectors(self, high)[:, ids], t)
                else:
                    mix = mix @ orientation(columns(e) @ mix, columns(low.electric[ids]),
                                            columns(high.electric[ids]), t)
            else:
                # Do not rotate an evanescent root into an active channel.
                for j, mode in enumerate(ids):
                    if supported[j]:
                        phase = np.vdot(e[j], self.mass @ low.electric[mode])
                        mix[j, j] = np.exp(1j * np.angle(phase)) / np.sqrt(scale[j])
                    else:
                        mix[j, j] = 0
            mix *= np.exp(1j * (frame.beta[:, None] - frame.beta) * offset)
            for j, mode in enumerate(ids):
                profiles[mode] = (np.einsum("i,ifqd->fqd", mix[:, j], e),
                                  np.einsum("i,ifqd->fqd", mix[:, j], h))
        return error, profiles

    def midpoint_residual(self, low, high, modes):
        from .modal_refinement import interval_error

        return interval_error(self, low, high, modes)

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
