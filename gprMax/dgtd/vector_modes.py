"""Mixed triangular edge/nodal Maxwell eigenproblem on a PEC-bounded aperture.

Phasors use exp(+i omega t - i beta z). The unknowns are transverse E and
w = E_longitudinal/(i beta L), with transverse coordinates scaled by L.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import LinearOperator, eigs, splu

from gprMax.eigenmode_tracking import _canonical_subspace_transform, _persistent_groups


@dataclass
class ModeFrame:
    beta: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    overlap: np.ndarray
    longitudinal_e: np.ndarray
    longitudinal_h: np.ndarray


class ApertureFEM:
    """Lowest-order Nédélec transverse and continuous P1 longitudinal fields."""

    pairs = np.array(((0, 1), (1, 2), (2, 0)))
    quadrature = np.eye(3) / 2 + 1 / 6

    def __init__(self, points, triangles, medium, bary):
        self.length = np.max(np.ptp(points, axis=0))
        xy = (points - points.min(axis=0)) / self.length
        t = self.tri = np.asarray(triangles, dtype=int)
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
        self.free = np.r_[
            np.flatnonzero(counts == 2), self.nedge + np.setdiff1d(np.arange(len(points)), edges[counts == 1])
        ]
        self.ndof = self.nedge + len(points)
        self.medium = medium
        self.bary = bary
        self.basis = self.edge_basis(bary)
        self.quad = self.edge_basis(self.quadrature)
        grad = self.grad.transpose(0, 2, 1)
        a, b = self.pairs.T
        self.curl = 2 * self.sign * (grad[:, a, 0] * grad[:, b, 1] - grad[:, a, 1] * grad[:, b, 0])
        self.frame_weight = np.sqrt(self.area[:, None, None] / len(bary))
        self.port_xy = bary @ ((points - points.min(axis=0)) / np.ptp(points, axis=0))[t]
        self.voltage_path = self._voltage_path(points, edges, counts, bary)

    def _voltage_path(self, points, edges, counts, bary):
        """An inner-to-outer integration path for a two-conductor cross section."""
        rim = edges[counts == 1]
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
        dist, pred, _ = dijkstra(graph, directed=False, indices=inner, min_only=True, return_predecessors=True)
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
        # Nedelec-1 is affine on a triangle: its edge midpoint integrates exactly.
        midpoint = np.eye(3)[self.pairs[local]].mean(axis=1)
        return cells, midpoint @ np.linalg.pinv(bary), np.diff(points[path], axis=0)

    def terminal_voltages(self, frame):
        """Integrate only transverse TEM fields, for which voltage is path independent."""
        volts = np.full(len(frame.beta), np.nan + 0j)
        if self.voltage_path is None:
            return volts
        transverse = np.ones(len(volts), dtype=bool)
        for axial, field in ((frame.longitudinal_e, frame.electric), (frame.longitudinal_h, frame.magnetic)):
            axial_scale = np.max(abs(axial), axis=(1, 2, 3))
            transverse &= axial_scale < 1e-7 * np.max(abs(field), axis=(1, 2, 3))
        cells, shape, tangent = self.voltage_path
        volts[transverse] = np.einsum("fq,mfqd,fd->m", shape, frame.electric[transverse][:, cells], tangent)
        return volts

    def initial_basis(self, basis):
        """Orient the aperture basis using spatial moments in physical transverse axes."""
        q, r = np.linalg.qr(basis)
        field = q.reshape(*self.port_xy.shape, -1)
        moments = []
        for degree in range(5):
            for i in range(degree + 1):
                profile = np.cos(i * np.pi * self.port_xy[..., 0]) * np.cos((degree - i) * np.pi * self.port_xy[..., 1])
                moments.extend(np.einsum("fq,fqdr->dr", profile * self.frame_weight[..., 0], field.conj()))
        # Choose a repeatable polarization on opposite ports and on independently
        # meshed cuts. Ignore small leakage into symmetry-forbidden moments.
        moments = np.array(moments).T
        chosen = []
        for _ in range(q.shape[1]):
            norms = np.linalg.norm(moments, axis=0)
            if norms.max() < 1e-6:
                return _canonical_subspace_transform(basis)
            pivot = np.flatnonzero(norms > 0.05 * norms.max())[0]
            v = moments[:, pivot] / norms[pivot]
            chosen.append(v)
            moments = moments - v[:, None] * (v.conj() @ moments)
        return np.linalg.solve(r, np.column_stack(chosen))

    def edge_basis(self, bary):
        a, b = self.pairs.T
        grad = self.grad.transpose(0, 2, 1)
        return self.sign[:, None, :, None] * (
            bary[None, :, a, None] * grad[:, None, b] - bary[None, :, b, None] * grad[:, None, a]
        )

    def matrix(self, local, rows, cols, shape):
        i, j = np.broadcast_arrays(rows[:, :, None], cols[:, None, :])
        return sparse.coo_matrix((local.ravel(), (i.ravel(), j.ravel())), shape=shape).tocsc()

    def solve(self, frequency, count, residual_tolerance=1e-7):
        omega = 2 * np.pi * frequency
        eps = (1 - 1j * self.medium[:, 2] / omega) / (epsilon_0 * self.medium[:, 0])
        mu = (1 - 1j * self.medium[:, 3] / omega) / (mu_0 * self.medium[:, 1])
        k2 = (omega * self.length / c) ** 2
        area = self.area
        g = self.grad.transpose(0, 2, 1)
        mass = np.einsum("fqin,fqjn->fij", self.quad, self.quad) / 3
        cross = np.einsum("fin,fjn->fij", self.quad.mean(axis=1), g)
        stiffness = np.einsum("fin,fjn->fij", g, g)
        curl = self.curl[:, :, None] * self.curl[:, None, :]
        e, n = self.edge, self.tri
        ne, nv = self.nedge, self.ndof - self.nedge
        inv = (area / mu)[:, None, None]
        dielectric = (area * eps * k2)[:, None, None]
        A = self.matrix(dielectric * mass - inv * curl, e, e, (ne, ne))
        M = self.matrix(inv * mass, e, e, (ne, ne))
        G = self.matrix(inv * cross, e, n, (ne, nv))
        Q = self.matrix(inv * stiffness - dielectric * (1 + np.eye(3)) / 12, n, n, (nv, nv))
        # The bottom block enforces the longitudinal equation without introducing
        # a zero-beta eigenspace of arbitrary nodal potentials.
        lhs = sparse.bmat([[A, None], [G.T, Q]], format="csc")[self.free][:, self.free]
        rhs = sparse.bmat([[M, G], [None, sparse.csc_matrix((nv, nv))]], format="csc")[self.free][:, self.free]
        if lhs.shape[0] < count + 1:
            raise ValueError("Refine the port aperture to resolve the requested modes")
        target = k2 * np.max((eps * mu).real) * 1.03 + 0.01
        if lhs.shape[0] < max(90, count + 4):
            values, vectors = linalg.eig(lhs.toarray(), rhs.toarray())
        else:
            lu = splu(lhs - target * rhs)
            op = LinearOperator(lhs.shape, matvec=lambda x: lu.solve(rhs @ x), dtype=complex)
            roots, vectors = eigs(
                op,
                k=min(count + 4, lhs.shape[0] - 2),
                which="LM",
                tol=1e-10,
                v0=np.random.default_rng(0).normal(size=lhs.shape[0]),
            )
            values = target + 1 / roots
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
        beta = np.where((beta.real < 0) | ((abs(beta.real) < 1e-10 / self.length) & (beta.imag > 0)), -beta, beta)
        if np.any(abs(beta) < 1e-12 / self.length):
            raise ValueError("A port frequency coincides with modal cutoff")
        E = np.einsum("fqid,fim->mfqd", self.basis, fields[e])
        F = np.einsum("fdi,fim->mfd", self.grad, fields[self.nedge + n])
        rotated = (E + F[:, :, None, :])[..., ::-1] * [-1, 1]
        H = rotated * (beta[:, None] / (omega * mu_0 * mu))[..., None, None]
        ez = 1j * beta[:, None, None] * self.length * np.einsum("qi,fim->mfq", self.bary, fields[self.nedge + n])
        hz = 1j * np.einsum("fi,fim->mf", self.curl, fields[e]) / (omega * mu_0 * self.length * mu)
        return ModeFrame(beta, E, H, np.ones(count), ez[..., None], hz[..., None, None])

    def track(self, frame, previous=None, gap=1e-7, min_overlap=0.0):
        """Align repeated eigenspaces and fix each phase in the aperture field metric."""

        def features(e):
            mat = (e * self.frame_weight).reshape(len(e), -1).T
            return mat / np.linalg.norm(mat, axis=0)

        norms = np.linalg.norm((frame.electric * self.frame_weight).reshape(len(frame.beta), -1), axis=1)
        for x in (frame.electric, frame.magnetic, frame.longitudinal_e, frame.longitudinal_h):
            x /= norms[:, None, None, None]
        new = features(frame.electric)
        old = None if previous is None else features(previous.electric)
        if old is not None:
            _, perm = linear_sum_assignment(-abs(old.conj().T @ new) ** 2)
            frame.beta = frame.beta[perm]
            for name in ("electric", "magnetic", "longitudinal_e", "longitudinal_h"):
                setattr(frame, name, getattr(frame, name)[perm])
            new = new[:, perm]
        for group in _persistent_groups(frame.beta * self.length, gap):
            idx = list(group)
            basis = new[:, idx]
            if old is None:
                # A deterministic gauge also fixes the phase of singleton modes.
                transform = self.initial_basis(basis)
            else:
                # A non-Hermitian eigensolver can return a nonorthogonal basis
                # even at an ordinary repeated eigenvalue.
                q, r = np.linalg.qr(basis)
                u, _, vh = np.linalg.svd(q.conj().T @ old[:, idx], full_matrices=False)
                transform = np.linalg.solve(r, u @ vh)
            for x in (frame.electric, frame.magnetic, frame.longitudinal_e, frame.longitudinal_h):
                x[idx] = np.einsum("ifqd,ij->jfqd", x[idx], transform)
        if old is not None:
            frame.overlap = abs((old.conj() * features(frame.electric)).sum(axis=0)) ** 2
            if np.any(frame.overlap < min_overlap):
                raise ValueError("Port mode overlap is too small; add intermediate frequency anchors")
        return frame
