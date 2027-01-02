"""Direct integration of DG electric loss where a cube cuts a tissue tetrahedron."""

from functools import lru_cache

import numpy as np

from .geometry import geometry_basis, jacobians, quadrature
from .reference import bernstein


@lru_cache(None)
def _subdivision(order):
    """Return maps from the eight midpoint children to a parent tetrahedron."""
    a, b, c, d = np.eye(4)
    ab, ac, ad, bc, bd, cd = (
        (i + j) / 2 for i, j in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))
    )
    # Keep the vertices in path order so the central ac-bd split produces
    # similar children on the reference path simplex at every level.
    children = np.array(
        [
            [a, ab, ac, ad],
            [ab, b, bc, bd],
            [ac, bc, c, cd],
            [ad, bd, cd, d],
            [ab, ac, ad, bd],
            [ac, ad, bd, cd],
            [ac, bc, bd, cd],
            [ab, ac, bc, bd],
        ]
    )
    ref = geometry_basis(order)
    restriction = ref.coeff @ bernstein(ref.nodes @ children, ref.powers)
    return children, restriction


def _basis(ref, bary):
    """Nodal shape functions, avoiding large power tables for the common P1/P2 cuts."""
    if ref.order == 1:
        return bary
    if ref.order == 2:
        i, j = np.triu_indices(4)
        shape = 4 * bary[..., i] * bary[..., j]
        shape[..., i == j] = bary * (2 * bary - 1)
        return shape
    # Nodal Lagrange basis on the equispaced simplex. Each coordinate
    # contributes a falling factorial binomial(p*lambda, alpha).
    factors = np.ones((*bary.shape, ref.order + 1))
    for k in range(ref.order):
        factors[..., k + 1] = factors[..., k] * (ref.order * bary - k) / (k + 1)
    values = np.ones((*bary.shape[:-1], ref.count))
    for axis, powers in enumerate(ref.powers.T):
        values *= np.take(factors[..., axis, :], powers, axis=-1)
    return values


def _barycentric(vertices, origin, inverse):
    rst = (vertices - origin[:, None]) @ inverse.transpose(0, 2, 1)
    return np.concatenate((1 - rst.sum(axis=2, keepdims=True), rst), axis=2)


def _det(matrix):
    """Absolute determinant on the last two axes of a batch of 3x3 matrices."""
    a, b, c = np.moveaxis(matrix, -1, 0)
    return abs(np.einsum("...i,...i->...", a, np.cross(b, c)))


def _det_vertices(vertices):
    return _det(vertices[:, 1:] - vertices[:, :1])


def _curved_pieces(control, lower, upper, order):
    """Yield (pair index, parent barycentric vertices) for mapped intersections.

    Only the intersection boundary is linearised. A Bernstein control hull
    bounds each child's departure from its chord on each active cutting
    axis. A fully interior child retains its exact parent map.
    """
    from gprMax.cython.sar_tetra import pieces

    ref = geometry_basis(order)
    corners = ref.nodes.argmax(axis=0)
    children, restriction = _subdivision(order)
    ids = np.arange(len(control))
    bary = np.broadcast_to(np.eye(4), (len(ids), 4, 4))
    # Make the chord target independent of the moving cube walls so an
    # expanding cube always intersects the same piecewise-linear map.
    # Four midpoint levels bound work on strongly bowed faces.
    span = np.ptp(control, axis=1)
    tolerance = 0.0005 * span
    for level in range(5):
        lo, hi = control.min(axis=1), control.max(axis=1)
        left, right = lower[ids], upper[ids]
        active = (lo < left) | (hi > right)
        inside = ~active.any(axis=1)
        if inside.any():
            yield ids[inside], bary[inside]
        cut = ~inside & ((hi > left) & (lo < right)).all(axis=1)
        if not cut.any():
            return
        control, ids, bary = control[cut], ids[cut], bary[cut]
        xyz = control[:, corners]
        if level == 4:
            split = np.zeros(len(ids), bool)
        else:
            error = abs(control - ref.nodes @ xyz).max(axis=1)
            split = (error > tolerance[ids]).any(axis=1)
            # If every cutting coordinate is affine, the cut planes in
            # parent coordinates are already exact at any subdivision.
            split &= ((error > 1e-13 * span[ids]) & active[cut]).any(axis=1)
        if not split.all():
            leaf = np.flatnonzero(~split)
            pair = ids[leaf]
            hit, physical = pieces(xyz[leaf], lower[pair], upper[pair])
            if len(hit):
                # The Cython clipper returns only nondegenerate pieces.
                source = leaf[hit]
                v = xyz[source]
                inverse = np.linalg.inv((v[:, 1:] - v[:, :1]).transpose(0, 2, 1))
                mapped = _barycentric(physical, v[:, 0], inverse)
                yield ids[source], mapped @ bary[source]
        if not split.any():
            return
        ids = np.repeat(ids[split], 8)
        bary = (children @ bary[split, None]).reshape(-1, 4, 4)
        control = (restriction @ control[split, None]).reshape(-1, ref.count, 3)


class CubeIntegrals:
    """Integrate pairs of selected tetrahedra and axis-aligned boxes in metres.

    Rows index the monitor's selected elements. One geometry is shared by
    all frequencies. Electric fields have axes frequency, row, node, xyz.
    """

    def __init__(self, monitor, electric, scale, valid):
        self.op = monitor.op
        self.ref = self.op.ref
        self.elements = monitor.elements
        self.electric = electric
        self.sigma = monitor.sigma
        self.factor = 0.5 * abs(scale) ** 2
        self.active = np.flatnonzero(valid)
        self.curved = np.zeros(len(self.elements), dtype=bool)
        if getattr(self.op, "curved", None) is not None:
            self.curved = self.op.curved.lookup[self.elements] >= 0
            self.order = self.op.geometry_order
            cells = self.elements[self.curved]
            self.index = self.curved.cumsum() - 1
            geom = geometry_basis(self.order)
            grad = geometry_basis(self.order - 1)
            self.control = geom.coeff @ self.op.geometry_nodes[cells]
            self.jac = jacobians(self.op, cells, grad.nodes).reshape(
                len(cells), grad.count, 9
            )

    def measure(self, rows, lower, upper):
        """Return clipped tissue volumes in m³, one per pair."""
        from gprMax.cython.sar_tetra import volumes

        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        result = np.zeros(len(rows))
        curved = self.curved[rows]
        flat = ~curved
        if flat.any():
            xyz = np.ascontiguousarray(
                self.op.xyz[self.elements[rows[flat]]], dtype=float
            )
            result[flat] = volumes(xyz, lower[flat], upper[flat])
        if curved.any():
            self._integrate_mapped(rows, lower, upper, np.flatnonzero(curved), result)
        return result

    def power(self, rows, lower, upper):
        """Return absorbed power in W by pair and frequency, zero in masked bins."""
        from gprMax.cython.sar_tetra import pieces

        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        result = np.zeros((len(rows), len(self.factor)))
        curved = self.curved[rows]
        flat = np.flatnonzero(~curved)
        for start in range(0, len(flat), 4096):
            idx = flat[start : start + 4096]
            cells = self.elements[rows[idx]]
            corners = np.ascontiguousarray(self.op.xyz[cells], dtype=float)
            hit, xyz = pieces(corners, lower[idx], upper[idx])
            if not len(hit):
                continue
            cells = cells[hit]
            bary = _barycentric(xyz, self.op.xyz[cells, 0], self.op.inverse[cells])
            self._affine_power(rows, idx[hit], bary, _det_vertices(xyz), result)
        if curved.any():
            self._integrate_mapped(rows, lower, upper, np.flatnonzero(curved), result)
        return result

    def _affine_power(self, rows, idx, bary, det, result):
        # Polynomial restriction preserves degree P. The existing reference
        # mass matrix integrates the squared field exactly through degree 2P.
        block = max(1, 400_000 // self.ref.count**2)
        for start in range(0, len(idx), block):
            part = slice(start, start + block)
            local = rows[idx[part]]
            basis = _basis(self.ref, self.ref.nodes @ bary[part])
            for i in self.active:
                field = basis @ self.electric[i, local]
                norm = np.einsum(
                    "knc,knc->kc", field.conj(), self.ref.mass @ field
                ).real
                loss = (self.sigma[i, local] * norm).sum(axis=1)
                np.add.at(result[:, i], idx[part], self.factor[i] * det[part] * loss)

    def _integrate_mapped(self, rows, lower, upper, indices, result):
        # A Q-order geometry has a degree 3(Q-1) Jacobian determinant.
        # Evaluate its true metric even on a partially clipped child.
        power = result.ndim == 2
        degree = 3 * (self.order - 1) + (2 * self.ref.order if power else 0)
        quad, weights = quadrature(3, degree)
        grad = geometry_basis(self.order - 1)
        block = max(1, 400_000 // (len(weights) * max(self.ref.count, 9)))
        for first in range(0, len(indices), 16):
            idx = indices[first : first + 16]
            cells = self.index[rows[idx]]
            control, jac = self.control[cells], self.jac[cells]
            for hit, bary in _curved_pieces(
                control, lower[idx], upper[idx], self.order
            ):
                for start in range(0, len(hit), block):
                    part = slice(start, start + block)
                    pairs = idx[hit[part]]
                    points = quad @ bary[part]
                    J = _basis(grad, points) @ jac[hit[part]]
                    metric = _det(J.reshape(*J.shape[:2], 3, 3))
                    w = weights * metric * _det_vertices(bary[part, :, 1:])[:, None]
                    if not power:
                        np.add.at(result, pairs, w.sum(axis=1))
                        continue
                    basis = _basis(self.ref, points)
                    local = rows[pairs]
                    for i in self.active:
                        field = basis @ self.electric[i, local]
                        norm = np.einsum("kq,kqc->kc", w, abs(field) ** 2)
                        loss = (self.sigma[i, local] * norm).sum(axis=1)
                        np.add.at(result[:, i], pairs, self.factor[i] * loss)
