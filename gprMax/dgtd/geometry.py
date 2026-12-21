"""Polynomial tetrahedral maps and physical inner products for nodal DG fields."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import roots_jacobi

from .reference import ReferenceTet


@lru_cache(None)
def quadrature(dim, degree):
    """Positive simplex rule of at least the given total polynomial degree."""
    n = (degree + 2) // 2
    indices = np.array(list(product(range(n), repeat=dim))).T
    points, remainder = [], np.ones(n**dim)
    weights = np.ones_like(remainder)
    for axis, index in enumerate(indices):
        power = dim - axis - 1
        x, w = roots_jacobi(n, power, 0)
        t = (1 + x[index]) * 0.5
        weights *= w[index] / 2 ** (1 + power)
        points.append(t * remainder)
        remainder *= 1 - t
    return np.column_stack([remainder, *points]), weights


@lru_cache(None)
def geometry_basis(order):
    return ReferenceTet(order)


def control_points(op, elements):
    """Bernstein convex hull for conservative boxes, including edge bulges."""
    if getattr(op, "geometry_nodes", None) is None:
        return op.xyz[elements]
    return geometry_basis(op.geometry_order).coeff @ op.geometry_nodes[elements]


def map_points(op, elements, bary):
    if getattr(op, "geometry_nodes", None) is None:
        return bary @ op.xyz[elements]
    return geometry_basis(op.geometry_order).basis(bary) @ op.geometry_nodes[elements]


def jacobians(op, elements, bary):
    """Physical coordinate rows, reference coordinate columns."""
    if getattr(op, "geometry_nodes", None) is None:
        x = op.xyz[elements]
        j = (x[:, 1:] - x[:, :1]).transpose(0, 2, 1)
        return np.broadcast_to(j[:, None], (len(x), len(bary), 3, 3))
    x = op.geometry_nodes[elements]
    grad = (
        geometry_basis(op.geometry_order).basis(bary) @ geometry_basis(op.geometry_order).derivative
    )
    return np.einsum("dqi,kic->kqcd", grad, x - x[:, :1], optimize=True)


def reference_points(op, elements, xyz):
    """Invert paired physical points. Failed extrapolations are outside candidates."""
    ids = np.asarray(elements)
    local = xyz - op.xyz[ids, 0]
    rst = np.einsum("kij,kj->ki", op.inverse[ids], local)
    bary = np.column_stack((1 - rst.sum(1), rst))
    if getattr(op, "curved", None) is None:
        return bary
    pending = np.flatnonzero(op.curved.lookup[ids] >= 0)
    if not len(pending):
        return bary
    ref = geometry_basis(op.geometry_order)
    previous = np.full(len(ids), np.inf)
    origin = bary.copy()
    for _ in range(24):
        if not len(pending):
            break
        cells = ids[pending]
        nodes = op.geometry_nodes[cells] - op.xyz[cells, :1]
        basis = ref.basis(bary[pending])
        error = np.einsum("ki,kic->kc", basis, nodes) - local[pending]
        residual = np.max(abs(np.einsum("kij,kj->ki", op.inverse[cells], error)), axis=1)
        # Backtrack only the points whose Newton step increased the error.
        # The next iteration evaluates the reduced step alongside the other
        # candidates, without a second map evaluation on well-shaped cells.
        finite = np.isfinite(residual)
        keep = finite & (residual > 2e-13)
        bary[pending[~finite]] = np.nan
        retry = keep & (residual >= previous[pending])
        rows = pending[retry]
        bary[rows] = 0.5 * (origin[rows] + bary[rows])
        move = keep & ~retry
        rows = pending[move]
        if not len(rows):
            pending = pending[keep]
            continue
        j = np.einsum(
            "kdi,kic->kcd", (basis[move] @ ref.derivative).transpose(1, 0, 2), nodes[move]
        )
        ok = np.abs(np.linalg.det(j)) > np.finfo(float).tiny
        bary[rows[~ok]] = np.nan
        keep[move] = ok
        pending = pending[keep]
        rows = rows[ok]
        previous[rows] = residual[move][ok]
        origin[rows] = bary[rows]
        update = np.linalg.solve(j[ok], error[move][ok, :, None])[:, :, 0]
        # Near a small Jacobian the unrestricted step can span many cells.
        update /= np.maximum(1, abs(update).max(axis=1, keepdims=True))
        bary[rows, 1:] -= update
        bary[rows, 0] += update.sum(axis=1)
    bary[pending] = np.nan
    return bary


def face_geometry(op, elements, faces, bary):
    """Physical positions, outward unit normals and positive surface Jacobians."""
    elements, faces = np.asarray(elements), np.asarray(faces)
    if getattr(op, "geometry_nodes", None) is None:
        local = np.array([np.delete(np.arange(4), i) for i in range(4)])
        x = op.xyz[elements[:, None], local[faces]]
        tangents = x[:, 1:] - x[:, :1]
        cross = np.cross(tangents[:, 0], tangents[:, 1])
        area = np.linalg.norm(cross, axis=1)
        shape = (len(elements), len(bary))
        return (
            bary @ x,
            np.broadcast_to(op.faces[elements, faces, None, :3], (*shape, 3)),
            np.broadcast_to(area[:, None], shape),
        )
    x = op.geometry_nodes[elements[:, None], geometry_basis(op.geometry_order).faces[faces]]
    positions = geometry_basis(op.geometry_order).triangle.basis(bary) @ x
    b = np.column_stack((bary, np.zeros(len(bary))))
    grad = (
        geometry_basis(op.geometry_order).basis(b)
        @ geometry_basis(op.geometry_order).derivative[
            :2, :, geometry_basis(op.geometry_order).faces[3]
        ]
    )
    ds, dt = (g @ (x - x[:, :1]) for g in grad)
    normal = np.cross(ds, dt)
    # With local vertices in increasing order, omitting odd vertices reverses
    # the reference orientation. Virtual guides can have either winding.
    sign = (1 - 2 * (faces.astype(int) % 2)) * np.sign(np.linalg.det(op.inverse[elements]))
    normal *= sign[:, None, None]
    surface = np.linalg.norm(normal, axis=-1)
    if not np.all(np.isfinite(surface) & (surface > 0)):
        raise ValueError("Degenerate DGTD high-order face")
    return positions, normal / surface[..., None], surface


def mass_matrices(op, elements):
    elements = np.asarray(elements)
    det = 1 / abs(np.linalg.det(op.inverse[elements]))
    mass = det[..., None, None] * op.ref.mass
    if getattr(op, "curved", None) is not None:
        rows = op.curved.lookup[elements]
        active = rows >= 0
        mass[active] = op.curved.mass[rows[active]]
    return mass


def face_lifts(op, elements, faces):
    """M_K^{-1} times the physical scalar face mass, including the trace."""
    elements, faces = np.asarray(elements), np.asarray(faces)
    lift = op.ref.lift[faces] * op.faces[elements, faces, 3, None, None]
    if getattr(op, "curved", None) is not None:
        rows = op.curved.lookup[elements]
        active = rows >= 0
        lift[active] = op.curved.lift[rows[active], faces[active]]
    return lift


def _peak(mass, form):
    """Largest generalized eigenvalue on each element."""
    inverse = np.linalg.inv(np.linalg.cholesky(mass))
    return np.linalg.eigvalsh(inverse @ form @ inverse.swapaxes(-1, -2))[:, -1]


class CurvedElements:
    """Precompute mapped operators only for elements with non-affine edges."""

    @classmethod
    def build(cls, op, mesh):
        op.geometry_nodes = None
        op.geometry_order = 3 if "tet20" in mesh else 2 if "tet10" in mesh else 1
        if op.geometry_order == 1:
            return None
        ref = geometry_basis(op.geometry_order)
        conn = mesh["tet20" if op.geometry_order == 3 else "tet10"]
        if conn.shape != (op.k, ref.count) or not np.array_equal(
            conn[:, ref.nodes.argmax(0)], op.tets
        ):
            raise ValueError("Inconsistent high-order DGTD corner connectivity")
        op.geometry_nodes = op.vertices[conn]
        departure = np.max(
            abs(op.geometry_nodes - geometry_basis(op.geometry_order).nodes @ op.xyz), axis=(1, 2)
        )
        span = np.ptp(op.xyz, axis=1).max(axis=1)
        tolerance = 64 * np.finfo(float).eps * np.max(abs(op.xyz), axis=(1, 2))
        ids = np.flatnonzero(departure > 1e-11 * span + tolerance).astype(np.int32)
        return cls(op, ids) if len(ids) else None

    def __init__(self, op, ids):
        self.ids = ids
        self.lookup = np.full(op.k, -1, np.int32)
        self.lookup[ids] = np.arange(len(ids))
        k, n, nf = len(ids), op.n, op.nf
        p = op.ref.order
        # A degree-q map has determinant degree 3(q-1) and cofactor degree 2(q-1).
        b, w = quadrature(3, 2 * p + 3 * (op.geometry_order - 1))
        v = op.ref.basis(b)
        grad = v @ op.ref.derivative
        self.bary, self.weights = quadrature(2, 2 * p + 2 * op.geometry_order)
        self.trace = op.ref.triangle.basis(self.bary)
        self.nq = len(self.bary)
        self.mass = np.empty((k, n, n))
        self.derivative = np.empty((k, 3, n, n))
        self.lift = np.empty((k, 4, n, nf))
        self.normals = np.empty((k, 4, self.nq, 3))
        self.surface = np.empty((k, 4, self.nq))
        self.rate_scale = np.empty(k)
        self.trace_peak = np.empty(k)
        for start in range(0, k, 128):
            part = slice(start, start + 128)
            cells = ids[part]
            j = jacobians(op, cells, b)
            signed = np.linalg.det(j)
            if not np.all(
                np.isfinite(signed) & (signed * np.linalg.det(op.inverse[cells])[:, None] > 0)
            ):
                raise ValueError("Inverted or degenerate DGTD high-order tetrahedron")
            weight = w * abs(signed)
            mass = self.mass[part] = v.T @ (weight[..., None] * v)
            inv = np.linalg.inv(mass)
            metric = np.linalg.inv(j)
            stiff = np.einsum(
                "qi,kqdr,dqj->krij", v, weight[..., None, None] * metric, grad, optimize=True
            )
            self.derivative[part] = inv[:, None] @ stiff
            trace_mass = np.zeros_like(mass)
            flat_trace = np.zeros_like(mass)
            for f, nodes in enumerate(op.ref.faces):
                faces = np.full(len(cells), f)
                _, normal, surface = face_geometry(op, cells, faces, self.bary)
                self.normals[part, f] = normal
                self.surface[part, f] = surface
                face_mass = self.trace.T @ ((self.weights * surface)[..., None] * self.trace)
                self.lift[part, f] = inv[:, :, nodes] @ face_mass
                ix = np.ix_(np.arange(len(cells)), nodes, nodes)
                trace_mass[ix] += face_mass
                flat_trace[ix] += op.faces[cells, f, 3, None, None] * op.ref.triangle.mass
            # Preserve the calibrated affine CFL or shorten it for increases
            # in either the trace or the physical volume derivative norm.
            peak = self.trace_peak[part] = _peak(mass, trace_mass)
            ratio = peak / _peak(op.ref.mass, flat_trace)
            a = np.einsum("dqi,kdr->krqi", grad, op.inverse[cells], optimize=True)
            affine = np.einsum("krqi,krqj,q->kij", a, a, w, optimize=True)
            a = np.einsum("dqi,kqdr->krqi", grad, metric, optimize=True)
            curved = np.einsum("krqi,krqj,kq->kij", a, a, weight, optimize=True)
            volume = np.sqrt(_peak(mass, curved) / _peak(op.ref.mass, affine))
            self.rate_scale[part] = np.maximum(1, np.maximum(ratio, volume))
