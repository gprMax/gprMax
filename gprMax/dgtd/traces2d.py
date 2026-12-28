"""Conforming two-sided DG traces on oriented, straight cuts of a triangle mesh."""

from functools import cached_property, lru_cache

import numpy as np
from scipy import sparse

from .geometry import quadrature
from .reference import Simplex, bernstein, multiindices


def in_plane(point, mode):
    """Return coordinates in the right-handed cyclic (u,v,w) basis."""
    w = mode.invariant_axis
    xyz = np.asarray(point, dtype=float)
    if xyz.shape != (3,) or not (np.isposinf(xyz[w]) or np.isfinite(xyz[w])):
        raise ValueError("A 2D DGTD cut requires a finite value or +inf on the invariant axis")
    uv = xyz[[(w + 1) % 3, (w + 2) % 3]]
    if not np.isfinite(uv).all():
        raise ValueError("A 2D DGTD cut needs finite in-plane coordinates")
    return uv


def rectangle(obj, mode):
    lo, hi = (in_plane(obj.kwargs[key], mode) for key in ("p1", "p2"))
    if np.any(hi <= lo):
        raise ValueError("A 2D TF/SF or NTFF contour needs two strictly ordered corners")
    for axis in range(2):
        for sign in (-1, 1):
            a, b = lo.copy(), hi.copy()
            a[axis] = b[axis] = (lo if sign < 0 else hi)[axis]
            yield a, b, sign


def port_line(obj, mode, launch=False):
    p = obj.kwargs
    a, b = (in_plane(p[key], mode) for key in ("p1", "p2"))
    normal = np.flatnonzero(a == b)
    if len(normal) != 1 or p["direction"] not in ("+", "-"):
        raise ValueError("A 2D port needs an axis-aligned line and direction '+' or '-'")
    sign = 1 if p["direction"] == "+" else -1
    if launch:
        delta = sign * float(p.get("launch_offset", 0))
        a[normal] -= delta
        b[normal] -= delta
    return np.minimum(a, b), np.maximum(a, b), sign


def line_derivative(ref, bary):
    """Derivative of a nodal line basis with respect to its second barycentric coordinate."""
    lower = bernstein(bary, multiindices(ref.order - 1, 1))
    return ref.order * lower @ np.diff(ref.coeff, axis=0)


@lru_cache(None)
def line_rule(p, q):
    """Field interpolation, derivatives and geometric interpolation on [0, 1]."""
    bary, weights = quadrature(1, 2 * p + 4 * q + 5)
    field, geometry = Simplex(p, 1), Simplex(q, 1)
    return (
        field.basis(bary),
        line_derivative(field, bary),
        geometry.basis(bary),
        line_derivative(geometry, bary),
        weights,
    )


@lru_cache(None)
def _indices(order):
    powers = multiindices(order, 2)
    # For edge opposite i the varying coordinate runs from vertex i+1 to i+2.
    ids = []
    for i in range(3):
        local = np.flatnonzero(powers[:, i] == 0)
        ids.append(local[np.argsort(powers[local, (i + 2) % 3])])
    return np.array(ids)


class LineDFT:
    """Stream edge-node spectra for a one-sided port or a two-sided DG cut."""

    def __init__(self, ids, count):
        self.ids, self.count = ids, count
        self.record = None

    @cached_property
    def total(self):
        """Allocate host storage only when the backend needs it."""
        return np.zeros((self.count, *self.ids.shape[1:], 3), complex)

    def bind_device(self, state):
        """Keep all field samples on a backend with a streaming surface DFT."""
        indices = (3 * self.ids[..., None] + np.arange(3)).ravel()
        if hasattr(state, "gpudata"):
            from .native_ntff import _cuda_surface_dft

            if state.size > np.iinfo(np.int32).max:
                raise ValueError("DGTD line DFT exceeds the CUDA index range")
            self.sums, self.record = _cuda_surface_dft(
                indices.astype(np.int32), self.count, field_dtype=state.dtype
            )
        elif hasattr(state, "bind_surface_dft"):
            device = state.bind_surface_dft(indices, self.count)
            self.sums, self.record = device.sums, device.record
        else:
            return False
        self.state = state
        return True

    def sample(self, state, weights):
        if self.record is not None:
            self.record(self.state, weights)
        else:
            traces = state.reshape(-1, 3)[self.ids]
            fields = traces[0] if len(traces) == 1 else traces.mean(axis=0)
            self.total += weights[:, None, None, None] * fields

    def spectrum(self):
        """Average the two limits after the DFT, only at checkpoints or output."""
        if self.record is None:
            return self.total
        data = self.sums.get()
        if data.dtype == np.float32:
            data = data.view(np.complex64)
        return data.reshape(self.count, *self.ids.shape, 3).mean(axis=1, dtype=complex)


class LineTrace:
    """Edges ordered along increasing transverse coordinate with two DG limits."""

    def __init__(self, op, a, b, sign, *, guide=None):
        self.axis = axis = np.flatnonzero(a == b)[0]
        self.transverse = t = 1 - axis
        self.normal = sign * np.eye(2)[axis]
        self.tangent = np.array([-self.normal[1], self.normal[0]])
        self.op = op
        self.p = op.ref.order
        self.q = op.geometry_order
        scale = np.max(b - a)
        tol = max(1e-9 * scale, 1e-14 * np.max(np.abs([a, b])))
        on = (np.abs(op.xyz[..., axis] - a[axis]) <= tol) & (
            (op.xyz[..., t] >= a[t] - tol) & (op.xyz[..., t] <= b[t] + tol)
        )
        if guide is None:
            on[op.physical_count:] = False
        else:
            on[: guide.elements[0]] = False
            on[guide.elements[-1] + 1 :] = False
        self.guide = guide
        k, f = np.where(
            (on.sum(axis=1)[:, None] == 2) & ~on & (sign * (op.xyz[..., axis] - a[axis]) < 0)
        )
        xy = op.xyz[k[:, None], _indices(1)[f]]
        order = np.argsort(xy[..., t].min(axis=1))
        k, f = k[order], f[order]
        other = op.plus[k, f]
        if not len(k) or np.any(other < 0):
            raise ValueError("2D DGTD cuts require a complete conforming interior mesh line")
        face = op.other[k, f]

        def indices(cells, faces, order):
            ids = _indices(order)[faces]
            ends = op.xyz[cells[:, None], _indices(1)[faces], t]
            return np.where((ends[:, :1] < ends[:, 1:]), ids, ids[:, ::-1])

        self.geometry = geometry = op.geometry_nodes[k[:, None], indices(k, f, self.q)]
        edges = geometry[..., t]
        if (
            np.any(np.abs(geometry[..., axis] - a[axis]) > tol)
            or abs(edges[0, 0] - a[t]) > tol
            or abs(edges[-1, -1] - b[t]) > tol
            or np.any(np.abs(edges[1:, 0] - edges[:-1, -1]) > tol)
            or not np.allclose(
                geometry,
                op.geometry_nodes[other[:, None], indices(other, face, self.q)],
                rtol=0,
                atol=tol,
            )
        ):
            raise ValueError("2D DGTD cuts require contiguous, conforming straight edges")
        self.cells = np.array([k, other])
        self.nodes = np.array([indices(k, f, self.p), indices(other, face, self.p)])
        self.uv = op.uv[k[:, None], self.nodes[0]]
        self.ids = self.cells[..., None] * op.n + self.nodes
        self.basis, _, mapped, derivative, w = line_rule(self.p, self.q)
        self.points = mapped @ geometry
        self.weights = ((edges - edges[:, :1]) @ derivative.T) * w
        if np.any(self.weights <= 0):
            raise ValueError("Nonpositive Jacobian on a 2D DGTD cut")

    def lift(self, sign=1):
        """Map a plus-trace correction to the two signed curl lifts.

        A positive sign places the total field behind the oriented line.
        Read the off-diagonal blocks of the assembled operator so that the
        correction uses exactly its numerical flux, including penalties.
        """
        rows, cols, values = [], [], []
        width = self.op.n * 3
        for side in (0, 1):
            for i, elem in enumerate(self.cells[side]):
                src = (3 * self.ids[1 - side, i, :, None] + np.arange(3)).ravel()
                block = self.op.curl[elem * width : (elem + 1) * width, :][:, src].tocoo()
                rows.append(elem * width + block.row)
                cols.append(i * len(src) + block.col)
                values.append((sign if side == 0 else -sign) * block.data)
        dofs, local = np.unique(np.concatenate(rows), return_inverse=True)
        matrix = sparse.csr_matrix(
            (np.concatenate(values), (local, np.concatenate(cols))),
            shape=(len(dofs), 3 * self.ids[0].size),
        )
        return dofs, matrix

    def sample(self, state):
        """Arithmetic mean of the two traces at DG edge nodes."""
        return state.reshape(-1, 3)[self.ids].mean(axis=0)
