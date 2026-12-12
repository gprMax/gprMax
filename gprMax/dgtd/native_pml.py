"""Galerkin coordinate stretch on tetrahedral Maxwell elements."""

from functools import partial

import numpy as np
from scipy.special import roots_jacobi

from .backends import CUDA

CUBIC_DAMPING = -2 * np.log(1e-6)
AB_DAMPING_LIMIT = 0.35


def _cubature(ref):
    """Positive tetrahedral quadrature for the weighted volume mass.

    A single profile has degree three and a product has degree six. Include
    both test and trial polynomials. Where the PML starts inside a cell,
    sample the clipped profile with the same positive rule.
    """
    count = int(ref.powers[0].sum()) + 4
    nodes, weights = [], []
    for power in (2, 1, 0):
        x, w = roots_jacobi(count, power, 0)
        nodes.append((x + 1) / 2)
        weights.append(w / w.sum())
    x, y, z = np.array(np.meshgrid(*nodes, indexing="ij")).reshape(3, -1)
    xyz = np.column_stack((x, (1 - x) * y, (1 - x) * (1 - y) * z, (1 - x) * (1 - y) * (1 - z)))
    weight = np.prod(np.meshgrid(*weights, indexing="ij"), axis=0).ravel() / 6
    basis = ref.basis(xyz)
    dual = np.linalg.solve(ref.mass, basis.T * weight).T
    projection = (dual[:, :, None] * basis[:, None, :]).reshape(len(weight), -1)
    return xyz, projection


class NativePML:
    """Apply the coordinate stretch to the full DG curl, including its lift.

    For component i, use v' = r - (D_j + D_k)v - w, w' = D_jk v and
    r_eff = v' + D_i v. D is the L2 projection of multiplication by the
    indicated damping profile or product. The product is integrated directly
    so the transverse directions are interchangeable at edges and corners.
    """

    def __init__(self, op, thickness, elements=None):
        self.thickness = np.asarray(thickness, dtype=float).reshape(2, 3)
        self.dt_limit = np.inf
        self.peak = np.zeros(op.k)
        self.node_ids = self.elements = np.empty(0, dtype=np.int32)
        if not self.thickness.any():
            return
        cells = np.arange(op.physical_count) if elements is None else np.asarray(elements)
        xyz = op.xyz[cells]
        lower, upper = xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1))
        if np.any(self.thickness.sum(axis=0) >= upper - lower):
            raise ValueError("Opposite DGTD absorbing layers must leave a positive interior width")
        medium = op.medium[cells]
        self.scale = CUBIC_DAMPING * np.sqrt(medium[:, 0] * medium[:, 1]).max()
        self.bounds = (lower, upper)
        # The extremum of each clipped cubic on an affine tet is at a vertex.
        peak = self._rates(xyz).max(axis=1)
        active = peak.any(axis=1)
        self.peak[cells] = peak.max(axis=1)
        self.dt_limit = 1 / self.peak.max()
        self.elements = cells[active].astype(np.int32)
        self.ref, self.n = op.ref, op.n
        self.xyz = xyz[active]
        self.directions = peak[active] > 0
        self.loss = np.ascontiguousarray(medium[active, 2:4])
        self.node_ids = (self.elements[:, None] * op.n + np.arange(op.n, dtype=np.int32)).ravel()
        if 12 * len(self.node_ids) > np.iinfo(np.int32).max:
            raise ValueError("The DGTD PML history exceeds the kernel index range")

    def _rates(self, xyz):
        rates = np.zeros_like(xyz)
        for side, axis in zip(*np.nonzero(self.thickness)):
            width = self.thickness[side, axis]
            distance = (1 - 2 * side) * (xyz[..., axis] - self.bounds[side][axis])
            grade = np.clip(1 - distance / width, 0, 1)
            rates[..., axis] += (self.scale / width) * grade**3
        return rates

    def _operators(self):
        # Store only nonzero n-by-n matrices. Most PML elements have a
        # single active stretch and no transverse product.
        active = self.directions
        products = np.roll(active, -1, axis=1) & np.roll(active, -2, axis=1)
        k, c = np.nonzero(np.column_stack((active, products)))
        if len(k) * self.n**2 > np.iinfo(np.int32).max:
            raise ValueError("The DGTD PML matrices exceed the kernel index range")
        offsets = np.full((len(active), 6), -1, np.int32)
        offsets[k, c] = np.arange(len(k)) * self.n**2
        blocks = np.empty((len(k), self.n**2))
        points, project = _cubature(self.ref)
        # Evaluate the profile once per cell, including in corners where
        # all three directions and their products are needed.
        for first in range(0, len(active), 256):
            part = slice(first, first + 256)
            rates = self._rates(points @ self.xyz[part])
            rows, axis = np.nonzero(offsets[part] >= 0)
            values = rates[rows, :, axis % 3]
            pair = axis >= 3
            i, j = rows[pair], axis[pair]
            values[pair] = rates[i, :, (j + 1) % 3] * rates[i, :, (j + 2) % 3]
            blocks[offsets[part][rows, axis] // self.n**2] = values @ project
        return offsets, blocks.reshape(-1, self.n, self.n)

    def _curl(self, backend, cells, state, rhs, past, older=None):
        # A GPU block reads one complete cell before it writes its history.
        ab = older is not None
        return backend.ab_kernel(
            "native_pml",
            6 * len(cells) * self.n,
            "i" + "P" * 10 + "iddd",
            self.n,
            backend.buffer(cells),
            *self.tables,
            state,
            rhs,
            self.q,
            past,
            older if ab else past,
            int(ab),
            block_size=6 * self.n,
        )

    def bind(self, backend, state, rhs):
        if not len(self.elements):
            return None
        offsets, matrices = self._operators()
        if isinstance(backend, CUDA):
            matrices = matrices.transpose(0, 2, 1)
        self.tables = tuple(map(backend.buffer, (self.elements, self.loss, offsets, matrices)))
        self.q = backend.zeros(12 * len(self.node_ids))
        cells = np.arange(len(self.elements), dtype=np.int32)
        return self._curl(backend, cells, state, rhs, backend.zeros(self.q.size))

    def bind_ab(self, backend, op, stepper, plan, rhs):
        if not len(self.elements):
            return
        old, older = (backend.zeros(self.q.size) for _ in range(2))
        for stride, (_, actions, _) in stepper.groups.items():
            cells = np.flatnonzero(plan.strides[self.elements] == stride).astype(np.int32)
            if not len(cells):
                continue
            width = 12 * self.n
            ids = backend.buffer(cells[:, None] * width + np.arange(width, dtype=np.int32))
            save = backend.ab_kernel(
                "ab_advance", ids.size, "PPPPPd", ids, self.q, old, older, self.q
            )
            previous = stepper.save_history[stride]

            def save_arrays(previous=previous, save=save):
                previous()
                save(0.0)

            stepper.save_history[stride] = save_arrays
            update = self._curl(backend, cells, stepper.mean, rhs, old, older)
            actions.append(partial(update, 0.0, 0.0, stride * plan.dt))

    def bind_verlet(self, backend, state, rhs, dt):
        """A port has one axial stretch. Eliminate its midpoint filter locally."""
        (self.axis,) = np.flatnonzero(self.thickness.any(axis=0))
        _, damping = self._operators()
        self.damping = damping
        # y = D v_mid. Along the guide, v' = r. Transversely v' = r - y.
        # Both use r_eff = r +/- y. Only the corrected shear commits v.
        self.q = backend.zeros(6 * len(self.node_ids))
        size = 3 * len(self.node_ids)
        scratch = backend.zeros(size)
        common = (self.n, int(self.axis), backend.buffer(self.elements), backend.buffer(self.loss))
        solve = backend.ab_kernel(
            "native_verlet_pml",
            size,
            "ii" + "P" * 7 + "iPd",
            *common,
            backend.buffer(damping),
            state,
            rhs,
            self.q,
            scratch,
        )
        apply = backend.ab_kernel(
            "native_verlet_pml_apply",
            size,
            "ii" + "P" * 6 + "id",
            *common,
            state,
            rhs,
            self.q,
            scratch,
        )
        maps = []
        for step in (dt, dt / 2):
            inverse = np.linalg.inv(np.eye(self.n) + 0.5 * step * damping)
            maps.append(backend.buffer(inverse @ damping))
        self.transverse = inverse

        def update(magnetic, step):
            half = dt / (4 if magnetic else 2)
            matrix = maps[magnetic]
            solve(magnetic, getattr(matrix, "gpudata", matrix), half)
            apply(magnetic, step)

        return update


class VerletBacking:
    """Damp grid modes inside the stretched layer of an eigenmode port.

    A purely centered DG flux admits backward numerical modes that can grow
    in a coordinate stretch. Use the usual upwind penalty on faces inside
    the layer. Since it depends on the field being advanced, predict that
    field at the midpoint of each shear. Only the corrected rate advances
    the stretch and material histories. All layer neighbors use the fast
    clock, so the local repeat sees the same opposite field as the first curl.
    """

    def __init__(self, backend, op, layers, state, rhs, flux, trace, dt):
        from .lts import TierMaxwell

        self.active = np.zeros(op.k, dtype=bool)
        filters = []
        for layer in layers:
            if len(layer.node_ids):
                self.active[layer.node_ids // op.n] = True
                filters.append(layer.bind_verlet(backend, state, rhs, dt))
        other = op.plus[:, :, 0]
        inner = (other >= 0) & self.active[other.clip(min=0) // op.n]
        ideal = ((other == -1) | (other == -2)) & (op.wall[:, :, 0] == -1)
        op.wall[:, :, 0][self.active[:, None] & (inner | ideal)] = 0
        group = np.flatnonzero(self.active).astype(np.int32)
        local = TierMaxwell(backend, op, flux, rhs, [backend.zeros(1) for _ in range(2)])
        correct = local.bind(group, state, trace, dt)
        swap = self._swap(backend, op, group, state, rhs)
        self.trial = [[], []]
        self.steps = [[], []]
        for magnetic, step in enumerate((dt, dt / 2)):
            self.trial[magnetic].extend(partial(f, magnetic, 0.0) for f in filters)
            self.steps[magnetic] = [
                partial(swap, magnetic, step / 2),
                *correct,
                partial(swap, magnetic, 0.0),
                *(partial(f, magnetic, step) for f in filters),
            ]

    @staticmethod
    def _swap(backend, op, group, state, rhs):
        count = len(group) * op.n * 3
        return backend.ab_kernel(
            "verlet_backing",
            count,
            "iPPPPPid",
            op.n,
            backend.buffer(group),
            backend.buffer(op.medium[group, 2:4]),
            state,
            rhs,
            backend.zeros(count),
        )

    def apply(self, magnetic):
        for action in self.trial[magnetic]:
            action()
        for action in self.steps[magnetic]:
            action()
