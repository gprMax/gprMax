"""Galerkin coordinate stretch on tetrahedral Maxwell elements."""

from functools import partial

import numpy as np
from scipy.special import roots_jacobi

from .backends import OpenMP
from .pml_profiles import Profile

CUBIC_DAMPING = -2 * np.log(1e-6)
AB_DAMPING_LIMIT = 0.35


def _cubature(ref, degree=3):
    """Positive tetrahedral quadrature for the weighted volume mass.

    A product has up to twice the profile degree. Include both test
    and trial polynomials. Where the PML starts inside a cell,
    sample the clipped profile with the same positive rule.
    """
    count = int(ref.powers[0].sum()) + degree + 1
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
    return xyz, _projector(dual, basis)


def _projector(test, trial):
    """Apply the weighted product of two quadrature tables to a batch of profiles."""
    points, n = trial.shape
    # The dense table amortizes well at low order. At P6 on a cubic map
    # it can exceed 350 MiB. Bound scratch there by multiplying in batches.
    limit = (32 << 20) // trial.itemsize
    if points * n * n <= limit:
        table = (test[:, :, None] * trial[:, None, :]).reshape(points, -1)
        return lambda profiles: profiles @ table

    batch = max(1, limit // (points * n))

    def apply(profiles):
        result = np.empty((len(profiles), n, n))
        for start in range(0, len(profiles), batch):
            rows = slice(start, start + batch)
            result[rows] = test.T @ (profiles[rows, :, None] * trial)
        return result.reshape(len(profiles), n * n)

    return apply


class NativePML:
    """Apply the coordinate stretch to the full DG curl, including its lift.

    For component i, use v' = r - (D_j + D_k)v - w, w' = D_jk v and
    r_eff = v' + D_i v. D is the L2 projection of multiplication by the
    indicated damping profile or product. The product is integrated directly
    so the transverse directions are interchangeable at edges and corners.
    """

    def __init__(self, op, thickness, elements=None, *, profile=Profile(), slabs=()):
        self.thickness = np.asarray(thickness, dtype=float).reshape(2, 3)
        self.profile, self.slabs = profile, slabs
        self.degree = max([3, profile.order] + [s.profile.order for s in slabs])
        self.dt_limit = np.inf
        self.peak = np.zeros(op.k)
        self.node_ids = self.elements = np.empty(0, dtype=np.int32)
        if not self.thickness.any() and not slabs:
            return
        self.op = op
        cells = np.arange(op.physical_count) if elements is None else np.asarray(elements)
        xyz = op.xyz[cells]
        curved = getattr(op, "curved", None)
        enclosure = op.geometry_nodes[cells] if curved is not None else xyz
        lower, upper = enclosure.min(axis=(0, 1)), enclosure.max(axis=(0, 1))
        if np.any(self.thickness.sum(axis=0) >= upper - lower):
            raise ValueError("Opposite DGTD absorbing layers must leave a positive interior width")
        medium = op.medium[cells]
        self.scale = CUBIC_DAMPING * np.sqrt(medium[:, 0] * medium[:, 1]).max()
        self.bounds = (lower, upper)
        if slabs:
            self.slab_index = np.full(op.k, -1, dtype=int)
            interior = (lower + self.thickness[0], upper - self.thickness[1])
            for index, slab in enumerate(slabs):
                slab.fit(op, interior)
                self.slab_index[slab.cells] = index
        # Vertex extrema are exact on affine cells. The Bernstein hull gives
        # an upper bound for the clipped profiles on curved cells.
        peak = self._rates(xyz, cells, bound=True).max(axis=1)
        if curved is not None:
            from .geometry import control_points

            rows = np.flatnonzero(curved.lookup[cells] >= 0)
            peak[rows] = self._rates(control_points(op, cells[rows]), cells[rows], bound=True).max(
                axis=1
            )
        active = peak.any(axis=1)
        self.peak[cells] = peak.max(axis=1)
        if self.peak.any():
            self.dt_limit = 1 / self.peak.max()
        self.elements = cells[active].astype(np.int32)
        self.ref, self.n = op.ref, op.n
        self.xyz = xyz[active]
        self.directions = peak[active] > 0
        self.loss = np.ascontiguousarray(medium[active, 2:4])
        self.node_ids = (self.elements[:, None] * op.n + np.arange(op.n, dtype=np.int32)).ravel()
        if 12 * len(self.node_ids) > np.iinfo(np.int32).max:
            raise ValueError("The DGTD PML history exceeds the kernel index range")

    def _rates(self, xyz, cells=None, *, bound=False):
        rates = np.zeros_like(xyz)
        for side, axis in zip(*np.nonzero(self.thickness)):
            width = self.thickness[side, axis]
            distance = (1 - 2 * side) * (xyz[..., axis] - self.bounds[side][axis])
            rates[..., axis] += self.profile.rates(
                1 - distance / width, self.scale / width, bound=bound
            )
        for index, slab in enumerate(self.slabs):
            rows = self.slab_index[cells] == index
            if np.any(rows):
                rates[rows, :, slab.axis] = slab.rates(
                    xyz[rows], self.scale / slab.width, bound=bound
                )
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
        # Evaluate the profile once per cell, including in corners where
        # all three directions and their products are needed.
        curved = getattr(self.op, "curved", None)
        mapped = np.zeros(len(active), bool)
        if curved is not None:
            mapped = curved.lookup[self.elements] >= 0
        for use_map in (False, True):
            subset = np.flatnonzero(mapped == use_map)
            if not len(subset):
                continue
            if use_map:
                from .geometry import jacobians, map_points, mass_matrices, quadrature

                # d_j d_k has degree 2mq after composition with the map of
                # degree q. The determinant adds at most 3(q-1) powers.
                q = self.op.geometry_order
                order = 2 * self.ref.order + 2 * self.degree * q + 3 * (q - 1)
                points, weights = quadrature(3, order)
                basis = self.ref.basis(points)
                project = _projector(basis, basis)
            else:
                points, project = _cubature(self.ref, self.degree)
            batch = max(1, min(256, 65536 // len(points)))
            for first in range(0, len(subset), batch):
                part = subset[first : first + batch]
                elements = self.elements[part]
                xyz = map_points(self.op, elements, points) if use_map else points @ self.xyz[part]
                rates = self._rates(xyz, elements)
                rows, axis = np.nonzero(offsets[part] >= 0)
                values = rates[rows, :, axis % 3]
                pair = axis >= 3
                i, j = rows[pair], axis[pair]
                values[pair] = rates[i, :, (j + 1) % 3] * rates[i, :, (j + 2) % 3]
                if use_map:
                    det = abs(np.linalg.det(jacobians(self.op, elements, points)))
                    integrals = project(values * weights * det[rows])
                    mass = mass_matrices(self.op, elements)
                    matrices = np.linalg.solve(mass[rows], integrals.reshape(-1, self.n, self.n))
                    blocks[offsets[part][rows, axis] // self.n**2] = matrices.reshape(len(rows), -1)
                else:
                    blocks[offsets[part][rows, axis] // self.n**2] = project(values)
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

    def bind(self, backend, state, rhs, *, operators=None, layout=None):
        if not len(self.elements):
            return None
        # Older OpenMP builds have fixed P4 scratch and no capacity marker.
        if isinstance(backend, OpenMP) and self.n > getattr(backend.kernels, "MAX_TET_NODES", 35):
            raise RuntimeError("Rebuild the DGTD Cython extension for high-order OpenMP PML")
        offsets, matrices = self._operators() if operators is None else operators
        if not isinstance(backend, OpenMP):
            matrices = matrices.transpose(0, 2, 1)
        # PML cells always have full order,
        # but their neighbours can consume fewer nodes in a packed volume.
        indices = self.elements
        if layout is not None:
            indices = layout.starts(self.elements)
        elif not isinstance(backend, OpenMP) or getattr(backend.kernels, "PML_NODE_OFFSETS", False):
            indices = self.n * self.elements
        self.tables = tuple(map(backend.buffer, (indices, self.loss, offsets, matrices)))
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
        from .metal import Metal

        (self.axis,) = np.flatnonzero(self.thickness.any(axis=0))
        _, damping = self._operators()
        self.damping = damping
        # y = D v_mid. Along the guide, v' = r. Transversely v' = r - y.
        # Both use r_eff = r +/- y. Only the corrected shear commits v.
        self.q = backend.zeros(6 * len(self.node_ids))
        size = 3 * len(self.node_ids)
        common = (int(self.axis), backend.buffer(self.elements), backend.buffer(self.loss))
        fused = isinstance(backend, Metal)
        maps = []
        for step in (dt, dt / 2):
            inverse = np.linalg.inv(np.eye(self.n) + 0.5 * step * damping)
            matrix = inverse @ damping
            if fused:
                matrix = matrix.transpose(0, 2, 1)
            maps.append(backend.buffer(matrix))
        self.transverse = inverse
        if fused:
            # Stage the entire cell in threadgroup memory before changing rhs.
            # This combines the midpoint solve and history update in one pass.
            stretch = backend.kernel(
                "native_verlet_pml",
                size,
                *common,
                backend.buffer(damping.transpose(0, 2, 1)),
                state,
                rhs,
                self.q,
                block_size=3 * self.n,
            )

            def update_metal(magnetic, step):
                half = dt / (4 if magnetic else 2)
                stretch(magnetic, maps[magnetic], half, step)

            return update_metal

        scratch = backend.zeros(size)
        solve = backend.ab_kernel(
            "native_verlet_pml",
            size,
            "ii" + "P" * 7 + "iPd",
            self.n,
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
            self.n,
            *common,
            state,
            rhs,
            self.q,
            scratch,
        )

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
        self.wall_trial = None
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
        # Apply the wall after the stretch and material solves, as in the
        # corrected shear. The wall lift already contains both inverses.
        if magnetic and self.wall_trial is not None:
            self.wall_trial.apply(commit=False)
        for action in self.steps[magnetic]:
            action()
