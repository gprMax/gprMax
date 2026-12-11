"""Two-surface exchange between a coarse Yee grid and an overlapping tetrahedral mesh."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix, hstack, vstack

from gprMax.ntff.surfaces import COMPONENT_OFFSETS

from .coupling import YeeRegion
from .field_monitors import COMPONENTS, FieldLocator
from .native_pml import cubic_damping_rates
from .plane_wave import box_planes, interface_faces


class HuygensCoupling(YeeRegion):
    """Geometry and time-independent transfer operators shared by all shots."""

    def __init__(self, grid, region):
        dl = np.asarray(grid.dl)
        inner = np.asarray((region.p1, region.p2))
        indices = inner / dl
        if not np.allclose(indices, np.rint(indices), atol=1e-8, rtol=0):
            raise ValueError("DGTD Huygens inner surfaces must lie on main Yee grid planes")
        self.inner = SimpleNamespace(kwargs=dict(p1=region.p1, p2=region.p2))
        self.lo, self.hi = np.rint(indices).astype(int) + np.array([[-1], [1]]) * region.is_os_sep
        lower = [grid.pmls["thickness"][a + "0"] for a in "xyz"]
        upper = grid.size - [grid.pmls["thickness"][a + "max"] for a in "xyz"]
        if np.any(self.lo <= lower) or np.any(self.hi >= upper):
            raise ValueError(
                "Leave one main Yee cell between the Huygens outer surface and the host PML"
            )
        self.check_ownership(grid)
        self.clearance = (
            2 * dl if region.pml_separation_m is None else np.full(3, region.pml_separation_m)
        )
        self.thickness = (
            np.tile(6 * dl, 2)
            if region.absorber_thickness_m is None
            else np.asarray(region.absorber_thickness_m)
        )
        self.outer = np.array([self.lo, self.hi]) * dl
        self.outer_box = SimpleNamespace(kwargs=dict(p1=self.outer[0], p2=self.outer[1]))
        self.bounds = self.outer + np.array([[-1], [1]]) * (
            self.clearance + self.thickness.reshape(2, 3)
        )

    def check_ownership(self, grid):
        medium = super().check_ownership(grid)
        if (medium.er, medium.mr, medium.se, medium.sm) != (1, 1, 0, 0):
            raise ValueError("DGTD Huygens transfer requires a free-space Yee background")

    def mesh_spec(self, spec):
        cad = spec.solid_cad
        if cad is not None:
            cad = dict(
                cad,
                bounds=self.bounds.tolist(),
                outer="pec",
                planes=[*cad["planes"], *box_planes(self.inner), *box_planes(self.outer_box)],
            )
        return replace(spec, bounds=self.bounds.tolist(), solid_cad=cad)

    def prepare(self, op, grid, eps, mu):
        if op.yee:
            raise ValueError("Terminate the DG Huygens mesh beyond its absorbing layer with PEC")
        k, face, sign = interface_faces(op, self.inner, "DGTD Huygens inner surface (IS)")
        interface_faces(op, self.outer_box, "DGTD Huygens outer surface (OS)")
        centres = op.xyz[: op.physical_count].mean(axis=1)
        inside = np.all(
            (centres >= self.inner.kwargs["p1"]) & (centres <= self.inner.kwargs["p2"]), axis=1
        )
        collar = np.union1d(k, np.flatnonzero(~inside))
        if (
            not np.allclose(op.medium[collar, :2], [1 / eps, 1 / mu], rtol=1e-10, atol=0)
            or np.any(op.medium[collar, 2:4])
            or np.any(op.bulk.special[collar])
        ):
            raise ValueError("Keep the DG Huygens surfaces, overlap and absorbing layer in free space")
        # Only the six exterior facets may terminate a tetrahedron in the overlap.
        for f in range(4):
            walls = np.flatnonzero(~inside & (op.plus[: op.physical_count, f, 0] < 0))
            corners = np.delete(op.xyz[walls], f, axis=1)
            extent = np.ptp(self.bounds, axis=0)
            on_box = np.any(
                [np.all(abs(corners - corner) < 1e-8 * extent, axis=1) for corner in self.bounds],
                axis=(0, 2),
            )
            if not np.all(on_box):
                raise ValueError(
                    "Place DG conductors and impedance walls inside the Huygens inner surface"
                )
        # Constant, equal E and H loss rates per element preserve its impedance
        # and commute with its DG mass matrix.
        self.loss_rate = cubic_damping_rates(op, self.thickness).sum(axis=2).mean(axis=1)
        active = np.flatnonzero(self.loss_rate > 0)
        self.absorber_nodes = (active[:, None] * op.n + np.arange(op.n)).ravel()
        self.dt_limit = np.min(1 / (1 / op.dt_limits + self.loss_rate / grid.dgtd.courant))
        self.dofs, self.incident = _inner_maps(op, grid, k, face, sign)
        self.radiated = _outer_maps(op, grid, self.lo, self.hi, eps, mu)


def _yee_interpolation(coords, shape):
    """Sample one staggered component at DG face nodes using filtered trilinear interpolation."""
    base = np.floor(coords).astype(int)
    frac = coords - base
    # Convolve the linear stencil with (1/4,1/2,1/4) on each Yee axis.
    taps = ((1 - frac) / 4, (2 - frac) / 4, (1 + frac) / 4, frac / 4)
    base -= 1
    ids, weights = [], []
    for step in product(range(len(taps)), repeat=3):
        ids.append(np.ravel_multi_index((base + step).T, shape))
        weights.append(taps[step[0]][:, 0] * taps[step[1]][:, 1] * taps[step[2]][:, 2])
    unique, cols = np.unique(np.concatenate(ids), return_inverse=True)
    sample = coo_matrix(
        (np.concatenate(weights), (np.tile(np.arange(len(coords)), len(ids)), cols)),
        shape=(len(coords), len(unique)),
    ).tocsr()
    return unique, sample


def _inner_maps(op, grid, cells, faces, signs):
    """Compose staggered trilinear sampling with the two-sided DG flux and face lift."""
    elements, local = np.unique(cells, return_inverse=True)
    points = op.ref.nodes[op.ref.faces[faces]] @ op.xyz[cells]
    normal = op.faces[cells, faces, :3]
    lift = op.ref.lift[faces] * (op.faces[cells, faces, 3] * signs)[:, None, None]
    inv_eps, inv_mu, _, _, impedance = op.medium[cells[0], :5]
    nrows = len(elements) * op.n * 6
    rows = local[:, None, None] * op.n * 6 + np.arange(op.n * 6).reshape(1, op.n, 6)
    nodes = np.arange(len(cells) * op.nf).reshape(len(cells), 1, 1, op.nf)
    maps = {}
    for prefix in ("E", "H"):
        columns, matrices = [], []
        for component, unit in enumerate(np.eye(3)):
            name = prefix + "xyz"[component]
            coords = points.reshape(-1, 3) / grid.dl - COMPONENT_OFFSETS[name]
            unique, sample = _yee_interpolation(coords, grid.Ex.shape)
            if prefix == "E":
                delta_q = (unit - normal * normal[:, component, None]) / (2 * impedance)
            else:
                delta_q = np.cross(normal, unit) / 2
            flux = np.column_stack(
                (inv_eps * delta_q, -inv_mu * impedance * np.cross(normal, delta_q))
            )
            values = lift[:, :, None, :] * flux[:, None, :, None]
            matrix = coo_matrix(
                (
                    values.ravel(),
                    (
                        np.broadcast_to(rows[..., None], values.shape).ravel(),
                        np.broadcast_to(nodes, values.shape).ravel(),
                    ),
                ),
                shape=(nrows, len(coords)),
            ).tocsr()
            matrix.eliminate_zeros()
            matrices.append(matrix @ sample)
            columns.append(component * grid.Ex.size + unique)
        maps[prefix] = np.concatenate(columns), hstack(matrices, format="csr")
    dofs = (elements[:, None] * op.n * 6 + np.arange(op.n * 6)).ravel().astype(np.int32)
    return dofs, maps


def _outer_maps(op, grid, lo, hi, eps, mu):
    """Assemble mask curl(U) - curl(mask U) on Yee stencils crossing the outer box."""
    locator = FieldLocator(op)
    # Enumerate only a thin shell, independent of the main grid volume.
    slabs = []
    for axis, side in product(range(3), (lo, hi)):
        axes = [np.arange(a - 1, b + 2) for a, b in zip(lo, hi)]
        axes[axis] = np.arange(side[axis] - 1, side[axis] + 2)
        slabs.append(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3))
    indices = np.unique(np.vstack(slabs), axis=0)

    def outside(x):
        return np.any((x < lo) | (x > hi), axis=1).astype(int)

    maps = {}
    for magnetic, prefix in ((True, "H"), (False, "E")):
        targets, matrices = [], []
        for i in range(3):
            mask = outside(indices + COMPONENT_OFFSETS[prefix + "xyz"[i]])
            rows, cols, weights = [], [], []
            for axis, q, sign in (((i + 1) % 3, (i + 2) % 3, 1), ((i + 2) % 3, (i + 1) % 3, -1)):
                source = q + (0 if magnetic else 3)
                for upper in (False, True):
                    positions = indices + COMPONENT_OFFSETS[COMPONENTS[source]]
                    positions[:, axis] += int(upper) - int(not magnetic)
                    jump = mask - outside(positions)
                    hit = np.flatnonzero(jump)
                    if not len(hit):
                        continue
                    cells, basis = locator.locate(positions[hit] * grid.dl)
                    if np.any(cells < 0):
                        raise ValueError(
                            "DG Huygens outer sample lies outside the tetrahedral mesh"
                        )
                    factor = grid.dt / grid.dl[axis] * (-1 / mu if magnetic else 1 / eps)
                    weights.append(basis * (factor * sign * (1 if upper else -1) * jump[hit, None]))
                    rows.append(np.broadcast_to(hit[:, None], basis.shape).ravel())
                    cols.append((6 * (cells[:, None] * op.n + np.arange(op.n)) + source).ravel())
            active, row = np.unique(np.concatenate(rows), return_inverse=True)
            targets.append(
                i * grid.Ex.size + np.ravel_multi_index(indices[active].T, grid.Ex.shape)
            )
            matrices.append(
                coo_matrix(
                    (np.vstack(weights).ravel(), (row, np.concatenate(cols))),
                    shape=(len(active), op.size),
                ).tocsr()
            )
        maps[prefix] = np.concatenate(targets), vstack(matrices, format="csr")
    return maps


class HuygensTransfer:
    """Gather surface traces once per host step and add their RK-stage contributions."""

    def __init__(self, link, grid, backend, state, rhs):
        n = len(link.dofs)
        levels = [backend.zeros(n) for _ in range(4)]
        self.read = {}
        for name, level in zip(("E0", "E1", "H0", "H1"), levels):
            # H0 is the previous half-step, retained from the last host update.
            if name == "H0":
                continue
            prefix = name[0]
            ids, matrix = link.incident[prefix]
            values = backend.zeros(len(ids))
            self.read[name] = (
                backend.fields(grid, prefix, ids, values, store=False),
                backend.matrix(matrix, values, level),
            )
        self.old_h, self.new_h = levels[2:]
        if hasattr(rhs, "gpudata"):
            self.add_stage = backend.ab_kernel(
                "huygens_stage", n, "PPPPPPd", backend.buffer(link.dofs), rhs, *levels
            )
        else:

            def add_stage(t):
                rhs[link.dofs] += (
                    (1 - t) * levels[0]
                    + t * levels[1]
                    + (0.5 - t) * levels[2]
                    + (0.5 + t) * levels[3]
                )

            self.add_stage = add_stage
        self.send = {}
        for prefix, (ids, matrix) in link.radiated.items():
            old, new = backend.zeros(len(ids)), backend.zeros(len(ids))
            self.send[prefix] = (
                backend.fields(grid, prefix, ids, old, store=False),
                backend.matrix(matrix, state, new, old),
                backend.fields(grid, prefix, ids, new, store=True),
            )
        self.transfer(self.read["H1"])

    @staticmethod
    def transfer(actions):
        for action in actions:
            action()

    def magnetic(self):
        self.transfer(self.send["H"])
        self.transfer(self.read["E0"])
        self.old_h[:] = self.new_h
        self.transfer(self.read["H1"])

    def electric(self):
        self.transfer(self.read["E1"])
