"""Static local polynomial spaces on conforming triangular and tetrahedral meshes.

A common degree-P trace represents both sides of a face exactly. If B
embeds the local test space into that space, the physical Galerkin rate
is R A B, with R = (B.T M B)^-1 B.T M. In expanded coordinates the rate
is B R A restricted to the range of B. The same construction preserves
the energy inequality and works with the mapped physical mass M.
"""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import comb

import numpy as np
from scipy import sparse

from . import MAX_FIELD_ORDER
from .geometry import map_points, mass_matrices
from .reference import Simplex


@lru_cache(None)
def transfer(dim, low, high):
    """Exact inclusion and mass projection on an affine simplex, including faces."""
    if not 1 <= low <= high <= MAX_FIELD_ORDER or dim not in (1, 2, 3):
        raise ValueError("Invalid DGTD hp simplex degrees")
    coarse, fine = Simplex(low, dim), Simplex(high, dim)
    B = coarse.basis(fine.nodes)
    B[np.abs(B) < 2e-15] = 0
    R = np.linalg.solve(coarse.mass, B.T @ fine.mass)
    B.flags.writeable = R.flags.writeable = False
    return B, R


@dataclass
class Block:
    cells: np.ndarray
    B: np.ndarray
    R: np.ndarray  # Shared on affine cells, one per mapped cell otherwise.


def _blocks(op, orders, dim):
    mapped = np.zeros(op.k, dtype=bool)
    if dim == 2 and op.geometry_order > 1:
        mapped[:] = True
    if dim == 3 and op.curved is not None:
        mapped[op.curved.ids] = True
    for p in range(1, op.spec.order):
        members = orders == p
        if not np.any(members):
            continue
        B, R = transfer(dim, p, op.spec.order)
        affine = np.flatnonzero(members & ~mapped)
        if affine.size:
            yield Block(affine, B, R)
        curved = np.flatnonzero(members & mapped)
        for start in range(0, len(curved), 2048):
            cells = curved[start : start + 2048]
            mass = op.mass[cells] if dim == 2 else mass_matrices(op, cells)
            cross = B.T @ mass
            yield Block(cells, B, np.linalg.solve(cross @ B, cross))


class Space:
    """The nodal sparse operators are constructed only when a consumer needs them."""

    def __init__(self, op, orders, priority, smoothness, protected, strategy):
        dim = 2 if hasattr(op, "perimeter") else 3
        self.orders = orders
        self.priority, self.smoothness = priority, smoothness
        self.protected, self.strategy = protected, strategy
        self.n = op.n
        self.active = bool((orders != op.spec.order).any())
        counts = np.array([comb(p + dim, dim) for p in range(op.spec.order + 1)])
        self.offsets = np.r_[0, np.cumsum(counts[orders])]
        self.blocks = list(_blocks(op, orders, dim))
        self.storage = "expanded"

    @cached_property
    def matrices(self):
        full = len(self.orders) * self.n
        compact = self.offsets[-1]
        if not self.active:
            eye = sparse.eye(full, format="csr")
            return eye, eye
        same = np.flatnonzero(np.diff(self.offsets) == self.n)
        local = np.arange(self.n)
        high = [(self.n * same[:, None] + local).ravel()]
        low = [(self.offsets[same, None] + local).ravel()]
        b, r = [np.ones_like(high[0], dtype=float)], [np.ones_like(high[0], dtype=float)]
        for block in self.blocks:
            cells, B, R = block.cells, block.B, block.R
            k = B.shape[1]
            h, l = np.broadcast_arrays(
                (self.n * cells[:, None] + local)[:, :, None],
                self.offsets[cells, None, None] + np.arange(k),
            )
            high.append(h.ravel())
            low.append(l.ravel())
            b.append(np.broadcast_to(B, h.shape).ravel())
            r.append(np.broadcast_to(R.swapaxes(-2, -1), h.shape).ravel())
        rows, cols = np.concatenate(high), np.concatenate(low)
        P = sparse.csr_matrix((np.concatenate(b), (rows, cols)), shape=(full, compact))
        R = sparse.csr_matrix((np.concatenate(r), (cols, rows)), shape=(compact, full))
        P.eliminate_zeros()
        R.eliminate_zeros()
        return P, R

    @property
    def prolongation(self):
        return self.matrices[0]

    @property
    def restriction(self):
        return self.matrices[1]

    @cached_property
    def projector(self):
        return self.prolongation @ self.restriction


def _pin(op, objects, pml_elements, protected):
    from gprMax.user_objects import cmds_multiuse as multi

    mask = np.arange(op.k) >= op.physical_count
    for cells in (pml_elements, protected, [k for k, _ in op.yee]):
        mask[np.asarray(cells, dtype=np.intp)] = True
    points = [obj.point for obj in objects if isinstance(obj, (multi.HertzianDipole, multi.MagneticDipole))]
    if hasattr(op, "perimeter"):
        return mask, None, points
    from .frill import aperture
    from .native_ports import _terminal_rows
    from .plane_wave import PLANE_WAVES, interface_faces
    from .vector_port import backing_profile

    mask |= (op.wall[:, :, 0] > 0).any(axis=1)
    fast = np.zeros(op.k, dtype=bool)
    if any(isinstance(obj, multi.EigenmodePort) for obj in objects):
        _, fast = backing_profile(op, objects, protect_apertures=True)
    for obj in objects:
        if isinstance(obj, multi.MagneticFrillSource):
            fast[aperture(op, obj).rows[0]] = True
        elif isinstance(obj, (multi.VoltageSource, multi.TransmissionLine, multi.NetworkTerminal)):
            fast[_terminal_rows(op, obj)[0]] = True
        elif isinstance(obj, PLANE_WAVES):
            fast[interface_faces(op, obj)[0]] = True
    # A dipole can use an arbitrary polynomial degree. Its containing
    # elements still require the fine time tier.
    return mask | fast, fast, points


def _centers(op):
    count = op.physical_count
    if hasattr(op, "perimeter"):
        centers = np.zeros((count, 3))
        centers[:, op.axes[:2]] = op.map(np.full((1, 3), 1 / 3))[0][:count, 0]
        return centers
    return map_points(op, np.arange(count), np.full((1, 4), 0.25))[:, 0]


def _explicit(op, policy):
    count = op.physical_count
    value = policy.orders
    if callable(value):
        value = value(_centers(op))
    raw = np.asarray(value)
    lower = policy.minimum(op.spec.order)
    if (
        raw.shape != (count,)
        or raw.dtype.kind not in "iu"
        or (raw < lower).any()
        or (raw > op.spec.order).any()
        or (
            not isinstance(value, np.ndarray)
            and any(isinstance(v, (bool, np.bool_)) for v in value)
        )
    ):
        raise ValueError(
            f"DGTD hp orders must contain {count} integer degrees in [{lower}, {op.spec.order}]"
        )
    orders = np.full(op.k, op.spec.order, dtype=np.int32)
    orders[:count] = raw
    return orders


def _budget(op, policy, orders, priority, mask):
    orders[mask] = op.spec.order
    lower = policy.minimum(op.spec.order)
    minimum = np.full(op.k, lower, dtype=np.int32)
    if policy.resolve_frequency is not None:
        required = op.bulk.required_orders(op, policy.resolve_frequency)
        if not np.all(required <= op.spec.order):
            raise ValueError(
                "DGTD hp resolve_frequency requires a finer mesh or larger field_order"
            )
        minimum = np.maximum(minimum, required.astype(np.int32))
        np.maximum(orders, minimum, out=orders)
    if policy.max_dof_ratio == 1:
        return minimum
    dim = 2 if hasattr(op, "perimeter") else 3
    counts = np.array([comb(p + dim, dim) for p in range(op.spec.order + 1)])
    limit = int(np.floor(op.k * op.n * policy.max_dof_ratio + 1e-9))
    excess = counts[orders].sum() - limit
    if excess <= 0:
        return minimum
    if policy.orders is not None:
        raise ValueError("Explicit DGTD hp degrees and protected cells exceed max_dof_ratio")
    # Lower the least important elements first. Revisit them one degree
    # at a time so a tight budget can never take a cell below min_order.
    rank = np.argsort(priority, kind="stable")
    for _ in range(op.spec.order - lower):
        ids = rank[(~mask[rank]) & (orders[rank] > minimum[rank])]
        if not ids.size:
            break
        p = orders[ids]
        saved = np.cumsum(counts[p] - counts[p - 1])
        end = min(int(np.searchsorted(saved, excess)) + 1, len(ids))
        orders[ids[:end]] -= 1
        excess -= saved[end - 1]
        if excess <= 0:
            return minimum
    raise ValueError("DGTD hp min_order, resolution and protected cells cannot fit max_dof_ratio")


def configure(op, objects, pml_elements=(), *, protected=(), pilot=None, pml=None):
    """Choose one space for the production solve before planning local clocks."""
    policy = getattr(op.spec, "hp_refinement", None)
    op.hp = None
    if policy is None:
        return None
    from .hp_mesh import Proposal
    from .hp_selection import recommend
    from .study import hp_objects

    objects = list(hp_objects(objects))
    mask, fast, points = _pin(op, objects, pml_elements, protected)
    if policy.protect is not None:
        extra = np.asarray(policy.protect(_centers(op)))
        if extra.shape != (op.physical_count,) or extra.dtype.kind != "b":
            raise ValueError("DGTD hp protect must return one boolean per physical element")
        mask[: op.physical_count] |= extra
    mesh = getattr(op, "mesh", None)
    saved = mesh.get("_hp") if isinstance(mesh, dict) else getattr(mesh, "_hp", None)
    selection, estimates = None, {}
    if saved is not None and pilot is None:
        orders, priority, smoothness, strategy = saved[:4]
        if len(saved) > 4:
            selection, estimates = saved[4:]
        orders = orders.copy()
        if np.any(orders[mask] != op.spec.order):
            raise ValueError("Fixed hp mesh cannot move protected regions to lower-order cells")
    elif isinstance(pilot, Proposal):
        orders, priority, smoothness = pilot.degrees(op, mask, objects, pml)
        strategy = "joint"
    elif policy.orders is not None:
        orders = _explicit(op, policy)
        priority, smoothness = np.zeros(op.k), np.zeros(op.k)
        strategy = "explicit"
    else:
        orders, priority, smoothness = recommend(op, policy, pilot, protected=mask)
        strategy = "pilot" if pilot is not None else "geometry"
    minimum = _budget(op, policy, orders, priority, mask)
    if selection is not None:
        from .hp_work import reprice

        selection, estimates = reprice(
            op, policy, orders, selection, estimates, fast=fast, objects=objects, pml=pml
        )
    elif policy.selector == "cost" and (saved is None or pilot is not None):
        from .hp_allocate import allocate

        minimum[mask] = op.spec.order
        orders, priority, smoothness, selection, estimates = allocate(
            op, policy, orders, minimum, mask, pilot, fast, objects, pml
        )
    op.hp = hp = Space(op, orders, priority, smoothness, mask, strategy)
    hp.selection, hp.estimates = selection, estimates
    hp.fast, hp.points = fast, points
    op.dt_limits = op.element_step_limits()
    op.dt_limit = op.dt_limits.min()
    return hp


def preview(vtk, op, counts):
    """Show the provisional degree map without running a field pilot."""
    hp = getattr(op, "hp", None)
    if hp is None:
        return
    cells, boundary = counts
    for key, data in (("FieldOrder", hp.orders), ("OrderProtected", hp.protected)):
        vtk.add_cell_data(key, np.pad(data[:cells].astype(np.uint8), (0, boundary)))
    vtk.add_field_data("hp_strategy", [hp.strategy])
    if hp.selection is not None:
        vtk.add_field_data("hp_selector", ["cost"])
        for field, key in (("EstimatedWork", "element_work"), ("LegacyOrder", "legacy_orders")):
            vtk.add_cell_data(field, np.pad(hp.estimates[key][:cells], (0, boundary)))


def write_hp(group, op):
    """Keep output degree metadata alongside the uniform interpolation coordinates."""
    hp = getattr(op, "hp", None)
    if hp is None:
        return
    saved = (hp.orders, hp.priority, hp.smoothness, hp.strategy)
    if hp.selection is not None:
        saved += (hp.selection, hp.estimates)
    if isinstance(op.mesh, dict):
        op.mesh["_hp"] = saved
    else:
        op.mesh._hp = saved
    out = group.create_group("hp")
    dofs = int(hp.offsets[-1]) * (3 if hasattr(op, "perimeter") else 6)
    policy = op.spec.hp_refinement
    out.attrs.update(
        strategy=hp.strategy,
        storage=hp.storage,
        active_dofs=dofs,
        full_dofs=op.size,
        dof_ratio=dofs / op.size,
        min_order=int(hp.orders.min()),
        max_order=int(hp.orders.max()),
        order_floor=policy.minimum(op.spec.order),
        order_ceiling=op.spec.order,
        max_dof_ratio=policy.max_dof_ratio,
        protected_elements=int(hp.protected.sum()),
    )
    if hp.strategy == "joint":
        out.attrs["selector"] = "joint"
    elif policy.orders is None:
        out.attrs["selector"] = policy.selector
        out.attrs["refine_fraction"] = policy.refine_fraction
        out.attrs["smoothness_threshold"] = policy.smoothness_threshold
        if policy.resolve_frequency is not None:
            out.attrs["resolve_frequency_Hz"] = policy.resolve_frequency
    if hp.selection is not None:
        out.attrs.update(hp.selection)
        for key, values in hp.estimates.items():
            out.create_dataset(key, data=values, compression="gzip", shuffle=True)
    for key, values in (
        ("orders", hp.orders),
        ("node_offsets", hp.offsets),
        ("priority", hp.priority),
        ("smoothness", hp.smoothness),
        ("protected", hp.protected),
    ):
        out.create_dataset(key, data=values, compression="gzip", shuffle=True)


def bind_projection(backend, op, array, components, *, elements=None):
    """Project expanded derivative rows in place, optionally only on the due LTS tier."""
    hp = getattr(op, "hp", None)
    if hp is None or not hp.active:
        return None
    actions = []
    selected = None
    if elements is not None:
        selected = np.zeros(op.k, bool)
        selected[elements] = True
    for block in hp.blocks:
        cells, R = block.cells, block.R
        if selected is not None:
            use = selected[cells]
            cells = cells[use]
            if not len(cells):
                continue
            if R.ndim == 3:
                R = R[use]
        if not isinstance(array, np.ndarray):
            actions.append(
                backend.ab_kernel(
                    "hp_project",
                    len(cells) * components * op.n,
                    "iiiiPPPP",
                    op.n,
                    block.B.shape[1],
                    components,
                    int(R.ndim == 3),
                    backend.buffer(cells.astype(np.int32)),
                    backend.buffer(block.B),
                    backend.buffer(R),
                    array,
                    block_size=components * op.n,
                )
            )
        else:
            view = array.reshape(op.k, op.n, components)

            def project(ids=cells, down=R, up=block.B):
                for start in range(0, len(ids), 1024):
                    row = ids[start : start + 1024]
                    weights = down if down.ndim == 2 else down[start : start + 1024]
                    view[row] = up @ (weights @ view[row])

            actions.append(project)
    if not actions:
        return None

    def apply():
        for act in actions:
            act()

    return apply
