"""Field smoothness, candidate refinement and order selection before a DGTD solve."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geometry import face_geometry, map_points, mass_matrices
from .reference import Simplex


def automatic_hp(solver):
    """An explicit order map or a geometry-only policy needs no field pilot."""
    hp = getattr(solver, "hp_refinement", None)
    return bool(hp and hp.orders is None and hp.pilot)


def needs_pilot(solver):
    return bool(solver.mesh_refinement or automatic_hp(solver))


def _centers(op):
    if hasattr(op, "perimeter"):
        return op.map(np.full((1, 3), 1 / 3))[0][:, 0]
    return map_points(op, np.arange(op.k), np.full((1, 4), 0.25))[:, 0]


def _materials(op):
    if hasattr(op, "perimeter"):
        return np.asarray(op.mesh.tri_group)
    return op.volume_names


@dataclass
class Indicators:
    """Small transferable summary. No field history or pilot operator is retained."""

    centers: np.ndarray
    materials: np.ndarray
    residual: np.ndarray
    smoothness: np.ndarray
    jump_fraction: np.ndarray

    def h_marks(self, threshold, fraction):
        """Only request smaller elements for a resolved signal with a large tail or jump."""
        count = int(np.ceil(fraction * len(self.residual)))
        score = np.where(self.smoothness > threshold, self.residual, 0.0)
        ids = np.argsort(-score, kind="stable")[:count]
        return ids[score[ids] > 0]

    def report(self):
        return dict(
            hp_centers=self.centers,
            hp_residual=self.residual,
            hp_smoothness=self.smoothness,
            hp_jump_fraction=self.jump_fraction,
        )

    def transfer(self, op, priority):
        """Transfer from the nearest physical pilot cell of the same material.

        The optical-size ranking handles an absent material or a quiet pilot.
        A jump or large tail calls for finer h and demotes the degree.
        """
        smoothness = np.zeros(op.k)
        peak = self.residual.max(initial=0.0)
        if not peak:
            return priority, smoothness
        centers, materials = _centers(op), _materials(op)
        for group in np.unique(self.materials):
            source = np.flatnonzero(self.materials == group)
            dest = np.flatnonzero(materials == group)
            if not len(dest):
                continue
            nearest = source[cKDTree(self.centers[source]).query(centers[dest])[1]]
            smoothness[dest] = self.smoothness[nearest]
            # Give both local wavelength and measured residual a vote.
            # The square root softens spikes around concentrated sources.
            priority[dest] = (
                0.5
                * (priority[dest] + np.sqrt(self.residual[nearest] / peak))
                * (1 - smoothness[dest])
            )
        return priority, smoothness


def _faces(op, active):
    """Interior trace pairs in the same orientation, each visited once."""
    planar = hasattr(op, "perimeter")
    for f, face in enumerate(op.ref.faces):
        other = op.plus[:, f] if planar else op.plus[:, f, 0] // op.n
        cells = np.flatnonzero(active & (other > np.arange(op.k)))
        cells = cells[active[other[cells]]]
        if not len(cells):
            continue
        left = op.n * cells[:, None] + face
        right = other[cells]
        if planar:
            linked = op.n * right[:, None] + op.ref.faces[op.other[cells, f], ::-1]
            _, _, tangent = op.edge_geometry(f, op.ref.edge.nodes[:, 1])
            direction = tangent[cells]
        else:
            linked = op.plus[cells, f]
            if op.curved is None:
                direction = op.faces[cells, f, None, :3]
            else:
                _, direction, _ = face_geometry(
                    op, cells, np.full(len(cells), f), op.ref.triangle.nodes
                )
        yield cells, right, left, linked, direction


class Sensor:
    """Streaming P2 or higher pilot on physical triangles or tetrahedra.

    The high-degree tail uses the physical mass-orthogonal complement of
    P(p-1). An additional face residual sees discontinuities even for
    piecewise constant fields. Compare tangential E and H in physical
    units before scaling by material properties, since their normal
    components can legitimately jump at a dielectric interface.
    """

    def __init__(self, op, ids):
        if op.ref.order < 2:
            raise ValueError("DGTD hp smoothness selection needs a pilot of degree at least two")
        self.op, self.ids = op, np.asarray(ids, dtype=np.intp)
        self.planar = hasattr(op, "perimeter")
        active = np.zeros(op.k, dtype=bool)
        active[self.ids] = True
        self.faces = tuple(_faces(op, active))
        self.total, self.tail, self.jump = np.zeros((3, op.k))
        self.inverse = op.inverse_mass if self.planar else op.bulk.inverse_mass(np.arange(op.k))
        # Normalizing an affine mass by volume cancels its determinant.
        # Keep a single copy of both dense operators on an affine mesh.
        affine = op.geometry_order == 1 if self.planar else op.curved is None
        if affine:
            mass = op.ref.mass / op.ref.mass.sum()
            if self.planar:
                self.volume = op.mass.sum(axis=(1, 2))[self.ids]
            else:
                self.volume = op.ref.mass.sum() / abs(np.linalg.det(op.inverse[self.ids]))
        else:
            mass = op.mass[self.ids] if self.planar else mass_matrices(op, self.ids)
            self.volume = mass.sum(axis=(1, 2))
            mass /= self.volume[:, None, None]
        basis = Simplex(op.ref.order - 1, 2 if self.planar else 3).basis(op.ref.nodes)
        test = basis.T @ mass
        high_pass = np.eye(op.n) - basis @ np.linalg.solve(test @ basis, test)
        shape = (len(self.ids), op.n, op.n)
        self.mass = np.broadcast_to(mass, shape)
        self.high_pass = np.broadcast_to(high_pass, shape)

    def sample(self, fields):
        fields = np.asarray(fields, dtype=float).reshape(self.op.k, self.op.n, -1)
        for start in range(0, len(self.ids), 4096):
            block = slice(start, start + 4096)
            ids = self.ids[block]
            values = fields[ids] / np.sqrt(self.inverse[ids, None])
            mass = self.mass[block]
            high = self.high_pass[block] @ values
            self.tail[ids] += (high * (mass @ high)).sum(axis=(1, 2))
            self.total[ids] += (values * (mass @ values)).sum(axis=(1, 2))
        flat = fields.reshape(-1, fields.shape[-1])
        for cells, right, left_trace, right_trace, direction in self.faces:
            jump = flat[left_trace] - flat[right_trace]
            if self.planar:
                v = list(self.op.vector)
                jump[..., v] = direction * (jump[..., v] * direction).sum(axis=-1, keepdims=True)
            else:
                vector = jump.reshape(*jump.shape[:2], 2, 3)
                normal = direction[:, :, None, :]
                vector -= normal * (vector * normal).sum(axis=-1, keepdims=True)
            mean = (jump * jump).mean(axis=1)
            for side in (cells, right):
                np.add.at(self.jump, side, (mean / self.inverse[side]).sum(axis=1))

    def finish(self):
        """Return root-sum-square residuals and energy fractions, suppressing roundoff."""
        total = self.total[self.ids]
        tail = self.tail[self.ids]
        jump = self.jump[self.ids] / len(self.op.ref.faces)
        if not np.isfinite(total + tail + jump).all():
            raise FloatingPointError("Nonfinite DGTD hp pilot indicator")
        scale = np.maximum(total, np.finfo(float).tiny)
        significant = np.maximum(total, jump) > 1e-14 * total.max(initial=0.0)
        tail = np.where((tail > 1e-24 * scale) & significant, tail, 0.0)
        jump = np.where((jump > 1e-24 * scale) & significant, jump, 0.0)
        jump_fraction = jump / (scale + jump)
        return Indicators(
            _centers(self.op)[self.ids],
            _materials(self.op)[self.ids],
            np.sqrt(self.volume * (tail + jump)),
            np.maximum(np.minimum(tail / scale, 1), jump_fraction),
            jump_fraction,
        )


def _optical_size(op):
    """Inradius divided by local wave speed. Tiny slivers should remain cheap."""
    if hasattr(op, "perimeter"):
        radius = 2 * op.mass.sum(axis=(1, 2)) / op.perimeter
    else:
        radius = 1 / op.faces[:, :, 3].sum(axis=1)
    return radius / np.sqrt(op.medium[:, 0] * op.medium[:, 1])


def recommend(op, policy, pilot=None, *, protected=None):
    """Return provisional degrees, promotion priority and unresolved energy fraction.

    Protection of coupling sites, loads and boundaries and the final global
    DOF budget are applied by the caller. Geometry alone remains a fallback
    for an unilluminated or explicitly pilot-free region.
    """
    size = _optical_size(op)
    priority = size / np.max(size)
    smoothness = np.zeros(op.k)
    if pilot is not None:
        priority, smoothness = pilot.transfer(op, priority)
    high, low = op.spec.order, policy.minimum(op.spec.order)
    orders = np.full(op.k, low, dtype=np.int32)
    if high > low:
        # Intermediate levels depend on optical size. Reserve the last
        # promotion for a bounded number of well resolved, active elements.
        orders += np.minimum(high - low - 1, np.floor(priority * (high - low))).astype(np.int32)
        available = np.ones(op.k, dtype=bool) if protected is None else ~np.asarray(protected, bool)
        candidates = np.flatnonzero(available & (smoothness <= policy.smoothness_threshold))
        rank = candidates[np.argsort(-priority[candidates], kind="stable")]
        count = int(np.ceil(np.count_nonzero(available) * policy.refine_fraction))
        orders[rank[:count]] = high
    return orders, priority, smoothness
