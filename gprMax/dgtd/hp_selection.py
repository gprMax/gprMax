"""Field smoothness, candidate refinement and order selection before a DGTD solve."""

from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.spatial import cKDTree

from .bulk import _element_lengths
from .geometry import map_points, mass_matrices, quadrature
from .reference import Simplex

# Keep a small background weight in cells the sampled pulse hasn't reached.
# The pilot density is scaled to a volume-weighted mean of one.
PILOT_PRIOR = 0.01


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
    volume: np.ndarray | None = None
    step_limit: np.ndarray | None = None
    degree: int = 2
    h_score: np.ndarray | None = None
    goal_weight: np.ndarray | None = None

    @property
    def mark_scores(self):
        """Return the actual h-ranking quantity for the refinement report."""
        return self.residual if self.h_score is None else self.h_score

    def h_marks(self, threshold, fraction, *, policy=None, goal_op=None):
        """Only request smaller elements for a resolved signal with a large tail or jump."""
        count = int(np.ceil(fraction * len(self.residual)))
        self.h_score = None
        self.goal_weight = None
        if getattr(policy, "selector", None) == "cost":
            score = np.where(self.smoothness > threshold, self._h_efficiency(), 0.0)
            if policy.goal is not None and goal_op is not None:
                # The pilot omits receiver rows. Bring the production
                # observation weights back to same-material pilot cells.
                weights = goal_op.hp.estimates["goal_weight"]
                centers, groups = _centers(goal_op), _materials(goal_op)
                self.goal_weight = np.ones_like(score)
                for group in np.unique(self.materials):
                    src = np.flatnonzero(groups == group)
                    ids = np.flatnonzero(self.materials == group)
                    if len(src):
                        near = cKDTree(centers[src]).query(self.centers[ids])[1]
                        self.goal_weight[ids] = weights[src[near]]
                score *= self.goal_weight
            self.h_score = score
        else:
            score = np.where(self.smoothness > threshold, self.residual, 0.0)
        ids = np.argsort(-score, kind="stable")[:count]
        return ids[score[ids] > 0]

    def _h_efficiency(self):
        """Rank local isotropic splits against one extra polynomial degree.

        Halving h leaves half the squared error of a jump layer and
        2**(-2*(p+1)) of a smooth truncation error. One p increment
        reduces just the smooth part, following unit-phase Taylor decay.
        A split costs 2**dim children with twice as many time steps.
        The alternative costs a denser local operator and a faster clock.
        These local estimates only rank marks. The remesher separately
        checks the actual candidate mesh and global clock budget.
        """
        p, dim = self.degree, self.centers.shape[1]
        smooth = 1 - self.smoothness
        h_gain = 0.5 * self.smoothness + smooth * (1 - 2.0 ** (-2 * (p + 1)))
        p_gain = smooth * (1 - (p + 2.0) ** -2)
        node_ratio = comb(p + 1 + dim, dim) / comb(p + dim, dim)
        h_eff = h_gain / (2 ** (dim + 1) - 1)
        p_eff = p_gain / ((node_ratio * (p + 2) / (p + 1)) ** 2 - 1)
        # Discount cells where a cheaper p increment also works well.
        # A short local step makes every added child more expensive.
        clock = 1.0 if self.step_limit is None else self.step_limit
        return self.residual**2 * clock * h_eff * (h_eff / (h_eff + p_eff))

    def report(self):
        data = dict(
            hp_centers=self.centers,
            hp_residual=self.residual,
            hp_smoothness=self.smoothness,
            hp_jump_fraction=self.jump_fraction,
        )
        if self.h_score is not None:
            data["hp_h_score"] = self.h_score
        if self.goal_weight is not None:
            data["hp_goal_weight"] = self.goal_weight
        return data

    def _neighbors(self, op):
        """Find the closest matching-material pilot samples in physical coordinates."""
        centers, materials = _centers(op), _materials(op)
        for group in np.unique(self.materials):
            source = np.flatnonzero(self.materials == group)
            dest = np.flatnonzero(materials == group)
            if len(dest):
                nearest = source[cKDTree(self.centers[source]).query(centers[dest])[1]]
                yield dest, nearest

    def transfer(self, op, priority):
        """Transfer from the nearest physical pilot cell of the same material.

        The optical-size ranking handles an absent material or a quiet pilot.
        A jump or large tail calls for finer h and demotes the degree.
        """
        smoothness = np.zeros(op.k)
        peak = self.residual.max(initial=0.0)
        if not peak:
            return priority, smoothness
        for dest, nearest in self._neighbors(op):
            smoothness[dest] = self.smoothness[nearest]
            # Give both local wavelength and measured residual a vote.
            # The square root softens spikes around concentrated sources.
            priority[dest] = (
                0.5
                * (priority[dest] + np.sqrt(self.residual[nearest] / peak))
                * (1 - smoothness[dest])
            )
        return priority, smoothness


def _faces(op, active, surface):
    """Pair interior traces and integrate on their physical edge or face."""
    planar = hasattr(op, "perimeter")
    if planar:
        rule, weights = quadrature(1, 2 * (op.ref.order + op.geometry_order) + 2)
        basis = op.ref.edge.basis(rule)
        surface[:] = op.perimeter
    else:
        # The fourth face entry is twice the area divided by the Jacobian.
        areas = op.faces[:, :, 3] / (2 * abs(np.linalg.det(op.inverse))[:, None])
        curved = op.curved
        if curved is not None:
            areas[curved.ids] = curved.surface @ curved.weights
        surface[:] = areas.sum(axis=1)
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
            _, metric, tangent = op.edge_geometry(f, rule[:, 1])
            yield cells, right, left, linked, tangent[cells], basis, metric[cells] * weights
            continue
        linked = op.plus[cells, f]
        if curved is not None:
            mapped = curved.lookup[cells] >= 0
            if mapped.any():
                rows = curved.lookup[cells[mapped]]
                yield (
                    cells[mapped], right[mapped], left[mapped], linked[mapped],
                    curved.normals[rows, f], curved.trace, curved.surface[rows, f] * curved.weights,
                )
                cells, right = cells[~mapped], right[~mapped]
                left, linked = left[~mapped], linked[~mapped]
        if len(cells):
            # Flat faces share one exact reference mass and a constant normal.
            yield cells, right, left, linked, op.faces[cells, f, None, :3], None, areas[cells, f]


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
        self.surface = np.empty(op.k)
        self.faces = tuple(_faces(op, active, self.surface))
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
        for cells, right, left_trace, right_trace, direction, basis, weight in self.faces:
            jump = flat[left_trace] - flat[right_trace]
            if basis is not None:
                jump = basis @ jump
            if self.planar:
                v = list(self.op.vector)
                jump[..., v] = direction * (jump[..., v] * direction).sum(axis=-1, keepdims=True)
            else:
                vector = jump.reshape(*jump.shape[:2], 2, 3)
                normal = direction[:, :, None, :]
                vector -= normal * (vector * normal).sum(axis=-1, keepdims=True)
            if basis is None:
                mass = self.op.ref.triangle.mass
                integral = (jump * (mass @ jump)).sum(axis=1) * (weight / mass.sum())[:, None]
            else:
                integral = (jump**2 * weight[..., None]).sum(axis=1)
            for side in (cells, right):
                mean = integral / self.surface[side, None]
                np.add.at(self.jump, side, (mean / self.inverse[side]).sum(axis=1))

    def finish(self):
        """Return root-sum-square residuals and energy fractions, suppressing roundoff."""
        total = self.total[self.ids]
        tail = self.tail[self.ids]
        jump = self.jump[self.ids]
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
            volume=self.volume.copy(),
            step_limit=self.op.dt_limits[self.ids],
            degree=self.op.ref.order,
        )


def cell_measures(op):
    """Physical area or volume, including the geometry map of curved cells."""
    if hasattr(op, "perimeter"):
        volume = op.mass.sum(axis=(1, 2))
    else:
        volume = op.ref.mass.sum() / np.abs(np.linalg.det(op.inverse))
        if op.curved is not None:
            volume[op.curved.ids] = op.curved.mass.sum(axis=(1, 2))
    return volume


def error_estimates(op, policy, pilot=None):
    """Predict the reducible integrated squared field error for degrees 0..P.

    For a smooth wave, the first omitted Taylor term on an interval
    spanning half an element scales as theta**(p+1)/(p+1)!. Use the long
    edge bound for accuracy, including mapped geometry. The inradius
    belongs to the clock estimate and can be tiny on a long thin cell.
    Without a requested frequency normalize the largest transit time to
    unit phase. The table is a dimensionless ranking proxy, not a bound.
    """
    volume = cell_measures(op)
    weight = volume / volume.sum()
    smoothness = np.zeros(op.k)
    if pilot is not None and pilot.residual.max(initial=0.0) > 0:
        # Transfer a density, not a cell integral. A coarse pilot cell
        # covering many production cells must not multiply its influence.
        # The uniform prior retains coverage outside the sampled pulse.
        measure = np.ones_like(pilot.residual) if pilot.volume is None else pilot.volume
        density = (pilot.residual / pilot.residual.max()) ** 2 / measure
        density /= np.average(density, weights=measure)
        for dest, nearest in pilot._neighbors(op):
            smoothness[dest] = pilot.smoothness[nearest]
            reducible = np.maximum(1 - smoothness[dest], np.finfo(float).eps)
            weight[dest] *= (PILOT_PRIOR + density[nearest]) * reducible

    length = _element_lengths(op)
    if policy.resolve_frequency is None:
        transit = length / np.sqrt(op.medium[:, 0] * op.medium[:, 1])
        theta = transit / transit.max()
    else:
        # Use the same dispersive and anisotropic wavelength as the hard
        # resolution floor. Ten intervals per wavelength imply theta < 2
        # throughout the supported P1..P6 range.
        theta = np.empty(op.k)
        frequency = np.array([policy.resolve_frequency], dtype=float)
        for group in np.unique(op.bulk.groups):
            mask = op.bulk.groups == group
            theta[mask] = np.pi * length[mask] * op.bulk._inverse_wavelength(group, frequency)[0]
    errors = np.empty((op.k, op.spec.order + 1))
    term = np.sqrt(weight)
    for p in range(op.spec.order + 1):
        term = term * theta / (p + 1)
        errors[:, p] = term**2
    return errors, smoothness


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
