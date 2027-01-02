"""Bulk mesh and polynomial degree trials sharing the ordinary P1 refinement pilot."""

from dataclasses import dataclass, replace
from math import comb

import numpy as np
from scipy.spatial import cKDTree

from .bulk import _element_lengths
from .hp_grading import pays_for_degree, prune_isolated, update_stride
from .hp_points import PointPatch
from .hp_selection import _centers, _materials, cell_measures
from .hp_shape import footprint
from .user_objects import _DegreePolicy


def _neighbors(op):
    if hasattr(op, "perimeter"):
        return op.plus
    return op.plus[:, :, 0] // op.n


def _curved(op):
    """Identify non-affine geometry even when all cells have higher-order nodes."""
    if not hasattr(op, "perimeter"):
        return np.empty(0, dtype=np.intp) if op.curved is None else op.curved.ids
    if op.geometry_order == 1:
        return np.empty(0, dtype=np.intp)
    from .reference import Simplex

    affine = Simplex(op.geometry_order, 2).nodes @ op.xyz
    span = np.ptp(op.xyz, axis=1).max(1)
    tol = 1e-10 * span + 32 * np.finfo(float).eps * np.abs(op.xyz).max(axis=(1, 2))
    return np.flatnonzero(np.abs(affine - op.geometry_nodes).max(axis=(1, 2)) > tol)


def geometry_ceilings(reference, nominal, maximum, objects=None):
    """Count intact same-material face rings on the accepted physical mesh.

    A coarse pilot may not resolve thin gaps, embedded walls, material
    interfaces, ports or source cells. A wider replacement needs more
    clearance on the production mesh as well as smoother pilot fields.
    """
    from .hp import _pin
    from .point_sources import point_elements

    op = reference.op
    if objects is None:
        objects = getattr(reference, "objects", ())
    planar = hasattr(op, "perimeter")
    if planar:
        from .hp_coupled import protected_planar

        pml = np.flatnonzero(op.pml_nodes.any(axis=1))
        protected = protected_planar(op, objects)
    else:
        pml = getattr(getattr(reference, "pml", None), "elements", ())
        protected = ()
    excluded, _, points = _pin(op, objects, pml, protected)
    excluded[_curved(op)] = True
    if points:
        excluded[point_elements(op, points)] = True

    adjacent = _neighbors(op)
    neighbors = adjacent.clip(min=0)
    material = _materials(op)
    interior = ((adjacent >= 0) & (material[neighbors] == material[:, None])).all(
        axis=1
    )
    limit = np.full(op.k, nominal, dtype=np.int32)
    clear = ~excluded
    for degree in range(nominal + 1, maximum + 1):
        clear &= interior & clear[neighbors].all(axis=1)
        if not clear.any():
            break
        limit[clear] = degree
    return limit


class PatchSensor:
    """Measure disagreement between neighboring affine field reconstructions.

    Extrapolate each P1 field to the neighboring centroid across connected
    same-material faces. The residual vanishes for a common linear field,
    even with a large gradient. A jump or curvature increases it. Do not
    extrapolate through conductors, across materials or into auxiliaries.
    """

    def __init__(self, op, ids):
        self.centers = _centers(op)
        self.materials = _materials(op)
        self.length = _element_lengths(op)
        self.energy = np.zeros(op.k)
        self.error = np.zeros(op.k)
        self.valid = np.zeros(op.k, bool)
        self.valid[ids] = True
        planar = hasattr(op, "perimeter")
        neighbors = _neighbors(op)
        same = (neighbors >= 0) & self.valid[neighbors.clip(min=0)]
        same &= self.materials[neighbors.clip(min=0)] == self.materials[:, None]
        self.valid &= same.all(axis=1)
        # A chord fit on a curved cell can mistake geometry for smoothness.
        self.valid[_curved(op)] = False
        self.cells = np.flatnonzero(self.valid)
        self.peers = neighbors[self.cells]
        # Use chord geometry for the affine fit. Mapped edge lengths and
        # physical centers still govern the footprint and resolution tests.
        xyz = op.xyz[self.cells]
        offset = self.centers[self.peers] - xyz[:, :1]
        self.weights = offset @ np.linalg.inv(xyz[:, 1:] - xyz[:, :1])
        inverse = op.inverse_mass if planar else op.bulk.inverse_mass(np.arange(op.k))
        self.scale = 1 / np.sqrt(inverse)
        self.shape = (op.k, op.n, -1)

    def sample(self, fields):
        values = fields.get() if hasattr(fields, "get") else fields
        values = np.asarray(values).reshape(self.shape) * self.scale[:, None]
        self.energy += np.mean(np.sum(values**2, axis=2), axis=1)
        mean = values.mean(axis=1)
        for first in range(0, len(self.cells), 4096):
            part = slice(first, first + 4096)
            block = values[self.cells[part]]
            delta = block[:, 1:] - block[:, :1]
            residual = (
                block[:, :1] + self.weights[part] @ delta - mean[self.peers[part]]
            )
            self.error[self.cells[part]] += np.mean(np.sum(residual**2, axis=2), axis=1)

    def finish(self):
        if not np.isfinite(self.energy + self.error).all():
            raise FloatingPointError("Nonfinite DGTD hp patch signal")
        # Quiet regions cannot provide evidence for enlarging elements.
        lit = self.valid & (self.energy > self.energy.max(initial=0) * 1e-10)
        roughness = np.ones_like(self.energy)
        roughness[lit] = self.error[lit] / (self.error[lit] + self.energy[lit])
        return Samples(
            self.centers,
            self.materials,
            self.length,
            lit,
            roughness,
            self.cells,
            self.peers,
        )


@dataclass
class Samples:
    centers: np.ndarray
    materials: np.ndarray
    length: np.ndarray
    lit: np.ndarray
    roughness: np.ndarray

    cells: np.ndarray
    peers: np.ndarray

    def ceilings(self, nominal, maximum, threshold):
        """Each extra degree needs another smooth ring of connected pilot cells."""
        result = np.full(len(self.lit), nominal, dtype=np.int32)
        score = np.where(self.lit, self.roughness, np.inf)
        for order in range(nominal + 1, maximum + 1):
            if order > nominal + 1:
                # Halve the allowed RMS disagreement for each larger footprint.
                threshold *= 0.25
                score[self.cells] = np.maximum(
                    score[self.cells], score[self.peers].max(axis=1)
                )
            selected = score <= threshold
            if not selected.any():
                break
            result[selected] = order
        return result

    def transfer(self, op):
        """Require nearby supporting cells of the same material."""
        centers = _centers(op)
        distance, near = cKDTree(self.centers).query(centers)
        covered = (distance <= self.length[near]) & (
            self.materials[near] == _materials(op)
        )
        return covered & self.lit[near], self.roughness[near], near


def _wave_interval(op, group):
    """Length per polynomial interval for ten intervals per shortest sampled wavelength."""
    from gprMax.dispersion import diagnostic_frequencies

    maximum = op.spec.mesh_sizing.max_frequency
    axes = op.bulk.axes[group]
    # A Lorentz peak can be well inside the band. Use the same pole-centred
    # samples as CAD sizing, including for the final, mapped edge check.
    frequency = (
        diagnostic_frequencies(axes, maximum)
        if any(getattr(axis, "poles", 0) for axis in axes)
        else np.array([maximum], dtype=float)
    )
    density = op.bulk._inverse_wavelength(group, frequency).max()
    return float(0.1 / density) if density > 0 else 0.0


def _shape_limits(reference, maximum):
    """Lengths in CAD units multiplying inverse altitudes at each trial degree.

    Reproduce the affine bulk part of element_step_limits and ab_step_limits.
    The assembled operator still checks loads, mapping, damping and final orders.
    """
    from .lts import trace_weights
    from .reference import ReferenceTet

    op = reference.op
    planar = hasattr(op, "perimeter")
    ab = op.spec.time_integrator in ("ab3", "lts-ab3")
    degrees = np.arange(op.spec.order, maximum + 1)
    if planar:
        factor = (degrees + 1) * (degrees + 2) / 2
        damping = op.gamma.max(axis=1)
    else:
        factor = (degrees + 1) ** 2 / 2
        damping = op.medium[:, 2:4].max(axis=1)
    courant = min(op.spec.courant, 0.25) if planar and ab else op.spec.courant
    trace = None
    if ab and not planar:
        trace = np.stack([trace_weights(ReferenceTet(int(p))) for p in degrees])
    limits = {}
    groups, first = np.unique(op.bulk.groups, return_index=True)
    for group, i in zip(groups, first, strict=True):
        loss = (damping[i] + op.bulk.rate[i]) * reference.dt
        distance = (
            np.sqrt(op.medium[i, 0] * op.medium[i, 1])
            * reference.dt
            / op.spec.length_scale
        )
        weights = factor[:, None] * distance / (courant - loss)
        if trace is not None:
            weights = np.column_stack((weights, trace * distance / (0.5 - loss)))
        limits[op.bulk.materials[group].ID] = {
            "weights": weights.tolist(),
            "interval": _wave_interval(op, group) / op.spec.length_scale,
            "nominal": int(degrees[0]),
        }
    return limits


@dataclass
class BulkTargets:
    """Local multipliers sampled on the reference mesh plus ordinary h marks."""

    marks: object
    centers: np.ndarray
    factors: np.ndarray
    patch: PointPatch | None = None
    shape_limits: dict | None = None
    support: tuple | None = None

    def write(self, options, path, spec, axes=None):
        def cad(points):
            xyz = points
            if axes is not None:
                xyz = np.tile(np.asarray(spec.bounds[0], float), (len(points), 1))
                xyz[:, axes] = points
            return (xyz - spec.origin) / spec.length_scale

        data = {"centers": cad(self.centers), "factors": self.factors}
        if self.support is not None:
            limits, lengths, pilot, degrees = self.support
            data.update(
                limits=limits,
                lengths=lengths / spec.length_scale,
                pilot=cad(pilot),
                degrees=degrees,
            )
        if self.patch is not None and len(self.patch.vertices):
            data.update(
                vertices=cad(self.patch.vertices),
                entities=self.patch.entities,
                connectivity=self.patch.connectivity,
            )
        np.savez(path, **data)
        options["hp_bulk"] = str(path)
        if self.shape_limits:
            options["sizing"]["hp_shape"] = self.shape_limits
        return self.marks


@dataclass(frozen=True)
class Clock:
    """Already rounded production clock for one mesh-only reference."""

    dt: float
    sync: float
    iterations: int
    timewindow: float | None = None

    @classmethod
    def capture(cls, plan):
        if hasattr(plan, "medium"):
            medium = plan.medium
            return cls(plan.dt, medium.dt, medium.iterations, getattr(medium, "timewindow", None))
        return cls(plan.dt, plan.dt * plan.steps, plan.steps)

    def coupled(self, host_dt, limit, levels):
        """Fit dyadic blocks into the reference number of ticks per Yee half-step."""
        steps = self.iterations
        if host_dt / (2 * steps) != self.dt or limit < self.dt:
            raise ValueError("hp mesh exceeds the reference coupled fine-step limit")
        # The largest power of two dividing steps is its lowest set bit.
        return steps, min(steps & -steps, 1 << (levels - 1))

    def apply(self, medium, limit):
        if limit < self.dt:
            raise ValueError("hp mesh exceeds the reference fine-step limit")
        medium.dt = self.sync
        medium.iterations = self.iterations
        # Reconstructing a duration from rounded intervals can move an
        # explicit source stop just outside the window.
        medium.timewindow = (
            self.timewindow if self.timewindow is not None else (self.iterations - 1) * self.sync
        )


def _trim_promotions(
    op,
    previous,
    centers,
    orders,
    nominal,
    protected,
    length,
    budget,
    *,
    previous_strides=None,
    rates=None,
    clock=None,
):
    """Keep optional higher degrees in coherent patches that replace enough cells."""
    top = op.spec.order
    if top <= nominal + 1 or not np.any(orders[~protected] > nominal + 1):
        return

    adjacent = _neighbors(op)
    peers = adjacent.clip(min=0)
    material = _materials(op)
    same = (adjacent >= 0) & (material[peers] == material[:, None])
    if previous is not None:
        near = cKDTree(_centers(previous)).query(centers)[1]
        comparable = _materials(previous)[near] == material
        prior = previous.hp.orders[near]
        old_size = cell_measures(previous)[near]
        size = cell_measures(op)
        dim = centers.shape[1]

    # One simultaneous decision per degree. Repeatedly stripping the new
    # boundary can erase narrow but well-resolved patches. Never lower a
    # protected degree or violate the local wavelength requirement.
    for p in range(top, nominal + 1, -1):
        optional = (orders == p) & ~protected & (length <= budget * (p - 1))
        if not optional.any():
            continue
        high = (orders >= p) & ~protected
        trim = np.count_nonzero(same & high[peers], axis=1) < 2
        if previous is not None:
            # The simplex node count grows by (p+d)/p from P(p-1) to Pp.
            # Compare locally with the actual lower-order remesh. The two
            # triangulations need not have matching element boundaries.
            required = old_size * (p + dim)
            if previous_strides is not None:
                # Compare node updates per unit area/volume over one sync.
                # A faster local clock must pay for its extra updates. A
                # slower clock never relaxes the spatial node-count floor.
                stride = update_stride(op, rates[:, p], clock)
                required *= np.maximum(1, previous_strides[near] / stride)
            trim |= comparable & (prior == p - 1) & (size * p < required)
        orders[optional & trim] -= 1


class WavelengthLimit(ValueError):
    """Local sizing constraints for one retry of a joint mesh proposal."""

    def __init__(self, centers, groups, lengths, caps):
        super().__init__("hp mesh exceeds local wavelength budget")
        self.centers, self.groups = centers, groups
        self.lengths, self.caps = lengths, caps

    def repair(self, trial):
        """Tighten only same-material targets within one offending edge length."""
        targets = trial.targets
        tree = cKDTree(targets.centers)
        factors = targets.factors.copy()
        for center, group, length, cap in zip(
            self.centers, self.groups, self.lengths, self.caps, strict=True
        ):
            ids = np.asarray(tree.query_ball_point(center, length), dtype=int)
            ids = ids[trial.groups[ids] == group]
            factors[ids] = np.minimum(factors[ids], cap)
        if np.array_equal(factors, targets.factors):
            return None
        return replace(trial, targets=replace(targets, factors=factors))


@dataclass
class Proposal:
    """One joint trial, discarded after compiling the actual degree map."""

    spec: object
    clock: Clock
    targets: BulkTargets
    nominal: int
    threshold: float
    samples: Samples
    lengths: np.ndarray
    groups: np.ndarray
    ceilings: np.ndarray
    factors: np.ndarray
    reference_limits: np.ndarray | None = None
    measures: np.ndarray | None = None
    strides: np.ndarray | None = None
    previous: object | None = None
    previous_strides: np.ndarray | None = None
    report: dict | None = None

    def _record(self, **metrics):
        if self.report is not None:
            for key, value in metrics.items():
                self.report[f"hp_p{self.spec.order}_{key}"] = int(value)

    def _support(self, op, mask, enlarged, scale):
        lit, rough, support = self.samples.transfer(op)
        larger = enlarged & lit & (scale > 1) & (rough <= self.threshold) & ~mask
        larger[_curved(op)] = False
        patch = self.targets.patch
        retained = patch.match(op) if patch is not None else []
        larger[retained] = False
        ceiling = np.where(
            larger, np.minimum(op.spec.order, self.ceilings[support]), self.nominal
        )
        # The nearest centre cannot see a rough island covered by a larger
        # element. Include both the pilot and the accepted production mesh.
        initial = ceiling.copy()
        footprint(op.xyz, larger, self.samples.centers, self.ceilings, ceiling)
        footprint(op.xyz, larger, self.targets.centers, self.reference_limits, ceiling)
        self._record(
            retained_patch_cells=len(retained),
            footprint_limited=np.count_nonzero(ceiling < initial),
        )
        return ceiling, lit, rough, retained

    def _check_clock(self, op, orders, mask, length, budget, rates):
        """Meet the reference tick while preserving the spatial resolution floor."""
        # A CFL-limited degree can come down only if the next lower
        # degree still resolves the longest physical edge.
        for p in range(op.spec.order, self.nominal, -1):
            limited = (orders == p) & (rates[:, p] > 1 / self.clock.dt)
            orders[limited & ~mask & (length <= budget * (p - 1))] -= 1
        adjacent = _neighbors(op)
        required = (orders <= self.nominal) | (length > budget * (orders - 1))
        prune_isolated(orders, adjacent, _materials(op), mask, required)
        if np.any(rates[np.arange(op.k), orders] > 1 / self.clock.dt):
            raise ValueError("hp mesh exceeds the reference fine-step limit")
        left, face = np.where(adjacent > np.arange(op.k)[:, None])
        jump = np.abs(orders[left] - orders[adjacent[left, face]])
        self._record(
            mixed_faces=np.count_nonzero(jump),
            max_degree_jump=jump.max(initial=0),
        )

    def degrees(self, op, mask, objects, pml):
        from .hp_work import _rates

        centers = _centers(op)
        tree = cKDTree(self.targets.centers)
        # Inspect a neighborhood rather than one potentially tiny reference cell.
        near = tree.query(centers, k=min(8, len(self.lengths)))[1].reshape(op.k, -1)
        material = _materials(op)
        matching = self.groups[near] == material[:, None]
        local = np.where(matching, self.lengths[near], 0).max(axis=1)
        length = _element_lengths(op)
        scale = np.where(matching[:, 0], self.targets.factors[near[:, 0]], 1.0)
        # A foreign nearest centre prevents promotion, but cannot waive
        # the wavelength check on this side of a material interface.
        enlarged = length > local
        enlarged[op.physical_count :] = False
        ceiling, lit, rough, retained = self._support(op, mask, enlarged, scale)
        larger = ceiling > self.nominal
        top = op.spec.order
        orders = np.full(op.k, self.nominal, dtype=np.int32)
        # Only lower order where a finer target was actually achieved.
        lower = op.spec.hp_refinement.min_order
        fine = (
            lit
            & (rough > self.threshold)
            & (scale < 1)
            & (length * self.nominal <= local * lower)
        )
        orders[fine] = lower
        orders[retained] = self.nominal
        orders[mask] = top

        # Compare each realized shape with the actual integration method.
        # Demote a CFL-limited promotion only if the original local resolution
        # is retained. Otherwise the entire remesh must be discarded.
        rates = _rates(op, op.spec.time_integrator, objects, pml)
        # On a newly stretched edge retain ten intervals per wavelength,
        # or the local resolution of a coarser reference. Use the actual
        # mapped edge bound, independently of the inradius CFL estimate.
        budget = local / self.nominal
        for group in np.unique(op.bulk.groups):
            ids = op.bulk.groups == group
            budget[ids] = np.maximum(budget[ids], _wave_interval(op, group))
        # A long, thin simplex can have little volume. Compare actual
        # measures rather than inferring volume from the longest edge.
        pays = pays_for_degree(
            op,
            self.nominal + 1,
            near,
            matching,
            self.measures,
            self.strides,
            rates,
            self.clock,
        )
        promote = pays | (length > budget * self.nominal)
        orders[larger & promote] = self.nominal + 1
        # A large smooth region may still be graded near CAD features. Only
        # spend another degree where a lower tier would miss the realized
        # growth or wavelength target. Recheck support on the new mesh.
        for p in range(self.nominal + 2, top + 1):
            previous = self.factors[p - 1]
            needs = (length > previous * local) | (length > budget * (p - 1))
            supported = (ceiling >= p) & (scale > previous)
            orders[larger & supported & needs] = p
        _trim_promotions(
            op,
            self.previous,
            centers,
            orders,
            self.nominal,
            mask,
            length,
            budget,
            previous_strides=self.previous_strides,
            rates=rates,
            clock=self.clock,
        )
        allowed = budget * orders
        bad = enlarged & (length > allowed)
        if bad.any():
            caps = np.minimum(orders[bad], scale[bad] * allowed[bad] / length[bad])
            raise WavelengthLimit(
                centers[bad], material[bad], length[bad], np.maximum(1, caps)
            )
        self._check_clock(op, orders, mask, length, budget, rates)
        return orders, larger.astype(float), rough


def proposals(reference, samples, policy, targets, report=None, objects=None):
    """Try progressively larger size fields against the same reference plan."""
    op = reference.op
    nominal = op.spec.order
    maximum = policy.max_order
    low = policy.min_order or min(nominal, max(2, nominal - 1))
    ceilings = samples.ceilings(nominal, maximum, policy.smoothness_threshold)
    if ceilings.max(initial=nominal) == nominal:
        return
    lit, rough, support = samples.transfer(op)
    from .study import hp_objects

    objects = list(
        hp_objects(getattr(reference, "objects", ()) if objects is None else objects)
    )
    allowed = geometry_ceilings(reference, nominal, maximum, objects)
    patch = PointPatch.collect(op, objects, _neighbors(op)) if objects else None
    field = np.where(lit, ceilings[support], nominal)
    local = np.minimum(field, allowed)
    if report is not None:
        if patch is not None:
            report["hp_site_cells"] = patch.sites
            report["hp_patch_cells"] = len(patch.centers)
            report["hp_embedded_vertices"] = len(patch.vertices)
        report["hp_geometry_limited"] = int(np.count_nonzero(field > allowed))
        for p in range(nominal + 1, maximum + 1):
            report[f"hp_p{p}_eligible"] = int(np.count_nonzero(local >= p))
    if low < nominal and policy.max_refinement_factor >= nominal / low:
        local[lit & (rough > policy.smoothness_threshold) & (allowed > nominal)] = low
    count = op.physical_count
    local = local[:count]
    centers = _centers(op)[:count]
    lengths = _element_lengths(op)[:count]
    groups = _materials(op)[:count]
    resolution = op.spec.mesh_sizing.resolution(nominal)
    factors = np.ones(maximum + 1)
    factors[low] = low / nominal
    # Keep the first trial and the transition through the first smooth
    # ring conservative. Broader patches can also trade excess elements
    # per wavelength for larger cells. The realized edge check still applies.
    first = nominal + 1
    transition = local == first
    if not np.any(local >= first):
        return
    shape_limits = _shape_limits(reference, int(local.max()))
    measures = cell_measures(op)[:count]
    # Freeze the physical outer absorber on the same mesh as the clock.
    # A count-based thickness otherwise grows with the median edge length.
    widths = getattr(reference, "widths", None)
    if getattr(reference, "pml", None) is not None:
        widths = reference.pml.thickness
    for top in range(first, local.max(initial=nominal) + 1):
        stretch = 1 if top == first else max(1, resolution / 10)
        factor = min(
            policy.max_coarsening_factor,
            (1 + top - nominal) * stretch,
            top * resolution / 10,
        )
        factors[top] = max(1, factor)
        if factors[top] <= factors[top - 1]:
            if report is not None:
                report[f"hp_p{top}_reason"] = "no increase in requested element size"
            continue
        if top == first + 1 and 2 * stretch < factor:
            # On the wider trial, account for the extra length P(first)
            # can already cover before promoting interior cells again.
            factors[first] = 2 * stretch
        if (
            top > nominal + 1
            and np.count_nonzero(local >= top) < factor ** centers.shape[1]
        ):
            if report is not None:
                report[f"hp_p{top}_reason"] = (
                    "too few eligible cells for requested size"
                )
            break
        scale = factors[np.minimum(local, top)]
        scale[transition] = np.minimum(scale[transition], 2)
        limits = np.clip(local, nominal, top)
        support = limits, lengths, samples.centers, ceilings
        field = BulkTargets(targets, centers, scale, patch, shape_limits, support)
        spec = replace(
            op.spec, order=top, hp_refinement=_DegreePolicy(min_order=low, pilot=False),
            hp_pml_widths=None if widths is None else tuple(widths.ravel()),
        )
        yield Proposal(
            spec,
            Clock.capture(reference),
            field,
            nominal,
            policy.smoothness_threshold,
            samples,
            lengths,
            groups,
            ceilings,
            factors.copy(),
            limits,
            measures,
            getattr(reference, "strides", None),
            report=report,
        )


def work(plan, *, objects=None):
    """Estimate update work per simulated second on the actual LTS schedule."""
    op = plan.op
    hp = getattr(op, "hp", None)
    dim = op.xyz.shape[-1]
    strides = np.ones(op.k) if plan.strides is None else plan.strides.copy()
    if objects is None:
        objects = getattr(plan, "objects", ())
    if plan.strides is not None and objects:
        # The production stepper pins these cells during source binding.
        # Include them on both sides of the comparison without mutating
        # the reference schedule in case the trial is rejected.
        from .hp import _pin
        from .hp_work import _fast_cells

        _, fast, _ = _pin(op, objects, (), ())
        forced = _fast_cells(op, fast, objects, op.spec.time_integrator, None)
        strides[forced] = 1
    if dim == 2 and hasattr(plan, "rates"):
        # The standalone planar stepper multiplies only the sparse rows
        # due on a tick. Count actual projected cross-degree couplings,
        # including the material, wall and PML state owned by each cell.
        from .evolution2d import Evolution2D

        # Assembly and projection are identical for pricing, calibration
        # and stepping. Retain only the matrices, never any stepper state.
        system = getattr(plan, "hp_system", None)
        if system is None:
            plan.hp_system = system = Evolution2D(op, plan.rates)
        entries = np.diff(system.matrix.indptr)
        return float(np.sum(entries / strides[system.owners]) / plan.dt)

    compact = hp is not None and hp.storage == "compact"
    degrees = hp.orders if compact else op.spec.order
    overhead = 0
    if dim == 3 and op.spec.time_integrator == "lts-ab3" and hasattr(plan, "medium"):
        from gprMax import config

        if config.sim_config.general["solver"] == "cpu":
            # Expanded OpenMP updates include history and trace work in
            # addition to the dense products. See the fixed-clock cavity
            # measurements in testing/dgtd/hp_refinement/joint.
            overhead = 64
    costs = [0]
    for p in range(1, op.spec.order + 1):
        n, nf = comb(p + dim, dim), comb(p + dim - 1, dim - 1)
        costs.append(n * (dim * n + (dim + 1) * nf + 1 + overhead))
    return float((np.asarray(costs)[degrees] / strides).sum() / plan.dt)
