"""Short forward solves to choose local Gmsh sizes in physical coordinates."""

import json
import logging
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.constants import c, physical_constants
from scipy.spatial import cKDTree

from .geometry import control_points, map_points
from .hp_mesh import Clock, PatchSensor, WavelengthLimit, proposals
from .hp_mesh import work as hp_work
from .hp_selection import Sensor, automatic_hp
from .reference import Simplex
from .user_objects import DGTDMesh, DGTDMeshRefinement, _DegreePolicy

logger = logging.getLogger(__name__)
Z0 = physical_constants["characteristic impedance of vacuum"][0]


@dataclass(frozen=True)
class _HPPilot(DGTDMeshRefinement):
    hp: _DegreePolicy | None = None
    remesh: bool = True


def pilot_settings(region, frequency):
    """Retain the CAD, material band and coupling constraints on the pilot mesh."""
    policy = region.solver.mesh_refinement
    if policy is True or not policy:
        policy = DGTDMeshRefinement()
    hp = automatic_hp(region.solver)
    if hp:
        if policy.indicator != "auto":
            raise ValueError(
                "Automatic DGTD hp selection requires mesh_refinement indicator='auto'. "
                "Set _DegreePolicy(pilot=False) to keep a P1 derivative indicator."
            )
        policy = _HPPilot(
            **vars(policy),
            hp=region.solver.hp_refinement,
            remesh=bool(region.solver.mesh_refinement),
        )
    degree = region.mesh.geometry_order
    degree = min(region.solver.field_order, 3) if degree == "auto" else degree
    if frequency is None:
        # The coupled pilot goes through make_spec again. Preserve "auto"
        # on a .msh file to read its actual map, independent of field degree.
        mesh = DGTDMesh(preset=None, geometry_order=region.mesh.geometry_order)
    elif policy.pilot_preset == "production":
        # Resolve "auto" before dropping the pilot field degree. Curved CAD
        # can require the production size limits to keep a valid mapping.
        mesh = replace(region.mesh, max_frequency=frequency, geometry_order=degree)
    else:
        mesh = DGTDMesh(
            policy.pilot_preset,
            max_frequency=frequency,
            match_yee=region.mesh.match_yee,
            geometry_order=degree,
            terrain_intervals=region.mesh.terrain_intervals,
        )
    solver = replace(
        region.solver,
        field_order=2 if hp else 1,
        time_integrator="auto",
        convergence=None,
        mesh_refinement=False,
        **({"hp_refinement": None} if hasattr(region.solver, "hp_refinement") else {}),
        courant=min(region.solver.courant or 0.75, 0.75),
    )
    return policy, mesh, solver


def pilot_objects(children, *, fit_ports=True):
    """Omit outputs and fit P1 port traces only on meshes being piloted."""
    from gprMax.user_objects import cmds_multiuse as multi
    from gprMax.user_objects.user_objects import OutputUserObject

    result = []
    for obj in children:
        if isinstance(obj, (OutputUserObject, multi.Rx, multi.RxArray)):
            continue
        if fit_ports and isinstance(obj, multi.EigenmodePort):
            obj = deepcopy(obj)
            obj.kwargs["element_order"] = 1
        result.append(obj)
    return result


def pilot_steps(policy, objects, xyz, dt, steps, *, op=None, medium=None):
    """Allow the pulse to reach the device even when the final record is long."""
    from gprMax.user_objects.cmds_multiuse import EigenmodeBand, Waveform

    if policy.pilot_duration is not None:
        duration = policy.pilot_duration
    else:
        frequencies = []
        delay = gated_until = duration = 0.0
        for obj in objects:
            if getattr(obj, "_dgtd_scale", 1) == 0:
                continue
            params = obj.kwargs
            stop = params.get("stop")
            if stop is not None and np.isfinite(stop):
                gated_until = max(gated_until, stop)
            if isinstance(obj, Waveform) and params["wave_type"].lower() not in ("impulse", "user"):
                if params["freq"] > 0:
                    frequencies.append(params["freq"])
            if isinstance(obj, EigenmodeBand):
                bandwidth = params["fmax"] - params["fmin"]
                if bandwidth > 0 or params["fmin"] > 0:
                    duration = max(duration, 10 / (bandwidth or params["fmin"]))
            delay = max(delay, params.get("delay_s") or 0, params.get("start") or 0)
        if frequencies:
            duration = max(duration, 2.5 / min(frequencies))
        # Allow a diagonal transit at the slowest material phase speed.
        # For unbanded inputs use the instantaneous constitutive coefficients.
        slowness = 1 / c
        if op is not None:
            inverse = op.bulk.inverse_by_group
            slow = 1 / np.sqrt(inverse[:, :3].min(axis=1) * inverse[:, 3:].min(axis=1))
            slowness = max(slowness, slow.max())
            if frequencies:
                band = np.asarray(frequencies, float)
                for group in np.unique(op.bulk.groups):
                    slowness = max(slowness, (op.bulk._inverse_wavelength(group, band) / band).max())
        crossing = np.linalg.norm(np.ptp(xyz, axis=0)) * slowness
        if medium is not None:
            for wave in medium.waveforms:
                if wave.type != "user" or not wave.amp:
                    continue
                # A table can contain a long quiet lead-in. Include the last
                # nonzero interpolation interval, then allow a transit.
                if hasattr(wave.userfunc, "x") and hasattr(wave.userfunc, "y"):
                    time, values = wave.userfunc.x, wave.userfunc.y
                    active = np.flatnonzero(values)
                    if active.size:
                        end = time[min(active[-1] + 1, len(time) - 1)]
                        gated_until = max(gated_until, delay + end)
        if not duration:
            # No carrier or analysis band was supplied, e.g. a user waveform.
            duration = 0.2 * (steps - 1) * dt
        duration = max(delay + max(crossing, duration), gated_until + crossing)
    if duration >= (steps - 1) * dt:
        return steps
    return 1 + int(np.ceil(duration / dt))


def pilot_indices(steps, dt=None, objects=()):
    """Stratify the transfer budget without repeatedly hitting the same drive phase."""
    if steps <= 33:
        return set(range(steps))
    uniform = np.rint(np.linspace(0, steps - 1, 33)).astype(int)
    chosen = {0, steps - 1}
    carriers, unknown = set(), False
    if dt is not None:
        from gprMax.user_objects import cmds_multiuse as multi

        for obj in objects:
            if getattr(obj, "_dgtd_scale", 1) == 0:
                continue
            p = obj.kwargs
            if isinstance(obj, multi.Waveform):
                if p.get("wave_type", "").lower() in ("impulse", "user") or not p.get("freq"):
                    unknown = True
                else:
                    carriers.add(p["freq"])
            elif isinstance(obj, multi.ExcitationFile):
                unknown = True
            elif isinstance(obj, multi.EigenmodeBand):
                carriers.add((p["fmin"] + p["fmax"]) / 2)
            start, stop = p.get("start") or p.get("delay_s") or 0, p.get("stop")
            if stop is not None and np.isfinite(stop):
                # Include the first completed field step after a narrow gate.
                chosen.add(max(0, min(steps - 1, int(np.ceil(stop / dt)))))
            elif start:
                chosen.add(max(0, min(steps - 1, 1 + int(np.floor(start / dt)))))
    if carriers and not unknown and chosen.issubset(uniform):
        # For sin(wt+phase), the largest relative error in mean square over
        # all phases is |mean(exp(2iwt))|. Retain evenly spaced samples when
        # at least half of each carrier's cycle-average energy is visible,
        # even at the worst phase. This avoids disturbing well-spread samples.
        if all(abs(np.mean(np.exp(4j * np.pi * f * dt * uniform))) <= 0.5 for f in carriers):
            return set(uniform)
    if len(chosen) >= 33:
        return set(np.asarray(sorted(chosen))[np.rint(np.linspace(0, len(chosen) - 1, 33)).astype(int)])
    # Stratify the ranks of the remaining samples, avoiding duplicate picks
    # even on a 34-step record. Irrational offsets disrupt periodic aliases.
    count = 33 - len(chosen)
    limits = np.linspace(0, steps - len(chosen), count + 1, dtype=int)
    offsets = (np.arange(1, count + 1) * ((np.sqrt(5) - 1) / 2)) % 1
    ranks = limits[:-1] + (np.diff(limits) * offsets).astype(int)
    for index in sorted(chosen):
        ranks += ranks >= index
    return chosen.union(ranks)


def localized_marks(score, fraction, tolerance):
    """Do not break ties by mesh numbering for spatially uniform fields."""
    if not np.isfinite(score).all():
        raise FloatingPointError("Nonfinite DGTD pilot indicator")
    if not len(score) or np.ptp(score) <= tolerance * score.max():
        return np.empty(0, int)
    count = int(np.ceil(len(score) * fraction))
    selected = np.argsort(-score, kind="stable")[:count]
    return selected[score[selected] > 0]


class Pilot:
    """Stream derivative or hp indicators at synchronized samples."""

    def __init__(self, policy, op, steps, dt, *, pml=None, objects=()):
        self.op = op
        self.dt = dt
        self.steps = steps
        self.indices = pilot_indices(steps, dt, objects)
        self.count = 0
        self.tolerance = 1e-10
        self.device_sample = None
        self.method = policy.indicator
        if self.method == "auto":
            self.method = "gradient" if op.yee else "divergence"
        # Auxiliary guide cells and any physical cell entering the PML are excluded.
        active = np.ones(op.physical_count, dtype=bool)
        if pml is not None:
            active[pml.elements] = False
        self.ids = np.flatnonzero(active)
        self.accumulated = np.zeros(len(self.ids))
        self.patches = PatchSensor(op, self.ids) if getattr(policy, "hp_refinement", False) else None
        self.hp = getattr(policy, "hp", None)
        if self.hp is not None:
            self.method = "hp"
            self.sensor = Sensor(op, self.ids)
            return
        self.inverse = op.inverse[self.ids].transpose(0, 2, 1)
        self.curved = getattr(op, "curved", None)
        if self.curved is not None:
            rows = self.curved.lookup[self.ids]
            self.mapped = np.flatnonzero(rows >= 0)
            mass = self.curved.mass[rows[self.mapped]]
            self.weights = mass / mass.sum(axis=(1, 2), keepdims=True)
            self.gradient = self.curved.derivative[rows[self.mapped], :, :, 1:]

    def bind(self, backend):
        """Keep the CUDA closure on the live solver, never on the returned pilot."""
        if self.hp is not None or not hasattr(backend, "gpuarray"):
            return self
        from types import SimpleNamespace

        from .cuda_observations import bind_pilot

        accumulate = bind_pilot(backend, self, Z0)

        def sample(fields, index):
            if index in self.indices:
                if self.patches is not None:
                    self.patches.sample(fields)
                accumulate(fields)
                self.count += 1

        return SimpleNamespace(sample=sample)

    def sample(self, fields, index):
        if index not in self.indices:
            return
        if self.patches is not None:
            self.patches.sample(fields)
        if self.hp is not None:
            self.sensor.sample(fields.get() if hasattr(fields, "get") else fields)
            self.count += 1
            return
        if hasattr(fields, "bind_pilot"):
            if self.device_sample is None:
                self.device_sums, self.device_sample = fields.bind_pilot(self, Z0)
            self.device_sample(fields)
            self.count += 1
            return
        # A P1 simplex has the four vertices as its nodal ordering.
        values = fields[: self.op.physical_count]
        if hasattr(values, "get"):
            values = values.get()
        values = values[self.ids]
        self.tolerance = max(self.tolerance, 8 * np.finfo(values.dtype).eps)
        delta = values[:, 1:] - values[:, :1]
        delta[..., 3:] *= Z0
        if self.method == "divergence":
            indicator = np.trace(self.inverse @ delta[..., 3:], axis1=1, axis2=2) ** 2
        else:
            indicator = ((self.inverse @ delta) ** 2).sum(axis=(1, 2))
        if self.curved is not None and len(self.mapped):
            # Use the physical mean square of the projected derivative on
            # mapped elements. Its value varies even for P1 reference fields.
            grad = self.gradient @ delta[self.mapped, None]
            if self.method == "divergence":
                signal = np.trace(grad[..., 3:], axis1=1, axis2=3)[..., None]
            else:
                signal = grad.swapaxes(1, 2).reshape(len(self.mapped), 4, -1)
            indicator[self.mapped] = (signal * (self.weights @ signal)).sum(axis=(1, 2))
        self.accumulated += indicator
        self.count += 1

    def marks(self, fraction, *, goal_op=None):
        if self.hp is not None:
            self.indicators = self.sensor.finish()
            ranks = self.indicators.h_marks(
                self.hp.smoothness_threshold, fraction, policy=self.hp, goal_op=goal_op
            )
            return self.ids[ranks], self.indicators.mark_scores[ranks]
        tolerance = self.tolerance
        if self.device_sample is not None:
            self.accumulated[:] = self.device_sums.get()
            # A uniform physical gradient on unequal elements incurs rounding
            # in the uploaded inverse Jacobians and in the device reduction.
            tolerance = max(tolerance, 8 * np.finfo(self.device_sums.dtype).eps)
        score = np.sqrt(self.accumulated / max(self.count, 1))
        selected = localized_marks(score, fraction, tolerance)
        return self.ids[selected], score[selected]


def _pec_triangles(mesh, spec):
    names = [spec.boundaries.get(str(name), name) == "pec" for name in mesh["tri_names"]]
    ids = np.flatnonzero(np.asarray(names, dtype=bool)[mesh["tri_group"]])
    # Exclude native outer termination faces, including enclosing PEC boxes.
    if "termination_faces" in mesh:
        outer = set(map(tuple, np.sort(mesh["termination_faces"], axis=1)))
        keys = np.sort(mesh["tri"][ids], axis=1)
        ids = ids[[tuple(f) not in outer for f in keys]]
    if "tri10" in mesh:
        return mesh["tri10"][ids][:, [0, 6, 9, 1, 3, 7, 8, 5, 2, 4]]
    if "tri6" in mesh:
        # Three corners, then the nodes on edges 01, 12 and 20.
        return mesh["tri6"][ids][:, [0, 3, 5, 1, 4, 2]]
    return mesh["tri"][ids]


def _centers(op, ids):
    return map_points(op, ids, np.full((1, 4), 0.25))[:, 0]


def edge_samples(vertices, faces, centers, reach, size, *, projected=None):
    """Project nearby marks onto open PEC edges, excluding shared diagonals."""
    edges = np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    edges, first, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    segments = vertices[edges[counts == 1]]
    if not len(segments):
        return None
    start, end = segments.transpose(1, 0, 2)
    deviation = np.zeros(len(segments))
    if faces.shape[1] > 3:
        # Keep the local edge orientation for the two cubic interior nodes.
        degree = 2 if faces.shape[1] == 6 else 3
        ordered = np.vstack(
            [
                faces[:, [i, *range(3 + i * (degree - 1), 3 + (i + 1) * (degree - 1)), (i + 1) % 3]]
                for i in range(3)
            ]
        )
        nodes = vertices[ordered[first[counts == 1]]]
        basis = Simplex(degree, 1)
        control = basis.coeff @ (nodes - nodes[:, :1])
        velocity = degree * np.diff(control, axis=1)
        speed = np.linalg.norm(velocity, axis=2).max(axis=1)
        # For an interval of width 1/q the chord error is at most
        # max |X''| / (8 q^2). Keep marks close to a bow between nodes.
        acceleration = (degree - 1) * np.diff(velocity, axis=1)
        error = np.linalg.norm(acceleration, axis=2).max(axis=1) / (8 * degree**2)
        deviation = np.repeat(error, degree)
        # Use the short chords to locate marks, then sample the complete arc.
        start = nodes[:, :-1].reshape(-1, 3)
        end = nodes[:, 1:].reshape(-1, 3)
    direction = end - start
    lengths = np.linalg.norm(direction, axis=1)
    midpoints = cKDTree((start + end) / 2)
    radius = (lengths / 2 + deviation).max()
    selected = set()
    for row, (point, limit) in enumerate(zip(centers, reach)):
        ids = midpoints.query_ball_point(point, limit + radius)
        if not ids:
            continue
        offset = point - start[ids]
        t = (offset * direction[ids]).sum(axis=1) / lengths[ids] ** 2
        d = np.linalg.norm(offset - np.clip(t, 0, 1)[:, None] * direction[ids], axis=1)
        d[d - deviation[ids] > limit] = np.inf
        nearest = d.argmin()
        if np.isfinite(d[nearest]):
            selected.add(ids[nearest])
            if projected is not None:
                projected[row] = True
    if not selected:
        return np.empty((0, 3))
    if faces.shape[1] > 3:
        samples = []
        for i in sorted({j // degree for j in selected}):
            t = np.linspace(0, 1, 1 + max(degree, int(np.ceil(speed[i] / size))))
            samples.append(basis.basis(np.column_stack((1 - t, t))) @ nodes[i])
        return np.vstack(samples)
    return np.vstack(
        [
            np.linspace(start[i], end[i], 1 + int(np.ceil(lengths[i] / size)))
            for i in sorted(selected)
        ]
    )


def local_targets(policy, spec, base, pilot, ids, number, *, report=None):
    """Apply a local reduction relative to the requested physical size limits."""
    mesh = pilot.op.mesh
    cells = control_points(pilot.op, ids)
    centers = _centers(pilot.op, ids)
    sizes = json.loads(str(base.mesh["mesh_sizing"]))
    wall = min(
        sizes["materials"][name]["bulk_target_m"] for name in np.unique(pilot.op.volume_names[ids])
    )
    wall *= sizes["interface_factor"]
    wall = min(wall, sizes.get("max_size", np.inf), sizes.get("boundary_size", np.inf))
    size = policy.target_size or (0.4 if not pilot.op.yee else 0.6) * wall * 0.8**number
    size = max(size, sizes.get("min_size", 0.0))
    kind = "volume"
    if policy.indicator == "auto":
        faces = _pec_triangles(mesh, spec)
        if len(faces):
            reach = np.linalg.norm(np.ptp(cells, axis=1), axis=1)
            projected = np.zeros(len(centers), dtype=bool)
            points = edge_samples(
                mesh["vertices"], faces, centers, reach, size, projected=projected
            )
            if points is not None:
                centers = points
                kind = "pec_edges"
            else:
                # A closed conductor benefits from resolving its curved surface.
                # Sample the requested surface inside each marked pilot footprint.
                # Coarse chord midpoints can lie well inside a curved conductor.
                triangles = base.mesh["vertices"][_pec_triangles(base.mesh, spec)]
                if triangles.shape[1] == 10:
                    centroid = triangles[:, -1]
                elif triangles.shape[1] == 6:
                    centroid = (-triangles[:, :3].sum(1) + 4 * triangles[:, 3:].sum(1)) / 9
                else:
                    centroid = triangles.mean(axis=1)
                tree = cKDTree(centroid)
                patches = tree.query_ball_point(centers, reach)
                nearby = {i for group in patches for i in group}
                if nearby:
                    projected[:] = [bool(group) for group in patches]
                    patch = triangles[sorted(nearby)]
                    centers = np.vstack(
                        (np.unique(patch.reshape(-1, 3), axis=0), centroid[sorted(nearby)])
                    )
                    kind = "pec_surface"
            if report is not None and kind != "volume":
                report["unprojected_marks"] = int((~projected).sum())
    return kind, np.column_stack((centers, np.full(len(centers), size)))


def cost(mesh_plan):
    """Compare base and candidate work per second of simulated time.

    Cost-based hp uses the same arithmetic and step model for degree
    selection and remeshing. Otherwise count storage-width weighted
    updates, including the parent nodes of expanded kernels. These
    estimates exclude projection, history and mesh generation overhead.
    """
    strides = mesh_plan.strides
    op = mesh_plan.op
    hp = getattr(op, "hp", None)
    if getattr(hp, "selection", None) is not None:
        return hp.selection.get("scheduled_work", hp.selection["predicted_work"])
    if strides is not None and getattr(hp, "points", None):
        from .point_sources import point_elements

        # Binding sources normally happens after candidate admission. Price
        # the first shot on the same fine tiers as the production update.
        strides = strides.copy()
        strides[point_elements(op, hp.points)] = 1
    if hp is not None and hp.storage == "compact":
        weights = np.diff(hp.offsets) / op.n
        updates = weights.sum() if strides is None else (weights / strides).sum()
    else:
        updates = op.k if strides is None else (1.0 / strides).sum()
    return float(updates / mesh_plan.dt)


def prepare_candidate(prepare, proposed, indicators, report, hp_policy):
    """Reject an infeasible h proposal while preserving the last admissible mesh.

    The base mesh and the final allocation are prepared outside this guard.
    Their budget errors and all other input or simulation errors still propagate.
    """
    from .hp_allocate import InfeasibleWorkBudget

    try:
        return prepare(proposed) if indicators is None else prepare(proposed, pilot=indicators)
    except InfeasibleWorkBudget as exc:
        report.update(reason="candidate hp work budget exceeded", hp_budget_error=str(exc))
        if hp_policy is not None and hp_policy.max_work_ratio is not None:
            report["hp_max_work_ratio"] = hp_policy.max_work_ratio
        return None


class Refinement:
    """Track one mesh budget and its accepted targets across shared pilot passes."""

    def __init__(self, policy, spec, base, prepare, *, host=None):
        self.host = host
        self.policy, self.spec = policy, spec
        self.base = self.selected = base
        self.prepare = prepare
        self.targets = self.indicators = self.samples = None
        self.initial_cost = cost(base)
        self.reports = []
        self.start = perf_counter()

    def _mesh_hash(self, geometry):
        op = geometry.op
        return op.mesh_hash if self.spec.mode is None else op.mesh.mesh_hash

    def _mark(self, pilot, report):
        number = len(self.reports) - 1
        if self.spec.mode is not None:
            points, sizes = pilot.targets(self.base.op, number)
            report.update(
                pilot_triangles=pilot.op.k,
                pilot_mesh_sha256=pilot.op.mesh.mesh_hash,
                marked_centers=pilot.centers[pilot.marked],
                scores=pilot.scores[pilot.marked],
                targets=np.column_stack((points, sizes)),
            )
        else:
            ids, scores = pilot.marks(self.policy.fraction, goal_op=self.base.op)
            report.update(
                pilot_tetrahedra=pilot.op.k,
                pilot_dt=pilot.dt,
                pilot_steps=pilot.steps,
                pilot_mesh_sha256=pilot.op.mesh_hash,
                eligible=len(pilot.ids),
                marked_centers=_centers(pilot.op, ids),
                scores=scores,
            )
        if getattr(pilot, "patches", None) is not None:
            self.samples = pilot.patches.finish()
            report["hp_illuminated"] = int(self.samples.lit.sum())
            report["hp_smoothness"] = self.samples.roughness
            report["hp_centers"] = self.samples.centers
            if getattr(pilot, "patch_indices", None) is not None:
                report["hp_sample_steps"] = np.asarray(sorted(pilot.patch_indices), dtype=int)
        if getattr(self.policy, "hp", None) is not None:
            self.indicators = pilot.indicators
            report.update(**self.indicators.report(), hp_pilot_degree=pilot.op.ref.order)
            if not self.policy.remesh:
                report["reason"] = "hp field selection on fixed mesh"
                return None
        if not len(report["scores"]):
            report["reason"] = "no localized signal"
            return None
        if self.spec.mode is not None:
            if self.targets is None:
                return points, sizes
            return np.vstack((self.targets[0], points)), np.r_[self.targets[1], sizes]
        kind, added = local_targets(
            self.policy, self.spec, self.base, pilot, ids, number, report=report
        )
        report.update(projection=kind, targets=added)
        if not len(added):
            report["reason"] = "no nearby PEC edge"
            return None
        return added if self.targets is None else np.vstack((self.targets, added))

    def unavailable(self, exc):
        """Keep the last accepted mesh if a coarse pilot could not be run."""
        if self.spec.hp_refinement is not None:
            raise exc
        self.samples = None
        self.reports.append(
            {
                "accepted": False,
                "pilot_preset": self.policy.pilot_preset,
                "reason": f"refinement unavailable: {exc}",
            }
        )

    def advance(self, pilot, seconds):
        """Consume one pilot and return whether this region needs another pass."""
        # A new pass may have different targets and fail before producing
        # samples. Never use the preceding pilot for this pass's hp search.
        self.samples = None
        report = {
            "accepted": False,
            "pilot_preset": self.policy.pilot_preset,
            "pilot_seconds": seconds,
            "samples": pilot.count,
            "indicator": pilot.method,
        }
        if getattr(pilot, "indices", None) is not None:
            report["sample_steps"] = np.asarray(sorted(pilot.indices), dtype=int)
        self.reports.append(report)
        try:
            report.update(getattr(pilot, "cache_report", {}))
            proposed = self._mark(pilot, report)
            del pilot
            if proposed is None:
                return False
            candidate = prepare_candidate(
                self.prepare, proposed, self.indicators, report, self.spec.hp_refinement
            )
            if candidate is None:
                return False
            work = cost(candidate) / self.initial_cost
            count = "candidate_tetrahedra" if self.spec.mode is None else "candidate_triangles"
            report[count] = candidate.op.k
            report.update(
                candidate_dt=candidate.dt,
                work_ratio=work,
                candidate_mesh_sha256=self._mesh_hash(candidate),
            )
            if self._mesh_hash(candidate) == self._mesh_hash(self.selected):
                report["reason"] = "unchanged mesh"
                return False
            if (
                max(work, self.base.dt / candidate.dt, candidate.op.k / self.base.op.k)
                > self.policy.max_work_ratio
            ):
                report["reason"] = "work budget exceeded"
                return False
            report.update(accepted=True, reason="accepted")
            self.targets = proposed
            self.selected = candidate
            return len(self.reports) < self.policy.max_passes
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            if self.spec.hp_refinement is not None:
                raise
            # A coarse pilot can underresolve an aperture. The requested mesh
            # was successfully built already.
            report["reason"] = f"refinement unavailable: {exc}"
            return False

    def _prepare_joint(self, trial, report, prefix):
        """Retry a wavelength failure once, with the original pilot and clock."""
        try:
            return self.prepare(trial.targets, pilot=trial)
        except WavelengthLimit as exc:
            report[prefix + "_wavelength_violations"] = len(exc.centers)
            if not self.policy.hp_refinement.retry_wavelength:
                raise
            retry = exc.repair(trial)
            if retry is None:
                raise
        # Release the failed operator and its traceback before remeshing.
        report[prefix + "_reduced_targets"] = int(
            np.count_nonzero(retry.targets.factors < trial.targets.factors)
        )
        return self.prepare(retry.targets, pilot=retry)

    def _joint_trial(self, report):
        """Keep the complete ordinary plan alive until the hp trial passes."""
        reference = self.selected
        clock = Clock.capture(reference)
        report.update(
            hp_accepted=False, hp_reference_sync_dt=clock.sync,
            hp_reference_fine_dt=clock.dt, hp_reference_mesh_sha256=self._mesh_hash(reference),
            hp_reference_elements=reference.op.k, hp_nominal_order=reference.op.spec.order,
        )
        if self.samples is None:
            report["hp_reason"] = "pilot unavailable"
            return
        from .hp_timing import choose

        candidates = self._candidates(reference, clock, report)
        winner = choose(
            reference, candidates, self.policy.hp_refinement.calibration, self.host, report
        )
        if winner is None:
            return
        ratio, order, self.selected = winner
        report.update(
            hp_accepted=True, hp_reason="accepted", hp_work_ratio=ratio,
            hp_order_ceiling=order, hp_candidate_elements=self.selected.op.k,
            hp_candidate_mesh_sha256=self._mesh_hash(self.selected),
        )

    def _proposals(self, reference, objects, report):
        """Screen geometry and point support before assembling the first trial."""
        from gprMax import config

        from .point_sources import stepped_objects

        sim = config.sim_config
        sites = objects
        if sim is not None and sim.geometry_fixed:
            # The first shot already includes the restart offset. Protect
            # the entire scan, but price only the current shot's loads.
            sites = stepped_objects(objects, self.spec.mode, 0, count=sim.model_end - sim.model_start)
        report["hp_reason"] = "no eligible coarsening patch"
        try:
            yield from proposals(
                reference, self.samples, self.policy.hp_refinement, self.targets, report, sites
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            report["hp_reason"] = f"hp refinement unavailable: {exc}"

    def _candidates(self, reference, clock, report):
        """Stream distinct feasible meshes in increasing order of the ceiling."""
        from .point_sources import coupled_objects

        objects = (
            getattr(reference, "objects", ())
            if self.host is None
            else coupled_objects(self.host, self.spec.mode)
        )
        baseline = None
        previous = None
        previous_strides = None
        seen = set()
        for trial in self._proposals(reference, objects, report):
            prefix = f"hp_p{trial.spec.order}"
            trial.previous = previous
            trial.previous_strides = previous_strides
            try:
                candidate = self._prepare_joint(trial, report, prefix)
                if baseline is None:
                    baseline = hp_work(reference, objects=objects)
                ratio = hp_work(candidate, objects=objects) / baseline
                report[prefix + "_work_ratio"] = ratio
                report[prefix + "_elements"] = candidate.op.k
                hp = candidate.op.hp
                report[prefix + "_order_counts"] = np.bincount(
                    hp.orders, minlength=trial.spec.order + 1
                )[1:]
                promoted = int(np.count_nonzero((hp.orders > trial.nominal) & ~hp.protected))
                report[prefix + "_promoted_cells"] = promoted
                if self.policy.hp_refinement.save_trial_meshes:
                    # Retain just the corner coordinates and field degrees.
                    # A trial can be discarded before backend calibration.
                    report[prefix + "_corners"] = candidate.op.xyz.copy()
                    report[prefix + "_orders"] = hp.orders.copy()
                # A higher ceiling can reproduce the same degree map and
                # schedule. Keep signatures, not all the assembled operators.
                signature = (
                    self._mesh_hash(candidate), hp.orders.tobytes(),
                    None if candidate.strides is None else candidate.strides.tobytes(),
                )
                if Clock.capture(candidate) != clock:
                    reason = "reference clock changed"
                elif candidate.op.k >= reference.op.k or not 0 < ratio < np.inf:
                    reason = "no predicted saving"
                elif not promoted:
                    reason = "no unprotected higher-order cells"
                elif signature in seen:
                    reason = "duplicate mesh and orders"
                else:
                    reason = "feasible"
                    seen.add(signature)
                    previous = candidate.op
                    previous_strides = candidate.strides
                    report[prefix + "_replacement_ratio"] = reference.op.k / candidate.op.k
                    yield ratio, trial.spec.order, candidate
                del candidate, hp
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
            report[prefix + "_reason"] = reason
            report["hp_reason"] = reason

    def finish(self, region_id):
        """Apply field orders even if the last mesh proposal exceeded its budget."""
        if self.indicators is not None and not self.reports[-1]["accepted"]:
            self.selected = self.prepare(self.targets, pilot=self.indicators)
        if getattr(self.policy, "hp_refinement", False):
            self._joint_trial(self.reports[-1])
        summary = {
            "base_dt": self.base.dt,
            "base_mesh_sha256": self._mesh_hash(self.base),
            "elapsed_seconds": perf_counter() - self.start,
            "max_work_ratio": self.policy.max_work_ratio,
            "passes": self.reports,
        }
        if self.spec.mode is None:
            summary["base_tetrahedra"] = self.base.op.k
            self.selected.mesh["refinement"] = summary
        else:
            summary["base_triangles"] = self.base.op.k
            self.selected.refinement = summary
        label = "DGTD" if region_id is None else f"DGTD {region_id!r}"
        for index, report in enumerate(self.reports, 1):
            log = (
                logger.info
                if report["accepted"] or not getattr(self.policy, "remesh", True)
                else logger.warning
            )
            log("%s mesh refinement pass %d: %s", label, index, report["reason"])
            if "hp_reason" in report:
                logger.info("%s joint hp refinement: %s", label, report["hp_reason"])
        return self.selected


def refine_together(plans, simulate):
    """Run a single pilot per pass, retaining the accepted targets of finished regions."""
    active = dict(plans)
    selected = {}
    while active:
        start = perf_counter()
        try:
            pilots = simulate(active)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            for key, plan in active.items():
                plan.unavailable(exc)
                selected[key] = plan.finish(key)
            break
        seconds = perf_counter() - start
        for key, plan in list(active.items()):
            if not plan.advance(pilots.pop(key), seconds):
                selected[key] = plan.finish(key)
                del active[key]
    return selected


def refine(policy, spec, base, simulate, prepare):
    """Run one independent mesh selection from zero on every pass."""
    plan = Refinement(policy, spec, base, prepare)
    return refine_together({None: plan}, lambda _: {None: simulate(plan.targets)})[None]


def write_report(group, summary):
    root = group.create_group("mesh_refinement")
    root.attrs.update({k: v for k, v in summary.items() if k != "passes"})
    for number, report in enumerate(summary["passes"], 1):
        step = root.create_group(f"pass_{number}")
        for key, value in report.items():
            if isinstance(value, np.ndarray):
                data = step.create_dataset(key, data=value)
                if key in ("marked_centers", "targets", "hp_centers") or key.endswith("_corners"):
                    data.attrs["units"] = "m"
            else:
                step.attrs[key] = value
