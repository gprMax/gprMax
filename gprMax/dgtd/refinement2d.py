"""Pilot indicators and budgeted, conforming local remeshing of DG triangles."""

import logging
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .hp_selection import Sensor
from .refinement import cost, prepare_candidate

logger = logging.getLogger(__name__)


class Pilot2D:
    """Track peak variation or hp indicators outside PML and auxiliary guides."""

    def __init__(self, op, policy, *, steps=None):
        self.op, self.policy = op, policy
        self.count = 0
        self.scores = np.zeros(op.k)
        self.device_sample = None
        self.eligible = ~op.pml_nodes.any(axis=1)
        self.eligible[getattr(op, "physical_count", op.k) :] = False
        self.method = policy.indicator
        if self.method == "auto":
            self.method = "gradient"
        self.centers = op.xyz.mean(axis=1)
        self.hp = getattr(policy, "hp", None)
        if self.hp is not None:
            self.method = "hp"
            self.sensor = Sensor(op, np.flatnonzero(self.eligible))
            self.index = -1
            self.indices = (
                None
                if steps is None
                else set(np.rint(np.linspace(0, steps - 1, min(steps, 33))).astype(int))
            )
            return
        self.length = np.sqrt(op.mass.sum(axis=(1, 2)))
        self.transform = np.linalg.inv(op.xyz[:, 1:] - op.xyz[:, :1])

    def bind_device(self, state):
        """Keep peak scores on the Metal queue alongside the P1 nodal fields."""
        if self.hp is not None:
            return False
        if not hasattr(state, "bind_pilot"):
            return False
        from .metal_observations import planar_pilot_indicator

        self.device_scores, self.device_sample = planar_pilot_indicator(state, self)
        return True

    def needs_fields(self, index):
        """The hp pilot needs at most 33 full-field transfers from an accelerator."""
        return self.hp is None or self.indices is None or index in self.indices

    def sample(self, state):
        """Use physical gradients of energy-scaled components for mesh marking."""
        if self.hp is not None:
            self.index += 1
            if self.needs_fields(self.index):
                self.sensor.sample(state)
                self.count += 1
            return
        if self.device_sample is not None:
            self.device_sample()
            self.count += 1
            return
        op = self.op
        fields = state.reshape(op.k, op.n, 3) / np.sqrt(op.inverse_mass[:, None])
        gradient = self.transform @ (fields[:, 1:] - fields[:, :1])
        if self.method == "divergence":
            i, j = op.vector
            indicator = abs(gradient[:, 0, i] + gradient[:, 1, j])
        else:
            indicator = np.linalg.norm(gradient, axis=(1, 2))
        self.scores = np.maximum(self.scores, self.length * indicator)
        self.count += 1

    def targets(self, base, number=0):
        if self.device_sample is not None:
            self.scores[:] = self.device_scores.get()
        if self.hp is not None:
            self.indicators = self.sensor.finish()
            ids = self.indicators.h_marks(
                self.hp.smoothness_threshold, self.policy.fraction, policy=self.hp, goal_op=base
            )
            self.marked = self.sensor.ids[ids]
            self.scores[self.sensor.ids] = self.indicators.mark_scores
            self.centers[self.sensor.ids] = self.indicators.centers
        else:
            scores = np.where(self.eligible, self.scores, 0)
            if not np.isfinite(scores).all():
                raise FloatingPointError("Nonfinite 2D pilot")
            count = int(np.ceil(self.policy.fraction * self.eligible.sum()))
            ids = np.argsort(-scores, kind="stable")[:count]
            self.marked = ids[scores[ids] > 0]
        points = self.centers[self.marked].copy()
        # Anchor near-wall marks on the shared physical curve instead of
        # chasing a changing element centroid on successive pilot meshes.
        for row, cell in enumerate(self.marked):
            for face in range(3):
                if self.op.walls.get((cell, face)) not in (None, "yee"):
                    points[row] = self.op.uv[cell, self.op.ref.faces[face]].mean(axis=0)
                    break
        local = cKDTree(base.xyz.mean(axis=1)).query(points)[1]
        sizes = 0.7 * np.sqrt(2 * base.mass[local].sum(axis=(1, 2))) / 1.25**number
        if self.policy.target_size is not None:
            sizes.fill(self.policy.target_size)
        return points, sizes


def refine2d(policy, base, simulate, prepare):
    """Run pilots from zero and keep the last mesh within the requested work budget."""
    start = perf_counter()
    selected, targets = base, None
    reports = []
    indicators = None
    for number in range(policy.max_passes):
        report = dict(accepted=False, pilot_preset=policy.pilot_preset)
        reports.append(report)
        try:
            pilot_start = perf_counter()
            pilot = simulate(targets)
            report["pilot_seconds"] = perf_counter() - pilot_start
            report.update(getattr(pilot, "cache_report", {}))
            points, sizes = pilot.targets(base.op, number)
            report.update(
                pilot_triangles=pilot.op.k,
                pilot_mesh_sha256=pilot.op.mesh.mesh_hash,
                samples=pilot.count,
                indicator=pilot.method,
                marked_centers=pilot.centers[pilot.marked],
                scores=pilot.scores[pilot.marked],
                targets=np.column_stack((points, sizes)),
            )
            if getattr(policy, "hp", None) is not None:
                indicators = pilot.indicators
                report.update(**indicators.report(), hp_pilot_degree=pilot.op.ref.order)
                if not policy.remesh:
                    report["reason"] = "hp field selection on fixed mesh"
                    break
            if not len(points):
                report["reason"] = "no localized signal"
                break
            proposed = (
                (points, sizes)
                if targets is None
                else (np.vstack((targets[0], points)), np.r_[targets[1], sizes])
            )
            del pilot
            candidate = prepare_candidate(
                prepare, proposed, indicators, report, getattr(base.op.spec, "hp_refinement", None)
            )
            if candidate is None:
                break
            work = cost(candidate) / cost(base)
            report.update(
                candidate_triangles=candidate.op.k,
                candidate_dt=candidate.dt,
                work_ratio=work,
                candidate_mesh_sha256=candidate.op.mesh.mesh_hash,
            )
            if candidate.op.mesh.mesh_hash == selected.op.mesh.mesh_hash:
                report["reason"] = "unchanged mesh"
                break
            if (
                max(work, base.dt / candidate.dt, candidate.op.k / base.op.k)
                > policy.max_work_ratio
            ):
                report["reason"] = "work budget exceeded"
                break
            report.update(accepted=True, reason="accepted")
            targets = proposed
            selected = candidate
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            if getattr(base.op.spec, "hp_refinement", None) is not None:
                raise
            report["reason"] = f"refinement unavailable: {exc}"
            break
    if indicators is not None and not reports[-1]["accepted"]:
        selected = prepare(targets, pilot=indicators)
    selected.refinement = dict(
        base_triangles=base.op.k,
        base_dt=base.dt,
        base_mesh_sha256=base.op.mesh.mesh_hash,
        elapsed_seconds=perf_counter() - start,
        max_work_ratio=policy.max_work_ratio,
        passes=reports,
    )
    for i, report in enumerate(reports, 1):
        log = (
            logger.info
            if report["accepted"] or not getattr(policy, "remesh", True)
            else logger.warning
        )
        log("2D DGTD mesh refinement pass %d %s", i, report["reason"])
    return selected
