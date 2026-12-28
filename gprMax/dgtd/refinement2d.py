"""Pilot indicators and budgeted, conforming local remeshing of DG triangles."""

import numpy as np
from scipy.spatial import cKDTree

from .hp_selection import Sensor
from .refinement import refine


class Pilot2D:
    """Track peak variation or hp indicators outside PML and auxiliary guides."""

    def __init__(self, op, policy, *, steps=None):
        self.op, self.policy = op, policy
        self.steps = steps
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

    def bind_device(self, state, backend=None):
        """Accumulate peak scores alongside the P1 nodal fields."""
        if self.hp is not None:
            return False
        if hasattr(state, "gpudata"):
            from .cuda2d import bind_pilot

            self.device_scores, self.device_sample = bind_pilot(backend, state, self)
            return True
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
            if self.count == self.steps and hasattr(self.device_scores, "gpudata"):
                # The solver releases its CUDA context before mesh ranking.
                self.device_scores.get(ary=self.scores)
                self.device_scores = self.device_sample = None
                if not np.isfinite(self.scores).all():
                    raise FloatingPointError("Nonfinite 2D pilot")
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
    return refine(policy, base.op.spec, base, simulate, prepare)
