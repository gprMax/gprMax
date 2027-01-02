"""Pilot indicators and budgeted, conforming local remeshing of DG triangles."""

import numpy as np
from scipy.spatial import cKDTree

from .hp_mesh import PatchSensor
from .hp_selection import Sensor
from .refinement import localized_marks, pilot_indices, refine


class Pilot2D:
    """Track peak variation or hp indicators outside PML and auxiliary guides."""

    def __init__(self, op, policy, *, steps=None, dt=None, objects=()):
        self.op, self.policy = op, policy
        self.steps = steps
        self.count = 0
        self.tolerance = 1e-10
        self.scores = np.zeros(op.k)
        self.device_sample = None
        self.eligible = ~op.pml_nodes.any(axis=1)
        self.eligible[getattr(op, "physical_count", op.k) :] = False
        self.method = policy.indicator
        if self.method == "auto":
            self.method = "gradient"
        self.centers = op.xyz.mean(axis=1)
        self.patches = None
        if getattr(policy, "hp_refinement", False):
            self.patches = PatchSensor(op, np.flatnonzero(self.eligible))
            self.patch_indices = None if steps is None else pilot_indices(steps, dt, objects)
            self.patch_index = -1
        self.hp = getattr(policy, "hp", None)
        if self.hp is not None:
            self.method = "hp"
            self.sensor = Sensor(op, np.flatnonzero(self.eligible))
            self.index = -1
            self.indices = None if steps is None else pilot_indices(steps, dt, objects)
            return
        self.length = np.sqrt(op.mass.sum(axis=(1, 2)))
        self.divergence_weights = None
        if getattr(op, "geometry_order", 1) > 1:
            from .geometry import quadrature

            bary, weights = quadrature(2, 2 * (op.geometry_order + 1))
            _, jac = op.map(bary)
            inverse = np.linalg.inv(jac)
            weights = weights * np.linalg.det(jac)
            weights /= weights.sum(axis=1, keepdims=True)
            if self.method == "gradient":
                # The P1 reference gradient is constant. Factor its integrated
                # metric once so the same two-row transform works on devices.
                metric = np.einsum("kqij,kqih,kq->kjh", inverse, inverse, weights)
                self.transform = np.ascontiguousarray(np.linalg.cholesky(metric).swapaxes(1, 2))
            else:
                self.transform = inverse
                self.divergence_weights = weights
            self.centers = op.map(np.full((1, 3), 1 / 3))[0][:, 0]
        else:
            self.transform = np.linalg.inv(op.xyz[:, 1:] - op.xyz[:, :1])

    def bind_device(self, state, backend=None):
        """Accumulate peak scores alongside the P1 nodal fields."""
        if self.hp is not None or self.divergence_weights is not None:
            return False
        if self.patches is not None:
            self.patch_state = state
        if hasattr(state, "dtype"):
            self.tolerance = max(self.tolerance, 8 * np.finfo(state.dtype).eps)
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
        if self.patches is not None:
            self.patch_index += 1
            if self.patch_indices is None or self.patch_index in self.patch_indices:
                field = state if state is not None else self.patch_state
                self.patches.sample(field)
            if self.patch_index + 1 == self.steps:
                self.patch_state = None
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
        self.tolerance = max(self.tolerance, 8 * np.finfo(state.dtype).eps)
        fields = state.reshape(op.k, op.n, 3) / np.sqrt(op.inverse_mass[:, None])
        delta = fields[:, 1:] - fields[:, :1]
        if self.method == "divergence":
            i, j = op.vector
            weights = self.divergence_weights
            gradient = self.transform @ (delta if weights is None else delta[:, None])
            indicator = abs(gradient[..., 0, i] + gradient[..., 1, j])
            if weights is not None:
                indicator = np.sqrt((weights * indicator**2).sum(axis=1))
        else:
            indicator = np.linalg.norm(self.transform @ delta, axis=(1, 2))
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
            eligible = np.flatnonzero(self.eligible)
            selected = localized_marks(self.scores[eligible], self.policy.fraction, self.tolerance)
            self.marked = eligible[selected]
        points = self.centers[self.marked].copy()
        # Anchor near-wall marks on the shared physical curve instead of
        # chasing a changing element centroid on successive pilot meshes.
        for row, cell in enumerate(self.marked):
            for face in range(3):
                if self.op.walls.get((cell, face)) not in (None, "yee"):
                    if self.op.geometry_order > 1:
                        bary = np.full((1, 3), 0.5)
                        bary[0, face] = 0
                        points[row] = self.op.map(bary, cells=[cell])[0][0, 0]
                    else:
                        points[row] = self.op.uv[cell, self.op.ref.faces[face]].mean(axis=0)
                    break
        centers = base.xyz.mean(axis=1)
        if getattr(base, "geometry_order", 1) > 1:
            centers = base.map(np.full((1, 3), 1 / 3))[0][:, 0]
        local = cKDTree(centers).query(points)[1]
        sizes = 0.7 * np.sqrt(2 * base.mass[local].sum(axis=(1, 2))) / 1.25**number
        if self.policy.target_size is not None:
            sizes.fill(self.policy.target_size)
        return points, sizes


def refine2d(policy, base, simulate, prepare):
    """Run pilots from zero and keep the last mesh within the requested work budget."""
    return refine(policy, base.op.spec, base, simulate, prepare)
