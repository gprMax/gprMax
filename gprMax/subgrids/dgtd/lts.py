"""Two-rate Adams–Bashforth integration for the linear DG–Yee Maxwell operator."""

import math
from functools import partial

import numpy as np


class ABSchedule:
    """Synchronize both tiers at each Yee half step, including the interface edges."""

    def __init__(self, op, half_step, edge_limit, local):
        limit = min(op.dt_limit, edge_limit)
        self.steps = 1 if half_step <= limit else 2 * math.ceil(half_step / (2 * limit))
        self.dt = half_step / self.steps
        slow = np.zeros(op.k, dtype=bool)
        if local and self.steps > 1:
            slow = op.dt_limits >= 2 * self.dt
        boundary = np.asarray([k for k, _ in op.yee], dtype=np.int32)
        self.edges_slow = bool(
            local and self.steps > 1 and edge_limit >= 2 * self.dt and np.all(slow[boundary])
        )
        slow[boundary] = self.edges_slow
        self.strides = np.where(slow, 2, 1).astype(np.uint8)


def _components(nodes, width):
    return (nodes[:, None] * width + np.arange(width, dtype=np.int32)).ravel()


class ABStartup:
    """Collect two prior field samples at each tier's own spacing using RK4."""

    def __init__(self, plan):
        self.dt = plan.dt
        self.steps = plan.steps
        self.startup_ticks_done = 0
        self.has_slow = bool(np.any(plan.strides == 2))
        self.startup_ticks = 4 if self.has_slow else 2
        self.save_history = {}

    def restart(self):
        # A split exterior kick changes the edge state discontinuously. Seed both
        # tiers from the homogeneous DG evolution on this side of that kick.
        self.startup_ticks_done = 0

    def startup(self, rk_tick):
        remaining = self.steps
        while remaining and self.startup_ticks_done < self.startup_ticks:
            for stride, save in self.save_history.items():
                if self.startup_ticks_done % stride == 0:
                    save()
            rk_tick()
            self.startup_ticks_done += 1
            remaining -= 1
        return remaining


class ABStepper(ABStartup):
    """Batch operations on resident buffers. Only shared face traces cross time tiers."""

    def __init__(self, backend, op, link, plan, state, rhs, trace, flux, forcing, wall_storage):
        super().__init__(plan)
        self.mean, past1, past2 = (backend.zeros(state.size) for _ in range(3))
        nodes, plus, geometry, medium, wall, diff, lift, inv = map(
            backend.buffer,
            (
                op.ref.faces,
                op.plus,
                op.faces,
                op.medium,
                op.wall,
                op.ref.derivative,
                op.ref.lift,
                op.inverse,
            ),
        )
        bind = backend.ab_kernel

        def predictor(indices):
            return bind("ab_mean", indices.size, "PPPPPi", indices, state, past1, past2, self.mean)

        self.groups = {}
        for stride in (1, 2):
            group = np.flatnonzero(plan.strides == stride).astype(np.int32)
            if not group.size:
                continue
            elem = backend.buffer(group)
            owns_edges = (stride == 2) == plan.edges_slow
            indices = _components(group, 6 * op.n)
            if owns_edges:
                indices = np.r_[indices, np.arange(op.size, state.size, dtype=np.int32)]
            dofs = backend.buffer(indices)
            coeff = backend.buffer(op.ab_wall_coefficients(stride * self.dt))
            faces = bind(
                "ab_faces",
                len(group) * 4 * op.nf,
                "ii" + "P" * 15,
                op.n,
                op.nf,
                elem,
                nodes,
                plus,
                geometry,
                medium,
                wall,
                coeff,
                self.mean,
                trace,
                flux,
                *wall_storage,
                state,
                past1,
                past2
            )
            volume = bind(
                "ab_volume",
                len(group) * op.n,
                "ii" + "P" * 8,
                op.n,
                op.nf,
                elem,
                diff,
                lift,
                inv,
                medium,
                self.mean,
                flux,
                rhs,
            )
            actions = [faces, volume]
            if owns_edges and state.size > op.size:
                actions.insert(0, backend.matrix(link.drive, self.mean[op.size :], trace))
                actions.append(backend.matrix(link.feedback, self.mean, rhs[op.size :], forcing))
            advance = bind("ab_advance", len(indices), "PPPPPd", dofs, state, past1, past2, rhs)
            self.groups[stride] = predictor(dofs), actions, advance
            self.save_history[stride] = partial(advance, 0.0)

        # Predict only slow trace nodes needed by fast neighbors. The inverse set is
        # the compact register of fine interval means needed by the slow flux.
        self.slow_trace = self.register = None
        if len(self.groups) == 2:

            def external_nodes(stride):
                neighbors = op.plus[plan.strides == stride].ravel()
                nodes = np.unique(neighbors[neighbors >= 0])
                return _components(nodes[plan.strides[nodes // op.n] != stride], 6)

            slow_ids = external_nodes(1)
            if len(slow_ids):
                self.slow_trace = predictor(backend.buffer(slow_ids))
                fast_ids = external_nodes(2)
                self.register = bind(
                    "ab_register",
                    len(fast_ids),
                    "PPPi",
                    backend.buffer(fast_ids),
                    self.mean,
                    backend.zeros(len(fast_ids)),
                )

    def half_step(self, rk_tick):
        remaining = self.startup(rk_tick)
        if not remaining:
            return
        if not self.has_slow:
            predict, actions, advance = self.groups[1]
            for _ in range(remaining):
                predict(0)
                for action in actions:
                    action()
                advance(self.dt)
            return

        slow_mean, slow_rhs, slow_advance = self.groups[2]
        for _ in range(remaining // 2):
            if 1 in self.groups:
                fast_mean, fast_rhs, fast_advance = self.groups[1]
                for phase in (1, 2):
                    fast_mean(0)
                    if self.slow_trace:
                        self.slow_trace(phase)
                    for action in fast_rhs:
                        action()
                    if self.register:
                        self.register(phase - 1)
                    fast_advance(self.dt)
            # Maxwell's interface flux is linear in both traces. The flux from
            # their interval means is exactly the mean of the two fine fluxes.
            slow_mean(0)
            for action in slow_rhs:
                action()
            slow_advance(2 * self.dt)
