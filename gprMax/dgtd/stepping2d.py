"""Resident RK4 and dyadic multirate Adams–Bashforth for triangular DGTD."""

from functools import partial

import numpy as np

from .backends import OpenMP
from .precision import mixed_ab, mixed_fields, mixed_mode, mixed_rk
from .rk4 import RK_A, RK_B, RK_C


class _Rows:
    """A group of Maxwell and auxiliary equations evaluated at a common rate."""

    def __init__(self, backend, matrix, state, ids=None, stride=1):
        self.ids, self.stride = ids, stride
        m = matrix if ids is None else matrix[ids]
        size = m.shape[0]
        self.rhs = backend.zeros(size)
        self.bias = backend.zeros(size) if isinstance(backend, OpenMP) else None
        self.inject = self.constraint = None
        mixed = isinstance(backend, OpenMP) and state.dtype == np.float32
        if mixed and hasattr(backend, "mixed_rows"):
            self.evaluate = backend.mixed_rows(m, state, self.rhs, self.bias)
        elif mixed or hasattr(backend, "mixed_rows"):
            self.evaluate = backend.matrix(m, state, self.rhs, bias=self.bias)
        elif isinstance(backend, OpenMP):
            if max(m.nnz, *m.shape) > np.iinfo(np.int32).max:
                raise ValueError("DGTD planar operator exceeds 32-bit index range")
            self.evaluate = partial(
                backend.kernels.planar_rhs,
                backend.threads,
                m.indptr,
                m.indices,
                m.data,
                state,
                self.bias,
                self.rhs,
            )
        elif hasattr(backend, "planar_matrix"):
            self.evaluate = backend.planar_matrix(m, state, self.rhs)
        else:
            self.evaluate = backend.matrix(m, state, self.rhs)
        if ids is not None:
            if getattr(state, "dtype", None) == np.float32 and not hasattr(
                backend, "planar_matrix"
            ):
                self.update = mixed_ab(backend, ids, state, self.rhs, stride)
                return
            args = (
                backend.buffer(ids),
                state,
                self.rhs,
                backend.zeros(size),
                backend.zeros(size),
                stride,
            )
            if isinstance(backend, OpenMP):
                self.update = partial(backend.kernels.planar_ab, backend.threads, *args)
            else:
                self.update = backend.ab_kernel("planar_ab", size, "PPPPPiid", *args)
            if hasattr(backend, "planar_matrix"):
                self.start = backend.kernel("planar_start", size, *args[:-1], backend.zeros(size))

    def refresh(self, forcing, time, interval=None, *, ab=False):
        if forcing is not None:
            values = forcing if self.ids is None else forcing[self.ids]
            self.bias[:] = values
        self.evaluate()
        if self.inject is not None:
            self.inject(time, interval, ab=ab)
        if self.constraint is not None:
            self.constraint(time)


class PlanarStepper:
    """Advance the coupled field and auxiliary state on a single backend.

    Each AB tier evaluates synchronized donor states at its own step times.
    The fine updates integrate that tier's quadratic rate polynomial over
    successive subintervals. Their sum is exactly the ordinary AB3 increment.
    """

    def __init__(self, backend, system, sources, plan, *, lines=None, expand_samples=False):
        self.system = system
        self.sources = sources if isinstance(backend, OpenMP) else ()
        mixed = mixed_mode(getattr(system, "op", None))
        self.state = mixed_fields(backend, system.size) if mixed else backend.zeros(system.size)
        self.drive = np.zeros(system.size) if self.sources else None
        self.dt, self.ticks = plan.dt, plan.ticks
        self.tick = 0
        self.tiers = []
        self.terminals = getattr(getattr(plan, "ports", None), "terminals", None)
        if self.terminals:
            if system.space is not None:
                system.space.terminals(self.terminals)
            # Terminals always use the fine clock. The free RHS and the
            # voltage projection have their own resident scalar histories.
            self.rk = _Rows(backend, system.matrix, self.state)
            self.terminals.bind(backend, self.state, self.rk.rhs, self.dt)
        if plan.strides is not None:
            stride = plan.strides[system.owners]
            for step in np.unique(stride):
                ids = np.flatnonzero(stride == step).astype(np.int32)
                self.tiers.append(_Rows(backend, system.matrix, self.state, ids, int(step)))
        # On Metal, run RK startup directly over the disjoint AB tiers. This
        # avoids uploading the entire operator and all its sources a second time.
        if not self.terminals:
            self.rk = None
            if not self.tiers or not hasattr(backend, "planar_matrix"):
                self.rk = _Rows(backend, system.matrix, self.state)
        if self.rk is not None:
            if mixed:
                self.stage = mixed_rk(backend, self.state, self.rk.rhs)
            else:
                self.stage = backend.integrator(self.state, backend.zeros(system.size), self.rk.rhs)
        cuda_loads = None
        if sources and hasattr(backend, "gpuarray"):
            from .cuda2d import IncidentLoads

            cuda_loads = IncidentLoads(
                backend, system.op, sources,
                restriction=system.space.restrict if system.space is not None else None,
            )
        for rows in (*self.tiers, self.rk):
            if rows is None:
                continue
            if self.terminals and self.terminals.hard and rows.stride == 1:
                rows.constraint = self.terminals.bind_stage(backend, rows.rhs, rows.ids)
            if hasattr(backend, "planar_sources"):
                rows.inject = backend.planar_sources(
                    system.op, rows.rhs, sources, lines=lines, ids=rows.ids,
                    restriction=system.space.restrict if system.space is not None else None,
                )
            elif lines and lines.loads:
                rows.inject = lines.bind(
                    backend,
                    system.op,
                    rows.rhs,
                    ids=rows.ids,
                    restriction=system.space.restrict if system.space is not None else None,
                )
            if cuda_loads is not None:
                rows.inject = cuda_loads.bind(rows.rhs, rows.inject, ids=rows.ids)

        # Modal and surface observers use the common interpolation order.
        # Receiver-only runs can project directly from the packed state.
        self.field_state = self.state
        self.expand = None
        if system.space is not None and expand_samples:
            self.field_state = backend.zeros(system.op.size)
            self.expand = backend.matrix(
                system.space.prolong, self.state[: system.field_size], self.field_state
            )

    def fields(self, *, expanded=False):
        op = self.system.op
        if self.expand is not None and not expanded:
            self.expand()
        state = self.field_state
        if self.system.space is not None and self.expand is None:
            state = state[: self.system.field_size]
            state = self.system.space.prolong @ (
                state if isinstance(state, np.ndarray) else state.get()
            )
        state = state if isinstance(state, np.ndarray) else state[: op.size].get()
        return state[: op.size].reshape(op.k, op.n, 3).astype(self.state.dtype, copy=False)

    def final_current(self):
        """Use a final zero-duration rate evaluation for hard terminals."""
        if self.terminals and self.terminals.hard:
            time = self.tick * self.dt
            if self.sources:
                self.system.drive(self.drive, self.sources, time)
            self.rk.refresh(self.drive, time)

    def _start_tiers(self, time):
        """Save each tier's first-stage rate at the start of its own interval."""
        for a, b, c in zip(RK_A, RK_B, RK_C):
            for tier in self.tiers:
                tier.refresh(None, time + c * self.dt, time)
            # Finish every curl before changing any donor state.
            for tier in self.tiers:
                save = c == 0 and self.tick % tier.stride == 0
                tier.start(int(save), a, b, self.dt)

    def step(self):
        for _ in range(self.ticks):
            time = self.tick * self.dt
            startup = self.tick < 2 * self.ticks
            if self.rk is None and startup:
                self._start_tiers(time)
                self.tick += 1
                continue
            if self.terminals:
                self.terminals.relax(time + 0.25 * self.dt)
            if self.tiers:
                if self.sources:
                    self.system.drive(self.drive, self.sources, time)
                # All rows due on this tick must see the same state.
                for tier in self.tiers:
                    if self.tick % tier.stride == 0:
                        tier.refresh(self.drive, time, time, ab=not startup and tier.stride == 1)
                for tier in self.tiers:
                    tier.update(self.tick % tier.stride, 0.0 if startup else self.dt)
            if not self.tiers or startup:
                for a, b, c in zip(RK_A, RK_B, RK_C):
                    stage_time = time + c * self.dt
                    if self.terminals:
                        self.terminals.constrain(stage_time)
                    if self.sources:
                        self.system.drive(self.drive, self.sources, stage_time)
                    self.rk.refresh(self.drive, stage_time, time)
                    self.stage(a, b, self.dt)
            if self.terminals:
                self.terminals.relax(time + 0.75 * self.dt)
                self.terminals.constrain(time + self.dt)
            self.tick += 1
