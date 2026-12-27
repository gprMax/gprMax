"""Arithmetic and CFL estimates for selecting local DGTD polynomial degrees.

These estimates rank alternatives before assembling the production space.
The solver still determines the actual step and synchronization schedule.
"""

from copy import copy
from math import comb
from types import SimpleNamespace

import numpy as np

from .lts import ab_step_limits, backing_jump_limit, terminal_rates


def _fast_cells(op, fast, objects, method, guide):
    """Resolve forced fine-clock cells without modifying caller-owned masks."""
    mask = np.zeros(op.k, dtype=bool)
    if fast is not None:
        ids = np.asarray(fast)
        if ids.size:
            mask[ids] = True
    planar = hasattr(op, "perimeter")
    if planar and objects:
        from .hp2d import pin_terminal_clocks

        pin_terminal_clocks(op, objects, mask)
    if not planar and objects:
        from gprMax.user_objects.cmds_multiuse import HertzianDipole, MagneticDipole
        from .field_monitors import FieldLocator

        points = [obj.point for obj in objects if isinstance(obj, (HertzianDipole, MagneticDipole))]
        if points:
            _, cells, _ = FieldLocator(op).containing(np.asarray(points, dtype=float))
            mask[cells] = True
    if method == "lts-verlet":
        # All columns contributing to a damped magnetic row share the fine step.
        if planar:
            damped = op.gamma[:, len(op.mode.active_electric) :].any(axis=1)
            damped |= op.pml_nodes.any(axis=1)
            for sample in op.wall_samples:
                damped[sample.cells] = True
            neighbors = op.plus[damped]
        else:
            damped = (op.medium[:, 3] > 0) | (op.wall[:, :, 0] > 0).any(axis=1)
            if guide is not None:
                damped |= guide
            neighbors = op.plus[damped, :, 0] // op.n
        mask[damped] = True
        mask[neighbors[neighbors >= 0]] = True
    return mask


def _rates(op, method, objects, pml):
    """Evaluate the production wave, material, geometry and load limits at each p."""
    planar = hasattr(op, "perimeter")
    ab = method in ("ab3", "lts-ab3")
    if planar:
        damping = 0.0 if pml is None else np.asarray(pml)
        if np.ndim(damping) == 3:
            damping = damping.sum(axis=2).max(axis=1)
    elif method == "rk4":
        from .vector_port import backing_profile

        load = terminal_rates(op, objects)
        peak, _ = backing_profile(op, objects)
        if pml is not None:
            peak = np.maximum(peak, pml.peak)

    # A shallow view shares all immutable geometry, including the mapped
    # metric corrections. Never attach a trial space to the live operator.
    trial = copy(op)
    rates = np.zeros((op.k, op.spec.order + 1))
    for p in range(1, op.spec.order + 1):
        trial.hp = SimpleNamespace(
            orders=np.full(op.k, p, dtype=np.int32), active=p < op.spec.order
        )
        if planar:
            limits = trial.element_step_limits(damping)
            if ab:
                limits *= min(1.0, 0.25 / op.spec.courant)
        else:
            trial.dt_limits = trial.element_step_limits()
            limits = ab_step_limits(trial, objects, pml) if ab else trial.dt_limits
        rates[:, p] = 1.0 / limits
        if not planar and method == "rk4":
            rates[:, p] = np.maximum(rates[:, p] + load / 2.5, peak)
    if not np.isfinite(rates).all() or (rates[:, 1:] <= 0).any():
        raise ValueError("Invalid DGTD hp candidate time-step limit")
    return rates


class WorkModel:
    """Estimate native nodal work per second of simulated time.

    Arrays have shape (cells, maximum degree + 1), with column zero unused.
    Each update prices dense reference derivatives, a local face lift and
    one field update per component. This intentionally models arithmetic at
    the selected order, independent of a particular device, graph overhead
    and any expanded-storage fallback. Startup, host clock rounding and
    auxiliary states are excluded. Optional pml is a NativePML in 3D or
    planar nodal rates (or the resulting cell damping vector) in 2D.
    """

    def __init__(self, op, policy, *, fast=None, objects=(), pml=None):
        method = getattr(op.spec, "time_integrator", "rk4")
        levels = getattr(op.spec, "lts_levels", 4) if method.startswith("lts-") else 1
        self.ticks = 1 << (levels - 1)
        self.maximum = op.spec.order
        self.cells = np.arange(op.k)
        self.rate = _rates(op, method, objects, pml)
        guide = None
        if method.endswith("verlet") and not hasattr(op, "perimeter") and objects:
            from .vector_port import backing_profile

            peak, guide = backing_profile(op, objects, protect_apertures=True)
            if guide.any():
                # The entire port retains the native order and shares a
                # clock. Include both the feed jump and backing absorption.
                bound = max(1.0 / backing_jump_limit(op, guide), peak.max())
                self.rate[guide, 1:] = np.maximum(self.rate[guide, 1:], bound)
        self.fast = _fast_cells(op, fast, objects, method, guide)
        d = 2 if hasattr(op, "perimeter") else 3
        stages = 5 if method == "rk4" else 1
        work = np.zeros(self.maximum + 1)
        for p in range(1, self.maximum + 1):
            n = comb(p + d, d)
            nf = comb(p + d - 1, d - 1)
            work[p] = stages * (3 if d == 2 else 6) * n * (d * n + (d + 1) * nf + 1)
        self.cost = np.broadcast_to(work, self.rate.shape)

    def _frequency(self, rates, clock):
        """Largest admissible dyadic stride at each cell, expressed as Hz."""
        frequency = np.broadcast_to(clock, rates.shape).copy()
        stride = 2
        while stride <= self.ticks:
            allowed = ~self.fast & (rates <= clock / stride)
            frequency = np.where(allowed, clock / stride, frequency)
            stride *= 2
        return frequency

    def at_rate(self, orders, global_rate):
        """Per-cell work at a prescribed fine-clock rate in Hz.

        The caller must exclude candidates that exceed the clock ceiling.
        """
        # The allocator visits whole degree columns for every clock. Keep
        # these as views and skip rate gathering for a shared global step.
        rows = slice(None) if np.isscalar(orders) else self.cells
        costs = self.cost[rows, orders]
        if self.ticks == 1:
            return costs * global_rate
        return costs * self._frequency(self.rate[rows, orders], global_rate)

    def local(self, orders):
        """Per-cell work using the fastest required cell clock."""
        return self.at_rate(orders, self.rate[self.cells, orders].max())

    def total(self, orders):
        """Whole-mesh work per simulated second."""
        return float(self.local(orders).sum())

    def marginal(self, orders):
        """Estimate the additional work of each independent p -> p+1.

        A promotion can force a smaller global step and move unrelated
        cells across LTS boundaries. One sorted prefix sum gives the work
        at every proposed clock in O(K log K) instead of K mesh traversals.
        Discount incidental tier savings only down to the extra local
        arithmetic at the old clock, keeping benefit ratios well defined.
        """
        orders = np.asarray(orders, dtype=np.intp)
        promoted = np.minimum(orders + 1, self.maximum)
        before = self.cost[self.cells, orders]
        after = self.cost[self.cells, promoted]
        rates = self.rate[self.cells, orders]
        next_rates = self.rate[self.cells, promoted]
        clock = rates.max()
        clocks = np.maximum(clock, next_rates)
        freq = self._frequency(rates, clock)
        delta = after * self._frequency(next_rates, clocks) - before * freq
        changed = clocks > clock
        if changed.any():
            query = clocks[changed]
            slope = np.full_like(query, before.sum())
            if self.ticks > 1:
                free = self.cells[~self.fast]
                ids = free[np.argsort(rates[free])]
                prefix = np.r_[0.0, np.cumsum(before[ids])]
                stride = 2
                while stride <= self.ticks:
                    # Each doubling discounts another 1/stride of the
                    # original update count for every eligible cell.
                    n = np.searchsorted(rates[ids], query / stride, side="right")
                    slope -= prefix[n] / stride
                    stride *= 2
            # Remove the promoted cell's old cost evaluated at the new
            # clock. Its new degree uses the fine clock by construction.
            shifted = before * self._frequency(rates, clocks)
            delta[changed] = (
                query * (slope + after[changed]) - shifted[changed] - (before * freq).sum()
            )
        return np.where(orders == self.maximum, np.inf, np.maximum(delta, (after - before) * freq))


def reprice(op, policy, orders, selection, estimates, *, fast, objects, pml):
    """Price fixed scan orders with the current shot's loads and clock constraints.

    Preserve the initial selection diagnostics and budget. A moving source
    can pin a previously slow cell to the fine clock, even on the same mesh.
    """
    model = WorkModel(op, policy, fast=fast, objects=objects, pml=pml)
    work = model.local(orders)
    total = float(work.sum())
    uniform = model.total(model.maximum)
    current = dict(
        selection,
        current_work=total,
        current_uniform_work=uniform,
        current_work_ratio=total / uniform,
        current_over_budget=bool(total > selection["work_budget"] * (1 + 1e-12)),
    )
    return current, dict(estimates, current_element_work=work)
