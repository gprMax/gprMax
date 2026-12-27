"""Cost the compact AB3 schedule at the local update rate of each kernel.

The price tables in this module are per fine tick. Multiplication by the
global rate converts them to microseconds per simulated second.
"""

from math import comb

import numpy as np


def _exchange_rates(values, rate):
    """Slow donors predict at the fast rate. Fast donors accumulate
    at that rate and publish at the slow rate.
    """
    predict, accumulate, publish = values
    donor, receiver = rate[:, None], rate[None, :]
    return np.where(
        donor < receiver,
        predict * receiver,
        np.where(donor > receiver, accumulate * donor + publish * receiver, 0.0),
    )


def _population(initial, slots, signs):
    """Post-event count in the affected bin, preserving order within bins."""
    permutation = np.argsort(slots, kind="stable")
    ordered = slots[permutation]
    counts = np.cumsum(signs[permutation])
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    offsets = initial.copy()
    offsets[ordered[starts[1:]]] -= counts[starts[1:] - 1]
    counts += offsets[ordered]
    result = np.empty_like(counts)
    result[permutation] = counts
    return result


def _launch_delta(initial, old, new, prices):
    """Per-move change in fixed charges for entering or retiring groups."""
    slots = np.column_stack((old, new)).ravel()
    signs = np.tile([-1, 1], old.size)
    counts = _population(np.bincount(initial, minlength=prices.size), slots, signs)
    live = (counts > 0).astype(int) - ((counts - signs) > 0)
    return (prices.ravel()[slots] * live).reshape(-1, 2).sum(axis=1)


class LTSWork:
    """Mirror CompactMaxwell, the tier histories and the AB3 trace schedule."""

    def __init__(self, op, profile, levels):
        self.levels = levels
        self.rate = 0.5 ** np.arange(levels)
        self.history = profile.history * np.array([0] + [6 * comb(p + 3, 3) for p in range(1, 7)])
        self.launch = self.rate[:, None] * profile.launch
        self.tier_launch = self.rate * profile.overhead[0]
        self.exchange = _exchange_rates(profile.exchange, self.rate)
        self.pair_launch = _exchange_rates(profile.overhead[1:], self.rate)
        self.other = op.plus[:, :, 0] // op.n
        self.cell, face = np.nonzero(self.other >= 0)
        self.peer = self.other[self.cell, face]

        # A donor can supply several faces to one tier. Count each component
        # once, exactly as _compact_trace_pairs does. A node outside m faces
        # has m strictly positive barycentric indices, leaving order p - m.
        self.width = np.array(
            [
                [6 * (comb(p + 3, 3) - comb(max(0, p - m + 3), 3)) for m in range(5)]
                for p in range(7)
            ]
        )

    def tiers(self, model, orders, clock):
        rates = model.rate[model.cells, orders]
        tier = np.zeros(len(rates), dtype=np.intp)
        for t in range(1, self.levels):
            tier += (~model.fast) & (rates <= clock * self.rate[t])
        return tier

    def counts(self, tier):
        """Number of neighbouring faces by receiving tier, per donor."""
        links = self.cell * self.levels + tier[self.peer]
        return np.bincount(links, minlength=tier.size * self.levels).reshape(-1, self.levels)

    def parts(self, orders, tier):
        """Return per-cell costs for kernel launches and trace exchanges."""
        groups = tier * 7 + orders
        launches = self.launch[tier, orders] / np.bincount(groups)[groups]
        launches += self.tier_launch[tier] / np.bincount(tier)[tier]
        count = self.counts(tier)
        donor, target = np.nonzero(count)
        source = tier[donor]
        pair = source * self.levels + target
        shares = self.pair_launch[source, target] / np.bincount(pair)[pair]
        launches += np.bincount(donor, weights=shares, minlength=tier.size)
        dofs = self.width[orders[donor], count[donor, target]]
        traces = np.bincount(
            donor, weights=dofs * self.exchange[source, target], minlength=tier.size
        )
        return launches, traces

    def report(self, model, orders, selection, estimates):
        clock = model.rate[model.cells, orders].max()
        tier = self.tiers(model, orders, clock)
        launches, traces = self.parts(orders, tier)
        history = self.history[orders] * self.rate[tier] * clock
        selection.update(
            cost_integrator="lts-ab3",
            launch_work=launches.sum() * clock,
            history_work_total=history.sum(),
            exchange_work_total=traces.sum() * clock,
            active_tiers=np.unique(tier).size,
            active_degree_tiers=np.unique(7 * tier + orders).size,
        )
        estimates.update(
            predicted_stride=(1 << tier).astype(np.uint8),
            history_work=history,
            exchange_work=traces * clock,
            element_launch_work=launches * clock,
        )

    def _crossing_delta(self, tier, peer, old, new, adjacent, degree):
        """Charge changes to neighbouring donors when receivers switch tiers."""

        # Each undirected interface activates both directions of a tier
        # exchange. One connecting face suffices to keep the pair live.
        def pair(a, b):
            return np.minimum(a, b) * self.levels + np.maximum(a, b)

        links = self.cell < self.peer
        initial = pair(tier[self.cell[links]], tier[self.peer[links]])
        launched = _launch_delta(
            initial, pair(old, adjacent), pair(new, adjacent), self.pair_launch + self.pair_launch.T
        )
        # A donor facing two changing receivers can gain or lose a shared
        # edge. Track its population of faces to each target along the path.
        target = np.column_stack((old, new)).ravel()
        slots = np.repeat(peer, 2) * self.levels + target
        signs = np.tile([-1, 1], peer.size)
        after = _population(self.counts(tier).ravel(), slots, signs)
        p = np.repeat(degree, 2)
        width = self.width[p, after] - self.width[p, after - signs]
        variable = width * self.exchange[np.repeat(adjacent, 2), target]
        return launched + variable.reshape(-1, 2).sum(axis=1)

    def _changes(self, model, orders, tier, ids, degrees, tiers):
        """Cost deltas for a sequence of changes, in microseconds per fine tick.

        Cells can occur repeatedly. Index their histories by (cell, step)
        to look up the state on both ends of a face just before each change.
        No intermediate mesh or dense cell-by-step array is assembled.
        """
        if not ids.size:
            return np.empty(0)
        step = np.arange(1, ids.size + 1)
        width = ids.size + 1
        keys = np.r_[model.cells * width, ids.astype(np.intp) * width + step]
        perm = np.argsort(keys, kind="stable")
        keys = keys[perm]
        history = np.r_[orders, degrees][perm]
        clocks = np.r_[tier, tiers][perm]

        def previous(cell, position):
            at = np.searchsorted(keys, cell.astype(np.intp) * width + position) - 1
            return history[at], clocks[at]

        p, t = previous(ids, step)
        base = model.cost[0]
        delta = base[degrees] * self.rate[tiers] - base[p] * self.rate[t]
        delta += _launch_delta(7 * tier + orders, 7 * t + p, 7 * tiers + degrees, self.launch)
        delta += _launch_delta(tier, t, tiers, self.tier_launch)

        # Include both directed Maxwell transfers and the donor's trace
        # union at each target. Boundaries never contribute to either.
        adjacent = self.other[ids]
        k, face = np.nonzero(adjacent >= 0)
        peer = adjacent[k, face]
        q, r = previous(peer, step[k])
        if model.neighbors is not None:
            table = model.neighbors.table
            change = table[degrees[k], q] * self.rate[tiers[k]] - table[p[k], q] * self.rate[t[k]]
            change += (table[q, degrees[k]] - table[q, p[k]]) * self.rate[r]
            delta += np.bincount(k, weights=change, minlength=ids.size)
        count = np.bincount(k * self.levels + r, minlength=ids.size * self.levels)
        count = count.reshape(-1, self.levels)
        for target in range(self.levels):
            n = count[:, target]
            delta += self.width[degrees, n] * self.exchange[tiers, target]
            delta -= self.width[p, n] * self.exchange[t, target]

        crossing = t[k] != tiers[k]
        if crossing.any():
            move = k[crossing]
            reverse = self._crossing_delta(
                tier, peer[crossing], t[move], tiers[move], r[crossing], q[crossing]
            )
            delta += np.bincount(move, weights=reverse, minlength=ids.size)
        return delta

    def path(self, model, orders, ids, degrees, clock):
        """Price every prefix exactly at the proposed clock, including launches."""
        tier = self.tiers(model, orders, clock)
        rates = model.rate[ids, degrees]
        after = np.zeros(ids.size, dtype=np.intp)
        for factor in self.rate[1:]:
            after += (~model.fast[ids]) & (rates <= clock * factor)
        delta = self._changes(model, orders, tier, ids, degrees, after)
        start = model.local(orders, clock=clock).sum()
        return start + clock * np.cumsum(delta)

    def marginal(self, model, orders, promoted, clock, clocks):
        """Reprice independent promotions, including global changes of tier.

        Sweep the fine clock upwards past all dyadic thresholds. At each
        requested clock try one promotion and undo it before the next one.
        The entire sweep takes O(K log K) work for a bounded tier count.
        """
        tier = self.tiers(model, orders, clock)
        cells = model.cells
        rates = model.rate[cells, orders]
        steps = self.rate[1:]
        times = rates[:, None] / steps
        k, level = np.nonzero((~model.fast[:, None]) & (times > clock) & (times <= clocks.max()))
        # Stable sorting puts all simultaneous changes before the queries.
        events = np.r_[times[k, level], np.repeat(clocks, 2)]
        perm = np.argsort(events, kind="stable")
        ids = np.r_[k, np.repeat(cells, 2)][perm]
        trial = np.column_stack((promoted, orders)).ravel()
        degrees = np.r_[orders[k], trial][perm]
        new = self.tiers(model, promoted, clocks)
        restore = self.tiers(model, orders, clocks)
        tiers = np.r_[level + 1, np.column_stack((new, restore)).ravel()][perm]
        delta = self._changes(model, orders, tier, ids, degrees, tiers)
        changes = np.empty_like(delta)
        changes[perm] = np.cumsum(delta)
        start = model.local(orders, clock=clock).sum()
        return changes[k.size :: 2] * clocks + start * ((clocks - clock) / clock)


def optimize_schedule(op, strides, dt):
    """Price every admissible tier cap at the actual rounded production step.

    Leave the degree map, fine step and output sampling interval untouched.
    Limiting a stride only shortens local steps. Ties keep the larger cap.
    """
    from .hp_calibration import load_profile

    policy = op.spec.hp_refinement
    profile = load_profile(policy.cost_profile)
    levels = op.spec.lts_levels
    model = LTSWork(op, profile, levels)
    orders = op.hp.orders
    costs = profile.volume[orders] + model.history[orders]
    weight = policy.neighbor_weight
    faces = profile.face[orders[model.cell], orders[model.peer]]
    costs += (1.0 if weight is None else weight) * np.bincount(
        model.cell, weights=faces, minlength=op.k
    )
    tier = np.log2(strides).astype(np.intp)
    prices = np.empty(levels)
    for cap in range(levels):
        active = np.minimum(tier, cap)
        launches, traces = model.parts(orders, active)
        prices[cap] = (costs * model.rate[active] + launches + traces).sum() / dt
    chosen = levels - 1
    if policy.auto_lts_levels:
        chosen -= int(np.argmin(prices[::-1]))
    op.hp.selection.update(
        auto_lts_levels=policy.auto_lts_levels,
        selected_lts_levels=chosen + 1,
        scheduled_work=prices[chosen],
    )
    op.hp.estimates["level_work"] = prices
    return np.minimum(strides, 1 << chosen)
