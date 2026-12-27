"""Price degree-changing DGTD traces and refine a local-order proposal.

Directed costs use the receiving element's update frequency. Both sides of a
face participate in each proposed degree change. The solver flux is unchanged.
"""

from math import comb

import numpy as np


class NeighborCosts:
    """Trace work per receiver update, indexed by receiver then donor degree."""

    def __init__(self, op, cost, weight, profile=None, *, stages=1):
        planar = hasattr(op, "perimeter")
        other = op.plus if planar else op.plus[:, :, 0] // op.n
        self.cell, face = np.nonzero(other >= 0)
        self.other = other[self.cell, face]
        self.size = op.k
        levels = cost.shape[1]
        if profile is None:
            # Applying a dense interpolation or mass projection to the donor
            # trace takes F_p * F_q multiply-adds for each field component.
            d = 2 if planar else 3
            nodes = np.array([comb(p + d - 1, d - 1) for p in range(levels)])
            nodes[0] = 0
            transfer = np.outer(nodes, nodes) * (3 if planar else 6)
            np.fill_diagonal(transfer, 0)
        else:
            transfer = profile.face[:levels, :levels]
        self.table = stages * weight * transfer

    def _sum(self, values):
        return np.bincount(self.cell, weights=values, minlength=self.size)

    def local(self, orders, frequency):
        """Directed mixed-face work per cell per second of simulated time."""
        if np.isscalar(orders):
            return np.zeros(self.size)
        return frequency * self._sum(self.table[orders[self.cell], orders[self.other]])

    def mixed_faces(self, orders):
        """Number of shared faces with unequal degrees, counting each once."""
        if np.isscalar(orders):
            return 0
        i, j = self.cell, self.other
        return int(np.count_nonzero((i < j) & (orders[i] != orders[j])))

    def promotion(self, model, orders, promoted, clocks):
        """Return own old/new costs per step and change in neighbours per second.

        Each candidate may require a faster clock. WorkModel reprices unchanged
        receivers at this clock. Here we add the change in their donor degree.
        """
        i, j = self.cell, self.other
        p, q, r = orders[i], promoted[i], orders[j]
        at = clocks[i]
        freq = at.copy()
        stride = 2
        while stride <= model.ticks:
            free = ~model.fast[j] & (model.rate[j, r] <= at / stride)
            freq = np.where(free, at / stride, freq)
            stride *= 2
        return (
            self._sum(self.table[p, r]),
            self._sum(self.table[q, r]),
            self._sum((self.table[r, q] - self.table[r, p]) * freq),
        )

    def changes(self, old, new, before, after, rank=None):
        """Face work changes for independent moves, or along a ranked path.

        If both endpoints change, the later move sees its neighbour's new
        order and frequency. The sum of changes up to any rank thus charges
        the two directions exactly, even for simultaneous tier changes.
        """
        i, j = self.cell, self.other
        r, freq = old[j], before[j]
        if rank is not None:
            prior = rank[j] < rank[i]
            r = np.where(prior, new[j], r)
            freq = np.where(prior, after[j], freq)
        p, q = old[i], new[i]
        own = self.table[q, r] * after[i] - self.table[p, r] * before[i]
        reverse = (self.table[r, q] - self.table[r, p]) * freq
        return self._sum(own + reverse)


def _prefix_work(model, old, new, ids, clock):
    """Price each successive map without traversing the whole mesh per move."""
    if model.lts is not None:
        return model.lts.path(model, old, ids, new[ids], clock)
    before = model.frequency(old, clock)
    after = model.frequency(new, clock)
    work = model.cost[model.cells, old] * before
    start = work.sum() + model.neighbors.local(old, before).sum()
    delta = model.cost[model.cells, new] * after - work
    rank = np.full(len(old), len(ids), dtype=np.intp)
    rank[ids] = np.arange(len(ids))
    delta += model.neighbors.changes(old, new, before, after, rank)
    totals = start + np.cumsum(delta[ids])
    # A fixed charge is due per active degree, including newly introduced
    # degrees. Count births and disappearances along the entire path.
    if model.launch.any():
        first, last = old[ids], new[ids]
        for p in np.flatnonzero(model.launch):
            active = np.count_nonzero(old == p) + np.cumsum((last == p).astype(int) - (first == p))
            totals += clock * model.launch[p] * (active > 0)
    return totals


def _score(model, errors, orders, target, clock, up):
    """Rank moves by local error reduction per cost or savings per loss."""
    if model.lts is not None:
        delta = model.lts.marginal(model, orders, target, clock, np.full(len(orders), clock))
    else:
        before = model.frequency(orders, clock)
        after = model.frequency(target, clock)
        delta = model.cost[model.cells, target] * after - model.cost[model.cells, orders] * before
        delta += model.neighbors.changes(orders, target, before, after)
    gain = errors[model.cells, orders] - errors[model.cells, target]
    if up:
        # A promotion can remove a transfer and reduce both work and error.
        return np.divide(gain, delta, out=np.full_like(gain, np.inf), where=delta > 0)
    return np.divide(delta, gain, out=np.zeros_like(gain), where=gain < 0)


def refine(model, errors, minimum, start, eligible, slots, counts, work_limit, node_limit, clock):
    """Repair a volume-only trial and reinvest saved work around matching faces.

    Each sweep changes at most one degree per cell. A stable sort ranks
    independent moves. A second pass prices their interactions at the trial
    clock. The caller always rechecks the true limiting clock and budgets.
    """
    orders = start.copy()
    top = model.maximum
    limit = work_limit * (1 + 1e-12)
    # Use the map's true limiting clock when the ceiling has slack.
    clock = min(clock, model.rate[model.cells, orders].max())
    work = model.total(orders)
    for _ in range(top - 1):
        if work <= limit:
            break
        ids = np.flatnonzero(orders > minimum)
        if not ids.size:
            return orders
        target = np.maximum(minimum, orders - 1)
        score = _score(model, errors, orders, target, clock, False)
        ids = ids[np.argsort(-score[ids], kind="stable")]
        path = _prefix_work(model, orders, target, ids, clock)
        valid = np.flatnonzero(path <= limit)
        end = valid[0] + 1 if valid.size else len(ids)
        orders[ids[:end]] -= 1
        work = model.total(orders)
        clock = model.rate[model.cells, orders].max()

    target = np.minimum(orders + 1, top)
    valid = (
        (orders < top) & ((target < top) | eligible) & (model.rate[model.cells, target] <= clock)
    )
    ids = np.flatnonzero(valid)
    if not ids.size:
        return orders
    priority = _score(model, errors, orders, target, clock, True)
    ids = ids[np.argsort(-priority[ids], kind="stable")]
    left = slots - np.count_nonzero((orders == top) & (minimum < top))
    high = target[ids] == top
    ids = ids[~high | (np.cumsum(high) <= left)]
    nodes = np.cumsum(counts[target[ids]] - counts[orders[ids]])
    ids = ids[nodes <= node_limit - counts[orders].sum()]
    if ids.size:
        possible = np.flatnonzero(_prefix_work(model, orders, target, ids, clock) <= limit)
        if possible.size:
            orders[ids[: possible[-1] + 1]] += 1
    return orders
