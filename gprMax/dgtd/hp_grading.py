"""Support, cost and face transitions for simplex degree changes."""

import numpy as np

from .hp_selection import cell_measures
from .lts import dyadic_strides


def update_stride(op, rates, clock):
    """Use the solver's dyadic tiers within a single synchronization interval."""
    ticks = round(clock.sync / clock.dt)
    limit = min(ticks & -ticks, 1 << (op.spec.lts_levels - 1))
    return dyadic_strides(1 / rates, clock.dt, limit)


def pays_for_degree(op, p, near, matching, measures, strides, rates, clock):
    """Compare nodal updates per area or volume to a same-material neighbourhood."""
    count = matching.sum(1)
    size = np.where(matching, measures[near], 0).sum(1)
    # The simplex node ratio from p-1 to p is (p+d)/p. A shorter
    # stride must cover its extra updates in addition to this spatial floor.
    effective = count
    if strides is not None:
        stride = update_stride(op, rates[:, p], clock)
        updates = np.where(matching, 1.0 / strides[near], 0).sum(1)
        effective = np.minimum(count, stride * updates)
    return (count > 0) & (
        cell_measures(op) * effective * p >= size * (p + op.xyz.shape[-1])
    )


def prune_isolated(orders, adjacent, material, protected, required):
    """Remove isolated promotions when a lower degree still resolves the cell.

    The numerical flux transfers traces directly between degrees. A smooth
    patch can meet a lower degree without adding a row of extra unknowns.
    """
    peers = adjacent.clip(min=0)
    same = (adjacent >= 0) & (material[peers] == material[:, None])
    same &= ~protected[peers]
    connected = np.any(same & (orders[peers] >= orders[:, None]), axis=1)
    orders[~(required | protected | connected)] -= 1
