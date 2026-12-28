"""Allocate local field degrees under arithmetic and storage budgets.

Use the per-cell price to rank promotions, then account for shared kernel
launches, mixed faces and tier exchanges. Compare clock ceilings so the
first promotion need not bear the whole cost of slowing the domain.
"""

from math import comb

import numpy as np

from .hp_selection import error_estimates
from .hp_work import WorkModel


class InfeasibleWorkBudget(ValueError):
    """Required degrees exceed the work limit on a candidate mesh."""


def _proposal(model, errors, minimum, eligible, slots, counts, clock, work_limit, node_limit):
    """Rank incremental promotions, preserving prerequisite degrees and ceilings."""
    top = model.maximum
    orders = minimum.copy()
    # Use the same tolerance as the final guard. Subtracting the starting
    # work can lose a few ulps when a promotion fits exactly.
    remaining = work_limit * (1 + 1e-12) - model.at_rate(orders, clock).sum()
    if remaining <= 0:
        return orders
    room = node_limit - counts[orders].sum()
    if room <= 0:
        return orders

    # Degree-major order breaks equal-score ties at the lower degree, then
    # at the lower cell number. A higher promotion cannot bypass a lower one.
    scores = np.full((top + 1, len(orders)), np.inf)
    costs = np.zeros_like(scores)
    prev = model.at_rate(1, clock)
    for p in range(2, top + 1):
        current = model.at_rate(p, clock)
        costs[p] = current - prev
        prev = current
        gain = errors[:, p - 1] - errors[:, p]
        valid = (model.rate[:, p] <= clock) & (gain > 0)
        if p == top:
            valid &= eligible
        score = np.minimum(scores[p - 1], gain / costs[p])
        scores[p] = np.where(minimum >= p, np.inf, np.where(valid, score, 0.0))

    degree, cell = np.nonzero(np.isfinite(scores) & (scores > 0))
    rank = np.argsort(-scores[degree, cell], kind="stable")
    degree, cell = degree[rank], cell[rank]
    # The cap applies to optional promotions only. Mandatory PML, terminal
    # and frequency floors are already present in the starting allocation.
    allow = (degree < top) | (np.cumsum(degree == top) <= slots)
    degree, cell = degree[allow], cell[allow]
    extra = costs[degree, cell]
    nodes = counts[degree] - counts[degree - 1]
    node_cap = np.searchsorted(np.cumsum(nodes), room, side="right")
    if model.lts is not None:
        # Evaluate the actual dyadic schedule at each prefix. A move can
        # retire an entire tier or introduce a new pair of registers.
        path = model.lts.path(model, orders, cell[:node_cap], degree[:node_cap], clock)
        feasible = np.flatnonzero(path <= work_limit * (1 + 1e-12))
        if feasible.size:
            take = cell[: feasible[-1] + 1]
            orders += np.bincount(take, minlength=len(orders)).astype(orders.dtype, copy=False)
        return orders
    if model.profile is not None:
        # The last cell leaving a degree retires a launch. Prefix costs
        # can now drop, so a binary search on work is no longer valid.
        spent = np.cumsum(extra[:node_cap])
        changes = degree[:node_cap]
        for p in range(1, top + 1):
            count = np.count_nonzero(orders == p)
            count += np.cumsum((changes == p).astype(int) - (changes == p + 1))
            spent += clock * model.launch[p] * (count > 0)
        feasible = np.flatnonzero(spent <= remaining)
        limit = feasible[-1] + 1 if len(feasible) else 0
        orders += np.bincount(cell[:limit], minlength=len(orders)).astype(orders.dtype, copy=False)
        return orders
    limit = min(np.searchsorted(np.cumsum(extra), remaining, side="right"), node_cap)
    orders += np.bincount(cell[:limit], minlength=len(orders)).astype(orders.dtype, copy=False)
    remaining -= extra[:limit].sum()
    room -= nodes[:limit].sum()
    # An expensive rejected upgrade can leave room for a few cheaper ones.
    # Reconsider only promotions which still have their prerequisites.
    if limit < len(cell):
        cheapest, smallest = extra[limit:].min(), nodes[limit:].min()
        for j in range(limit, len(cell)):
            if remaining < cheapest or room < smallest:
                break
            k = cell[j]
            if degree[j] == orders[k] + 1 and extra[j] <= remaining and nodes[j] <= room:
                orders[k] += 1
                remaining -= extra[j]
                room -= nodes[j]
    return orders


def choose(
    model,
    errors,
    minimum,
    legacy,
    eligible,
    slots,
    counts,
    work_limit,
    node_limit,
    *,
    reference_orders=None,
):
    """Return the least estimated error of the feasible greedy maps and controls."""
    cells = model.cells
    clock_floor = model.rate[cells, minimum].max()
    clocks = np.unique(
        np.maximum(
            clock_floor,
            np.r_[model.rate[cells, legacy].max(), model.rate[:, 1:].max(axis=0)],
        )
    )
    # On graded meshes the critical cell can move after a promotion.
    # Sample an attainable intermediate rate in each gap without trying
    # every possible clock (which would make setup quadratic).
    extra = []
    rates = model.rate[:, 1:]
    for low, high in zip(clocks[:-1], clocks[1:]):
        middle = rates.max(where=rates <= np.sqrt(low) * np.sqrt(high), initial=low)
        if low < middle < high:
            extra.append(middle)
    clocks = np.union1d(clocks, extra)
    best = None
    key = (np.inf, np.inf)

    # A different clock can move cells to slower tiers. Always reprice
    # the *actual* map, even when a trial clock was deliberately faster.
    def consider(orders):
        nonlocal best, key
        if counts[orders].sum() > node_limit:
            return
        work = model.total(orders)
        if work > work_limit * (1 + 1e-12):
            return
        criterion = (float(errors[cells, orders].sum()), work)
        if criterion < key:
            best, key = orders, criterion

    consider(legacy)
    consider(minimum)
    if reference_orders is not None:
        consider(reference_orders)
    if model.profile is not None or model.neighbors is not None:
        # A single extra degree can cost more in launches and transfers
        # than spreading a slightly lower degree over the entire mesh.
        for p in range(minimum.min() + 1, model.maximum):
            consider(np.maximum(minimum, p))
    for clock in clocks:
        candidate = _proposal(
            model, errors, minimum, eligible, slots, counts, clock, work_limit, node_limit
        )
        consider(candidate)
        if model.neighbors is not None:
            from .hp_neighbors import refine

            improved = refine(
                model,
                errors,
                minimum,
                candidate,
                eligible,
                slots,
                counts,
                work_limit,
                node_limit,
                clock,
            )
            consider(improved)
    if best is None:
        raise InfeasibleWorkBudget(
            "No DGTD hp allocation found within max_work_ratio. Check min_order, "
            "protected cells and the resolution floor."
        )
    return best.copy()


def allocate(op, policy, legacy, minimum, protected, pilot, fast, objects, pml):
    """Select a static space and retain only the per-cell data needed for auditing."""
    model = WorkModel(op, policy, fast=fast, objects=objects, pml=pml)
    errors, smoothness = error_estimates(op, policy, pilot)
    top = op.spec.order
    dim = 2 if hasattr(op, "perimeter") else 3
    counts = np.array([comb(p + dim, dim) for p in range(top + 1)])
    nodes = int(np.floor(op.k * op.n * policy.max_dof_ratio + 1e-9))
    eligible = ~protected & (smoothness <= policy.smoothness_threshold)
    slots = int(np.ceil((~protected).sum() * policy.refine_fraction))
    uniform = model.total(np.full(op.k, top))
    reference = model.total(legacy)
    budget = reference if policy.max_work_ratio is None else uniform * policy.max_work_ratio
    reference_orders = None
    if policy.work_reference == "arithmetic":
        # Reuse this pilot. Reconstruct the previous, unweighted hp map
        # and reprice it with exactly the same work model as the new map.
        base = WorkModel(op, None, fast=fast, objects=objects, pml=pml)
        reference_orders = choose(
            base, errors, minimum, legacy, eligible, slots, counts, base.total(legacy), nodes
        )
        budget = model.total(reference_orders)
    if policy.goal is not None:
        from .hp_goal import influence

        weight, seed, radius = influence(op, objects, policy)
        errors *= weight[:, None]
    orders = choose(
        model,
        errors,
        minimum,
        legacy,
        eligible,
        slots,
        counts,
        budget,
        nodes,
        reference_orders=reference_orders,
    )
    cells = model.cells
    work = model.local(orders)
    predicted = errors[cells, orders]
    gain = np.maximum(0.0, predicted - errors[cells, np.minimum(orders + 1, top)])
    efficiency = gain / model.marginal(orders)
    priority = efficiency / (efficiency.max(initial=0.0) or 1.0)
    selection = dict(
        predicted_work=work.sum(),
        legacy_work=reference,
        uniform_work=uniform,
        work_budget=budget,
        work_ratio=work.sum() / uniform,
        budget_source=policy.work_reference
        if policy.max_work_ratio is None
        else "uniform_fraction",
        predicted_error=np.sqrt(predicted.sum()),
        legacy_error=np.sqrt(errors[cells, legacy].sum()),
        uniform_error=np.sqrt(errors[:, top].sum()),
    )
    if policy.max_work_ratio is not None:
        selection["max_work_ratio"] = policy.max_work_ratio
    estimates = dict(
        legacy_orders=legacy, element_work=work, squared_error=predicted, gain_per_work=efficiency
    )
    if reference_orders is not None:
        estimates["arithmetic_orders"] = reference_orders
        selection["arithmetic_error"] = np.sqrt(errors[cells, reference_orders].sum())
    if model.profile is not None:
        selection.update(
            cost_profile=model.profile.name,
            cost_profile_backend=model.profile.backend,
            work_units="microseconds per simulated second",
        )
        if model.lts is not None:
            model.lts.report(model, orders, selection, estimates)
        else:
            selection["launch_work"] = (
                model.launch[np.unique(orders)].sum() * model.rate[cells, orders].max()
            )
    if policy.goal is not None:
        selection.update(goal=policy.goal, goal_strength=policy.goal_strength, goal_radius=radius)
        estimates.update(goal_weight=weight, goal_seed=seed)
    if model.neighbors is not None:
        faces = model.neighbors
        estimates["face_work"] = faces.local(orders, model.frequency(orders))
        selection.update(
            neighbor_weight=model.neighbor_weight,
            mixed_faces=faces.mixed_faces(orders),
            legacy_mixed_faces=faces.mixed_faces(legacy),
            face_work_total=estimates["face_work"].sum(),
        )
    return orders, priority, smoothness, selection, estimates
