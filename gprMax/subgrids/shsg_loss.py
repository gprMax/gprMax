"""Numerical loss in the unused Yee components of a switched Huygens pair."""

import logging
from contextlib import ExitStack, contextmanager
from numbers import Real

import numpy as np

from gprMax.subgrids.ownership import collocated_ids, yee_box

logger = logging.getLogger(__name__)


# Hartley (2020), thesis §9.2.11 and Fig. 9.30, filtered case. Keep the
# main electric field lossless; in particular this avoids damping the
# tangential electric correction on the inner surface. Dimensionless (E,H),
# not conductivities shared between grids with different time steps.
MAIN_LOSS = (0.0, 0.0375)
FINE_LOSS = (0.1, 0.1)


def loss_pair(name: str, values) -> tuple[float, float]:
    """Freeze the dimensionless (E, H) factors for one switched box."""
    message = f"SHSG {name} must be a pair of finite non-negative numbers (electric, magnetic)."
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(message)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= np.finfo(float).max:
            raise ValueError(message)
    return float(values[0]), float(values[1])


def _outside(array, box):
    """Disjoint face slabs outside box, including each edge/corner once."""
    remaining = array
    for axis, bound in enumerate(box):
        front = np.moveaxis(remaining, axis, 0)
        yield front[: bound.start]
        yield front[bound.stop :]
        remaining = np.moveaxis(front[bound], 0, axis)


def _regions(grid, lower, upper, *, fine):
    for component, index in grid.IDlookup.items():
        nodes = grid.ID[index]
        box = yee_box(component, lower, upper)
        if fine:
            for region in _outside(nodes, box):
                yield component, region
        else:
            yield component, nodes[box]


def _properties(material, electric):
    """Physical keys, independent of local IDs, pole padding and time step."""
    if not electric:
        return material.mr, material.sm
    poles = getattr(material, "poles", 0)
    return (
        material.er, material.se, getattr(material, "inclusive_conductivity", 0),
        tuple(material.deltaer) if poles else (),
        tuple(material.tau) if poles else (),
        tuple(material.alpha) if poles else (),
        tuple(getattr(material, "inclusive_w", ())),
        tuple(getattr(material, "inclusive_q", ())),
        material.type if poles else None,
    )


def check_overlap(main, fine):
    """Compare collocated Yee samples in the shell, not voxel or material names.

    A different staircase or smoothing stencil on a refined mesh can be
    intentional. Report it, but only require exact matching at equal resolution.
    """
    sep = fine.is_os_sep
    lower, upper = fine.lower - sep, fine.upper + sep
    for family in "EH":
        keys = {}
        maps = []
        for grid in (main, fine):
            labels = np.empty(len(grid.materials), dtype=np.intp)
            for material in grid.materials:
                key = _properties(material, family == "E")
                labels[material.numID] = keys.setdefault(key, len(keys))
            maps.append(labels)
        for axis in "xyz":
            component = family + axis
            coarse, refined = collocated_ids(
                main, fine, component, lower, upper, fine.outer.n_boundary_cells
            )
            core = yee_box(component, np.full(3, sep), fine.upper - lower)
            for a, b in zip(_outside(coarse, core), _outside(refined, core)):
                if not np.array_equal(maps[0][a], maps[1][b]):
                    message = (
                        f"SHSG {fine.name}: different {component} materials in the overlap. "
                        "Build traversing geometry on both grids through the outer surface."
                    )
                    if fine.equal_resolution:
                        raise ValueError(message)
                    logger.warning(message + " Check refinement and interface averaging.")
                    return


def _loss_table(table, ids, loss, mass_per_step):
    """Append rows with centred loss, preserving material and ADE contributions.

    For either field the old multiplier is B/A, and column 4 is 1/A.
    Adding d = loss * (epsilon or mu) / dt gives (B-d)/(A+d);
    the curl AND the equivalent currents must scale by A/(A+d).
    Zero PEC/PMC rows stay zero. Pole recurrences themselves do not change.
    """
    rows = table[ids].copy()
    if loss:
        # Extreme user factors must not silently replace a conductor row
        # with NaNs or produce an infinite damping coefficient.
        try:
            with np.errstate(over="raise", invalid="raise"):
                delta = loss * mass_per_step * rows[:, 4]
        except FloatingPointError as exc:
            raise ValueError(f"SHSG loss factor {loss} is too large for this grid.") from exc
        rows[:, 0] = (rows[:, 0] - delta) / (1 + delta)
        rows[:, 1:] /= (1 + delta[:, None])
    return np.vstack((table, rows))


@contextmanager
def apply_loss(grid, boxes, *, fine, factors):
    """Remap affected Yee components once per distinct loss pair for this solve.

    Main boxes must be disjoint. Boxes with the same factors share the same
    additional coefficient rows, including on GPUs with limited constant
    memory. Invert the mapping on exit instead of saving a volume-sized copy.
    """
    from gprMax import config

    electric, magnetic = factors
    regions = [
        region
        for lower, upper in boxes
        for component, region in _regions(grid, lower, upper, fine=fine)
        if region.size and (electric if component.startswith("E") else magnetic)
    ]
    # Limit temporary storage to one region; keep the auxiliary table
    # independent of the number of unrelated materials in the domain.
    used = np.zeros(len(grid.materials), dtype=bool)
    for region in regions:
        used[region] = True
    ids = np.flatnonzero(used)
    if not ids.size:
        yield
        return

    tables = {name: getattr(grid, name) for name in ("updatecoeffsE", "updatecoeffsH")}
    if grid.maxpoles:
        tables["updatecoeffsdispersive"] = grid.updatecoeffsdispersive
    by_id = {material.numID: material for material in grid.materials}
    materials = [by_id[i] for i in ids]
    eps = config.sim_config.em_consts["e0"] * np.array([m.er for m in materials])
    mu = config.m0 * np.array([m.mr for m in materials])
    first = len(grid.updatecoeffsE)
    remap = np.arange(first, dtype=grid.ID.dtype)
    remap[ids] = first + np.arange(len(ids))
    restore = np.empty(first + len(ids), dtype=grid.ID.dtype)
    restore[first:] = ids
    changed = []
    try:
        grid.updatecoeffsE = _loss_table(grid.updatecoeffsE, ids, electric, eps / grid.dt)
        grid.updatecoeffsH = _loss_table(grid.updatecoeffsH, ids, magnetic, mu / grid.dt)
        if grid.maxpoles:
            poles = grid.updatecoeffsdispersive
            grid.updatecoeffsdispersive = np.vstack((poles, poles[ids]))
        for region in regions:
            region[:] = remap[region]
            changed.append(region)
        yield
    finally:
        for region in changed:
            region[:] = restore[region]
        for name, table in tables.items():
            setattr(grid, name, table)


@contextmanager
def switched_materials(main, subgrids):
    """Keep physical IDs for geometry and output; use loss rows for field updates."""
    with ExitStack() as stack:
        # The main grid has one coefficient table. Disjoint boxes can use
        # different losses without changing how the field kernels index it.
        by_loss = {}
        for sg in subgrids:
            by_loss.setdefault(sg.main_loss, []).append((sg.lower, sg.upper))
        for factors, boxes in by_loss.items():
            stack.enter_context(apply_loss(main, boxes, fine=False, factors=factors))
        for sg in subgrids:
            guard = np.full(3, sg.outer.n_boundary_cells)
            upper = np.array([sg.nx, sg.ny, sg.nz]) - guard
            stack.enter_context(apply_loss(sg, [(guard, upper)], fine=True, factors=sg.fine_loss))
        yield
