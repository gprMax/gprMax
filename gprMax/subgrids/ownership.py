"""Build-time checks for geometry and scan commands on independent grids."""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def yee_box(component, lower, upper):
    """Closed physical box on a Yee lattice; bounds are whole nodes."""
    # Ex has half steps only in x; Hx has half steps in y and z.
    # Whole coordinates include the upper endpoint, half steps do not.
    family, axis = component
    box = []
    for direction, lo, hi in zip("xyz", lower, upper):
        half_step = direction == axis if family == "E" else direction != axis
        box.append(slice(lo, hi if half_step else hi + 1))
    return tuple(box)


def collocated_ids(main, fine, component, lower, upper, guard):
    """Return views at coincident Yee locations, starting at a whole-node corner."""
    bounds = yee_box(component, lower, upper)
    coarse = main.ID[main.IDlookup[component]][bounds]
    # Whole nodes coincide at the corner. Half coordinates lie r//2 fine
    # steps further along their axis because the refinement ratio is odd.
    r = fine.ratio
    start = [guard + (r // 2 if sl.stop == hi else 0) for sl, hi in zip(bounds, upper)]
    indices = tuple(slice(i, i + n * r, r) for i, n in zip(start, coarse.shape))
    return coarse, fine.ID[fine.IDlookup[component]][indices]


def _pec_flags(grid):
    flags = np.zeros(len(grid.materials), dtype=bool)
    for material in grid.materials:
        flags[material.numID] = material.is_pec
    return flags


def _warn_missing_pec(main, fine, main_pec):
    """Inspect only tangential E on the inner faces, not the volume or normal E."""
    lower = (fine.i0, fine.j0, fine.k0)
    upper = (fine.i1, fine.j1, fine.k1)
    fine_pec = _pec_flags(fine)
    for component in ("Ex", "Ey", "Ez"):
        coarse, refined = collocated_ids(main, fine, component, lower, upper, fine.n_boundary_cells)
        for axis, normal in enumerate("xyz"):
            if component[1] == normal:
                continue
            for side, index in (("min", 0), ("max", -1)):
                # Material IDs are local to each grid. Compare PEC behaviour,
                # allowing extra detail and intentional gaps on the fine mesh.
                face = [slice(None)] * 3
                face[axis] = index
                parent = main_pec[coarse[tuple(face)]]
                if parent.any() and np.any(parent & ~fine_pec[refined[tuple(face)]]):
                    logger.warning(
                        f"Subgrid {fine.name}: main-grid PEC on the inner {normal}{side} face "
                        f"is missing at a coincident {component} edge on the subgrid. "
                        "The fine grid owns this edge. If intended, build the conductor "
                        "on the subgrid too."
                    )
                    return


def _has_dipoles(grid):
    return bool(grid.hertziandipoles or grid.magneticdipoles)


def _has_receivers(grid):
    return any(not getattr(rx, "source_bound", False) for rx in grid.rxs)


def check_hsg_sources(main, fine):
    """Do not drive a Yee component that is absent from the HSG total field.

    In the overlap either grid can contribute. The main source must be
    outside the inner box and the fine source inside the outer box. Test
    the staggered component, not just its integer anchor on a surface.
    """
    pad = fine.n_boundary_cells - fine.s_is_os_sep
    outer_upper = (fine.nx - pad, fine.ny - pad, fine.nz - pad)
    for grid, lower, upper in (
        (main, fine.lower, fine.upper),
        (fine, (pad,) * 3, outer_upper),
    ):
        for family, sources in (
            ("E", grid.hertziandipoles),
            ("H", grid.magneticdipoles),
            ("E", grid.voltagesources),
            ("E", grid.transmissionlines),
            ("E", grid.magneticfrillsources),
            ("E", grid.networkterminals),
        ):
            for source in sources:
                component = family + source.polarisation
                box = yee_box(component, lower, upper)
                inside = all(s.start <= i < s.stop for s, i in zip(box, source.coord))
                if inside != (grid is fine):
                    raise ValueError(
                        f"HSG {fine.name}: {type(source).__name__} on [{grid.name}] at "
                        f"{source.coord} ({component}) is outside its working region. "
                        "Use the fine grid inside the inner surface and the main grid "
                        "outside the outer surface."
                    )


def check_ownership(main, subgrids):
    """Warn on likely mistakes without moving objects or copying materials."""
    for name, step, eligible in (
        ("SrcSteps", main.srcsteps, _has_dipoles),
        ("RxSteps", main.rxsteps, _has_receivers),
    ):
        if np.any(step) and not eligible(main) and any(eligible(sg) for sg in subgrids):
            logger.warning(
                f"{name} has no eligible object on the main grid. "
                "Subgrid objects remain fixed. Use separate scenes to move them."
            )

    main_pec = _pec_flags(main)
    for fine in subgrids:
        _warn_missing_pec(main, fine, main_pec)
