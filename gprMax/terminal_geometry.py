"""Input conventions shared by electric feeds on Yee and DGTD meshes."""

import warnings

import numpy as np


def terminal_geometry(p1, p2, polarisation, gap):
    """Resolve placement precedence before either solver inspects coordinates.

    Named groups fully specify the support. Discard redundant coordinates so
    that studies, refinement pilots and output cannot use a stale location.
    Endpoint order carries the sign, while the axis selects the E component.
    """
    if gap is not None:
        if not isinstance(gap, str) or not gap.strip():
            raise ValueError("gap must name a non-empty DGTD physical group")
        if polarisation is None:
            raise ValueError("A named DGTD gap requires polarisation")
        if p1 is not None or p2 is not None:
            points = " and ".join(name for name, value in (("p1", p1), ("p2", p2)) if value is not None)
            warnings.warn(
                f"gap={gap!r} overrides {points}. Omit {points} when using a named DGTD gap.",
                UserWarning,
                stacklevel=3,
            )
        p1 = p2 = None
    elif p1 is None:
        raise ValueError("A terminal needs p1 or a named DGTD gap")
    elif p2 is not None:
        ends = np.asarray([p1, p2], dtype=float)
        if ends.shape != (2, 3) or not np.all(np.isfinite(ends) | np.isposinf(ends)):
            raise ValueError("Terminal endpoints must be two xyz coordinates in metres")
        axes = np.flatnonzero(ends[0] != ends[1])
        if len(axes) != 1 or not np.isfinite(ends[:, axes[0]]).all():
            raise ValueError("Terminal p1 and p2 must define a nonzero axis-aligned segment")
        direction = "xyz"[axes[0]]
        if polarisation is not None and str(polarisation).lower() != direction:
            raise ValueError("Terminal polarisation must match the p1 to p2 axis")
        polarisation = direction
    if polarisation is None:
        raise ValueError("Terminal polarisation is required unless p1 and p2 define the axis")
    return p1, p2, polarisation


def yee_terminal(obj, uip):
    """Discretise the two vertices, assigning the active edges to one owner."""
    point = uip.resolve_inf_point(obj.point)
    inside, first = uip.check_src_rx_point(point, obj.params_str())
    if obj.p2 is None:
        return point, inside, first, 1
    grid = uip.grid
    _, second = uip.check_point(uip.resolve_inf_point(obj.p2), obj.params_str(), "p2")
    axis = "xyz".index(obj.polarisation.lower())
    span = int(second[axis] - first[axis])
    if not span:
        raise ValueError("Terminal p1 and p2 coincide after snapping to the Yee grid")
    lower = np.minimum(first, second)
    last = np.maximum(first, second)
    last[axis] -= 1
    if getattr(grid, "is_distributed", False) is True:
        # The upper vertex may lie on the next rank. Only the edge indices
        # matter. Check globally so all ranks reject a split terminal.
        lo = grid.get_rank_from_coordinate(grid.local_to_global_coordinate(lower))
        hi = grid.get_rank_from_coordinate(grid.local_to_global_coordinate(last))
        if lo != hi:
            raise ValueError("All electric edges of a terminal must belong to one MPI rank")
        inside = grid.within_bounds(lower)
    if inside:
        # Internal PML slabs can intersect the middle of the path.
        vertex = lower.copy()
        for _ in range(abs(span) + 1):
            if grid.within_pml(vertex):
                raise ValueError("A terminal segment cannot enter a PML")
            vertex[axis] += 1
    return point, inside, lower, span


def terminal_edges(source):
    """Iterate active Yee indices in increasing order, including legacy points."""
    count = abs(getattr(source, "span", 1))
    if count == 1:
        yield source.coord
        return
    coord = np.array(source.coord, copy=True)
    axis = "xyz".index(source.polarisation)
    for _ in range(count):
        yield coord.copy()
        coord[axis] += 1


def edge_view(field, source):
    """Return a writable one-dimensional view of this terminal's E component."""
    indices = list(source.coord)
    axis = "xyz".index(source.polarisation)
    indices[axis] = slice(indices[axis], indices[axis] + abs(source.span))
    return field[tuple(indices)]


def prescribe_voltage(source, field, dl, voltage):
    """Set -sum(E dl) along the path while preserving differences between edges."""
    if abs(source.span) == 1:
        field[source.xcoord, source.ycoord, source.zcoord] = -voltage / (source.span * dl)
    else:
        edges = edge_view(field, source)
        edges += -voltage / (source.span * dl) - edges.mean()


def validate_terminal_edges(grid):
    """Require one unambiguous material and one circuit law per extended feed."""
    sources = grid.voltagesources + grid.transmissionlines + grid.networkterminals
    if not any(abs(getattr(src, "span", 1)) > 1 for src in sources):
        return
    occupied = {}
    for src in sources:
        extended = abs(getattr(src, "span", 1)) > 1
        component = grid.IDlookup["E" + src.polarisation]
        for edge in terminal_edges(src):
            key = (component, *edge)
            if key in occupied and (extended or occupied[key]):
                raise ValueError(
                    "A terminal segment cannot share an electric edge with another feed"
                )
            occupied[key] = extended
        if extended:
            # The common field correction and port de-embedding use one
            # electric coefficient and one gap capacitance for the full path.
            ids = edge_view(grid.ID[component], src)
            if not np.all(ids == ids[0]):
                raise ValueError("All edges of a terminal segment must have the same material")
            material = grid.materials[ids[0]]
            if material.ID == "pec" or not np.isfinite(material.se) or hasattr(material, "poles"):
                raise ValueError("A terminal segment needs active, non-dispersive electric edges")


def write_endpoints(group, source, length):
    """Record snapped physical endpoints relative to the global lower vertex."""
    if not getattr(source, "has_endpoints", False):
        return
    lower = group.attrs["Position"]
    upper = lower.copy()
    upper["xyz".index(source.polarisation)] += length
    group.attrs["P1"], group.attrs["P2"] = (lower, upper) if source.span > 0 else (upper, lower)
    group.attrs["Position"] = (upper + lower) * 0.5
    group.attrs["GapLength"] = length


def device_axis(source):
    """Pack axis, count and orientation in the existing device axis column."""
    span = getattr(source, "span", 1)
    code = "xyz".index(source.polarisation) + 3 * (abs(span) - 1)
    return code if span > 0 else -1 - code
