"""Input conventions shared by electric feeds on Yee and DGTD meshes."""

import warnings
from dataclasses import dataclass

import numpy as np


def terminal_radius(value, gap):
    """Validate the optional DGTD radius before any mesh is built."""
    from numbers import Real

    if isinstance(value, str) and value == "auto":
        return value
    if gap is not None:
        raise ValueError("A named gap defines the full geometry. Omit radius.")
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError("radius must be 'auto' or a positive finite length in metres")
    return float(value)


def terminal_geometry(p1, p2, polarisation, gap):
    """Resolve placement precedence before either solver inspects coordinates.

    Named groups fully specify the support. Discard redundant coordinates so
    that studies, refinement pilots and output cannot use a stale location.
    Endpoint order carries the sign, while the axis selects the E component.
    Leave signed infinities on fixed coordinates to the solver's 2D point
    resolver. Coordinates along the directed segment must be finite.
    """
    if gap is not None:
        if not isinstance(gap, str) or not gap.strip() or "\0" in gap:
            raise ValueError("gap must name a non-empty geometry tag or DGTD physical group")
        if polarisation is None:
            raise ValueError("A named gap requires polarisation")
        if p1 is not None or p2 is not None:
            points = " and ".join(
                name for name, value in (("p1", p1), ("p2", p2)) if value is not None
            )
            warnings.warn(
                f"gap={gap!r} overrides {points}. Omit {points} when using a named gap.",
                UserWarning,
                stacklevel=3,
            )
        p1 = p2 = None
    elif p1 is None:
        raise ValueError("A terminal needs p1 or a named gap")
    elif p2 is not None:
        ends = np.asarray([p1, p2], dtype=float)
        if ends.shape != (2, 3) or np.isnan(ends).any():
            raise ValueError("Terminal endpoints must be two xyz coordinates in metres")
        axes = np.flatnonzero(ends[0] != ends[1])
        if len(axes) != 1 or not np.isfinite(ends[:, axes[0]]).all():
            raise ValueError("Terminal p1 and p2 must define a nonzero axis-aligned segment")
        direction = "xyz"[axes[0]]
        if polarisation is not None and str(polarisation).lower() != direction:
            raise ValueError("Terminal polarisation must match the p1 to p2 axis")
        polarisation = direction
    else:
        # A scalar would otherwise broadcast over the DGTD line's xyz offset.
        point = np.asarray(p1, dtype=float)
        if point.shape != (3,) or np.isnan(point).any():
            raise ValueError("Terminal p1 must be an xyz coordinate in metres")
    if polarisation is None:
        raise ValueError("Terminal polarisation is required unless p1 and p2 define the axis")
    if not isinstance(polarisation, str) or polarisation.lower() not in ("x", "y", "z"):
        raise ValueError("Terminal polarisation must be x, y or z")
    return p1, p2, polarisation.lower()


@dataclass(frozen=True)
class YeeVolume:
    """One current column. Its edge indices are local and its dimensions are global."""

    gap: str
    edges: np.ndarray
    weights: np.ndarray
    bounds: np.ndarray
    centre: np.ndarray
    area: float


def _voxel_edges(cells, axis):
    """Integrate axial Yee basis functions over a connected voxel extrusion."""
    from scipy.ndimage import label

    if not len(cells):
        raise ValueError("No occupied feed voxels in the named gap")
    lo, hi = cells.min(axis=0), cells.max(axis=0)
    span = int(hi[axis] - lo[axis]) + 1
    transverse = np.flatnonzero(np.arange(3) != axis)
    # The same connected set of cells must occur at each axial index.
    # A changing section would create unphysical interior charge without
    # transverse currents. Work on the bounding rectangle of the tag only.
    uv = cells[:, transverse] - lo[transverse]
    section = np.zeros(hi[transverse] - lo[transverse] + 1, dtype=bool)
    section[tuple(uv.T)] = True
    count = int(section.sum())
    if count * span != len(cells) or label(section)[1] != 1:
        raise ValueError(
            "A Yee gap needs one connected constant cross section between its end faces"
        )
    # Each voxel contributes one quarter of its current to each of its
    # four parallel edges. Shared edges receive their combined weight once.
    cross = np.zeros(np.add(section.shape, 1))
    for i in (0, 1):
        for j in (0, 1):
            cross[i : i + section.shape[0], j : j + section.shape[1]] += section
    u, v = np.nonzero(cross)
    edges = np.empty((len(u) * span, 3), dtype=np.int32)
    edges[:, axis] = np.repeat(np.arange(span), len(u))
    edges[:, transverse] = np.tile(np.column_stack((u, v)), (span, 1))
    edges += lo
    return edges, np.tile(cross[u, v] / (4 * count), span), span


def gap_weights(tag_data, tag_names, gap, polarisation):
    """Return axial Yee edges, fractions of total current and length in cells."""
    if gap not in tag_names or gap == "untagged":
        raise ValueError(f"Missing feed tag {gap!r}")
    if polarisation not in ("x", "y", "z"):
        raise ValueError("A named gap requires polarisation x, y or z")
    cells = np.argwhere(tag_data == list(tag_names).index(gap))
    return _voxel_edges(cells, "xyz".index(polarisation))


def terminal_placement(obj, uip):
    """Resolve a point, directed segment or named volume for a Yee terminal."""
    if obj.gap is None:
        return (*yee_terminal(obj, uip), None)

    from gprMax import config

    if config.get_model_config().mode != "3D":
        raise ValueError("A named FDTD gap requires a 3D grid")
    grid = uip.grid
    if grid.geometry_tag_map is None or grid.geometry_tag_registry is None:
        raise ValueError(f"Missing geometry tag for FDTD gap {obj.gap!r}")
    obj.polarisation = obj.polarisation.lower()
    if obj.polarisation not in ("x", "y", "z"):
        raise ValueError("A named gap requires polarisation x, y or z")
    axis = "xyz".index(obj.polarisation)
    tags = grid.geometry_tag_map.data
    names = grid.geometry_tag_registry.names
    if obj.gap not in names or obj.gap == "untagged":
        raise ValueError(f"Missing geometry tag for FDTD gap {obj.gap!r}")
    cells = np.argwhere(tags == grid.geometry_tag_registry.id_for(obj.gap)).astype(np.int32)
    distributed = getattr(grid, "is_distributed", False) is True
    if distributed:
        # Gather only tagged cells, with each negative halo counted by its
        # owner. All ranks must agree about invalid and split terminals.
        owned = cells[np.all(cells >= grid.negative_halo_offset, axis=1)]
        locations = grid.comm.allgather(grid.local_to_global_coordinate(owned))
        cells = np.concatenate(locations)
    edges, weights, span = _voxel_edges(cells, axis)
    first = edges[0].copy()
    size = grid.global_size if distributed else grid.size
    side = np.arange(3) != axis
    if np.any(edges[:, side] <= 0) or np.any(edges[:, side] >= np.asarray(size)[side]):
        raise ValueError(
            f"FDTD gap {obj.gap!r} needs complete transverse current loops inside the domain"
        )
    inside = True
    if distributed:
        if grid.get_rank_from_coordinate(edges.min(0)) != grid.get_rank_from_coordinate(
            edges.max(0)
        ):
            raise ValueError("All electric edges of a volume terminal must belong to one MPI rank")
        edges = grid.global_to_local_coordinate(edges).astype(np.int32)
        inside = grid.within_bounds(edges[0])
    lo, hi = cells.min(axis=0), cells.max(axis=0) + 1
    centre = cells.mean(axis=0) + 0.5
    origin = grid.local_to_global((0, 0, 0)) if hasattr(grid, "local_to_global") else np.zeros(3)
    bounds = origin + np.array([lo, hi]) * grid.dl
    centre = origin + centre * grid.dl
    area = float(len(cells) // span * np.prod(np.asarray(grid.dl)[side]))
    if inside:
        offset = np.eye(3, dtype=np.int32)[axis]
        if any(grid.within_pml(edge) or grid.within_pml(edge + offset) for edge in edges):
            raise ValueError(f"FDTD gap {obj.gap!r} cannot enter a PML")
    volume = YeeVolume(obj.gap, edges, weights, bounds, centre, area)
    return tuple(first * grid.dl), inside, edges[0].copy(), span, volume


def attach_terminal(source, obj, span, volume):
    """Keep the resolved geometry on the run's source, never on the reusable scene."""
    source.span = span
    source.has_endpoints = obj.p2 is not None or volume is not None
    if volume is not None:
        source.gap = volume.gap
        source.volume_edges = volume.edges
        source.volume_weights = volume.weights
        source.volume = volume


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
    if getattr(source, "volume_edges", None) is not None:
        yield from source.volume_edges
        return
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
    if getattr(source, "volume_edges", None) is not None:
        indices = tuple(source.volume_edges.T)
        weights = source.volume_weights
        free = -dl * (weights @ field[indices])
        field[indices] += (free - voltage) / (dl * (weights @ weights)) * weights
    elif abs(source.span) == 1:
        field[source.xcoord, source.ycoord, source.zcoord] = -voltage / (source.span * dl)
    else:
        edges = edge_view(field, source)
        edges += -voltage / (source.span * dl) - edges.mean()


def validate_terminal_edges(grid):
    """Require one unambiguous material and one circuit law per extended feed."""
    sources = grid.voltagesources + grid.transmissionlines + grid.networkterminals
    if not any(abs(getattr(src, "span", 1)) > 1 or hasattr(src, "volume_edges") for src in sources):
        return
    occupied = {}
    for src in sources:
        volume = getattr(src, "volume_edges", None)
        extended = abs(getattr(src, "span", 1)) > 1 or volume is not None
        component = grid.IDlookup["E" + src.polarisation]
        for edge in terminal_edges(src):
            key = (component, *edge)
            if key in occupied and (extended or occupied[key]):
                raise ValueError(
                    "A terminal segment or volume cannot share an electric edge with another feed"
                )
            occupied[key] = extended
        if extended:
            # The common field correction and port de-embedding use one
            # electric coefficient and one gap capacitance for the full path.
            ids = (
                grid.ID[component][tuple(volume.T)]
                if volume is not None
                else edge_view(grid.ID[component], src)
            )
            if not np.all(ids == ids[0]):
                raise ValueError(
                    "All edges of a terminal segment or volume must have the same material"
                )
            material = grid.materials[ids[0]]
            if material.ID == "pec" or not np.isfinite(material.se) or hasattr(material, "poles"):
                raise ValueError(
                    "A terminal segment or volume needs active, non-dispersive electric edges"
                )
            if volume is not None:
                for dipole in grid.hertziandipoles:
                    if dipole.polarisation == src.polarisation and np.any(
                        np.all(volume == dipole.coord, axis=1)
                    ):
                        raise ValueError(
                            "A volume terminal cannot share an electric edge with a dipole"
                        )


def gap_endpoints(centre, bounds, axis):
    """Project the feed centroid onto both axial limits in positive current order."""
    endpoints = np.tile(centre, (2, 1))
    endpoints[:, axis] = bounds[:, axis]
    return endpoints


def write_endpoints(group, source, length):
    """Record snapped physical endpoints relative to the global lower vertex."""
    if not getattr(source, "has_endpoints", False):
        return
    volume = getattr(source, "volume", None)
    if volume is not None:
        axis = "xyz".index(source.polarisation)
        endpoints = gap_endpoints(volume.centre, volume.bounds, axis)
        group.attrs.update(
            FeedModel="voxel",
            GapVolumeGroup=volume.gap,
            FeedArea=volume.area,
            FeedBounds=volume.bounds,
            Position=volume.centre,
            GapLength=length,
            P1=endpoints[0],
            P2=endpoints[1],
            FeedEdgeCount=len(volume.edges),
        )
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
