"""Sparse modal source and virtual guide geometry shared by CUDA and Metal."""

import numpy as np


def modal_projections(grid):
    """Collect projections before packing, so overlapping sources share one delta per edge."""
    projections = {}
    for source in grid.eigenmodesources:
        rows, scale = modal_rows(grid, source)
        if len(rows):
            projections[source] = rows, scale
    driven = np.concatenate([rows[:, 0] for rows, _ in projections.values()]) if projections else ()
    return projections, driven


def modal_rows(grid, source):
    """Index the same staggered electric TF/SF sheet as the dense modal kernel.

    The dense update has zero curl coefficient at a held edge. On these edges
    the impressed magnetic jump contributes A / (den * dn) to the solved E
    increment, as in ImpedanceSurfaceSystem.capture_modal_source.
    """
    system = grid.impedance_surfaces
    normal = source.normal_axis
    u, v = source.transverse_axes
    u0, v0 = source.transverse_start
    u1, v1 = source.transverse_stop
    component = system.edge_info[:, 0]
    xyz = system.edge_info[:, 1:4]
    rows = np.flatnonzero(
        (component != normal)
        & (xyz[:, normal] == source.plane_index)
        & (xyz[:, u] >= u0)
        & (xyz[:, u] <= u1 - (component == u))
        & (xyz[:, v] >= v0)
        & (xyz[:, v] <= v1 - (component == v))
    )
    component = component[rows]
    magnetic = 3 - normal - component
    nu, nv = u1 - u0, v1 - v0
    profile = (magnetic * (nu + 1) + xyz[rows, u] - u0) * (nv + 1) + xyz[rows, v] - v0
    areas = np.array([np.prod(np.delete(grid.dl, axis)) for axis in range(3)])
    sign = np.where((component - normal) % 3 == 1, 1, -1)
    scale = sign * system.edge_fraction[rows] * areas[component] * system.edge_runtime[rows, 1]
    return (
        np.column_stack((rows, profile)).astype(np.int32),
        (scale / grid.dl[normal]).astype(system.edge_runtime.dtype),
    )


def aperture_copies(guide, dtype=np.uintp):
    """Return component and flat source/target offsets for each aperture copy.

    Only tangential H samples read by the sparse solve need to be gathered.
    Both signs use the upper padding layer in the auxiliary grid. Normal H
    there is a real Yee sample owned by the regular aperture kernel.
    """
    normal = guide.normal_axis
    length = guide.spec.length_cells
    system = guide.aux_grid.impedance_surfaces
    main_shape = np.asarray(guide.main_grid.size) + 1
    aux_shape = np.asarray(guide.aux_grid.size) + 1
    offset = np.zeros(3, dtype=np.int64)
    offset[list(guide.transverse_axes)] = (guide.u0, guide.v0)

    def offsets(points, magnetic):
        aux = np.ravel_multi_index(points[:, 1:4].T, aux_shape)
        main = np.ravel_multi_index((points[:, 1:4] + offset).T, main_shape)
        source, target = (main, aux) if magnetic else (aux, main)
        return np.column_stack((points[:, 0], source, target)).astype(dtype)

    h = system.h_info
    h = np.unique(h[(h[:, 0] != normal) & (h[:, normal + 1] == length)], axis=0)
    offset[normal] = guide.plane_index - int(guide.direction_sign < 0) - length
    magnetic = offsets(h, True)
    offset[normal] = guide.plane_index - (length if guide.direction_sign > 0 else 0)
    electric = offsets(system.edge_info[guide._impedance_deposit_indices], False)
    return magnetic, electric


def dispersive_rows(guide, dtype=np.uintp):
    """Map each dispersive aperture edge to its auxiliary and main E samples and material."""
    aux = guide.aux_grid
    entries = []
    for component, points, targets, *_ in guide._dispersive_aperture:
        indices = np.ravel_multi_index(points, aux.Ex.shape)
        targets = np.ravel_multi_index(targets, guide.main_grid.Ex.shape)
        ids = aux.ID[(component,) + points]
        entries.append(np.column_stack((np.full_like(ids, component), indices, targets, ids)))
    return np.concatenate(entries).astype(dtype)
