"""Rasterize placed CAD volumes and zero-thickness sheets on a Cartesian grid."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..assembly import Assembly
from .voxeliser import (
    GridSpec,
    make_grid_from_bbox,
    voxelise_solid_scanline,
    world_to_voxel_coords,
)


@dataclass(frozen=True)
class Voxels:
    """Cell labels in xyz order, with -1 for background and a separate sheet map.

    Face keys are (normal axis, i, j, k). Both maps index the same list
    of material IDs, falling back to part names on unassigned geometry.
    """

    data: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    materials: tuple[str, ...]
    faces: dict
    markers: dict

    def write_hdf5(self, path, *, material_database=None):
        """Write volume labels and material keys, preserving the global origin."""
        from gprMax.toolboxes.GeometryImport.common import write_geometry_hdf5

        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        if self.faces:
            raise ValueError("Cell-only HDF5 cannot represent sheets. Add the CAD geometry directly to the scene.")
        write_geometry_hdf5(
            path,
            self.data,
            self.spacing,
            origin=self.origin,
            material_keys=self.materials,
            material_database=material_database,
        )
        return path

    def show(self, *, ax=None):
        """Display occupied cells and sheet faces using global coordinates."""
        from ..visualization import show_voxels

        return show_voxels(self, ax=ax)


def grid_for(bounds, resolution, origin=None, shape=None):
    """Choose a tightly enclosing grid or respect an explicit lattice origin."""
    spacing = np.asarray(resolution, dtype=float)
    if spacing.ndim == 0:
        spacing = np.repeat(spacing, 3)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Expected one or three positive finite cell sizes in metres")
    lower, upper = np.asarray(bounds)
    if origin is None:
        spec = make_grid_from_bbox(lower, upper, dx=spacing[0], dy=spacing[1], dz=spacing[2], pad=0)
        if shape is None:
            return spec
        origin = spec.origin_world
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite xyz grid origin in metres")
    if shape is None:
        shape = np.maximum(1, np.ceil((upper - origin) / spacing - 1e-9)).astype(int)
    cells = np.asarray(shape)
    if cells.shape != (3,) or cells.dtype.kind not in "iu" or np.any(cells <= 0):
        raise ValueError("Expected three positive grid sizes in cells")
    return GridSpec(origin, spacing, cells)


def _sheet_faces(points, triangles, sizes):
    """Intersect dual grid edges with each triangle and return crossed cell faces.

    A Yee face normal to x is sampled at (i, j+1/2, k+1/2). Project
    onto each coordinate plane so that tilted sheets form staircases.
    """
    for triangle in points[triangles]:
        a, b, c = triangle
        u, v = b - a, c - a
        normal = np.cross(u, v)
        for axis in np.flatnonzero(abs(normal) > 1e-12 * np.linalg.norm(normal)):
            j, k = (axis + 1) % 3, (axis + 2) % 3
            lo = np.maximum(0, np.ceil(triangle.min(axis=0) - 0.5 - 1e-9).astype(int))
            hi = np.minimum(sizes, np.floor(triangle.max(axis=0) + 0.5 + 1e-9).astype(int))
            if hi[j] <= lo[j] or hi[k] <= lo[k]:
                continue
            y = np.arange(lo[k], hi[k]) + 0.5 - a[k]
            for row in range(lo[j], hi[j]):
                x = row + 0.5 - a[j]
                s = (x * v[k] - y * v[j]) / normal[axis]
                t = (u[j] * y - u[k] * x) / normal[axis]
                inside = (s >= -1e-10) & (t >= -1e-10) & (s + t <= 1 + 1e-10)
                location = a[axis] + s * u[axis] + t * v[axis]
                for col in np.flatnonzero(inside):
                    level = int(np.floor(location[col] + 0.5 + 1e-10))
                    if 0 <= level <= sizes[axis]:
                        cell = [0, 0, 0]
                        cell[axis], cell[j], cell[k] = level, row, int(col + lo[k])
                        yield (int(axis), *cell)


def tessellate_for_grid(shape, spacing, *, deflection=None, angle=0.1, relative=False):
    """Use one surface approximation for direct placement and STEP conversion."""
    from ..query import tessellate

    if deflection is None:
        deflection = 0.1 * min(spacing)
        if relative:
            from .. import occ

            deflection /= np.ptp(occ.bounds(shape), axis=0).max() * 1e-3
    return tessellate(shape, deflection, angle, relative=relative)


def voxelize(geometry, resolution, *, origin=None, shape=None, supersample=1):
    """Sample exact bodies after placement. A supplied grid clips the result."""
    if not isinstance(supersample, int) or supersample < 1:
        raise ValueError("supersample must be a positive integer")
    assembly = geometry if isinstance(geometry, Assembly) else Assembly().add(geometry, name="body")
    parts = list(assembly.ordered_parts())
    if not parts:
        raise ValueError("No included CAD geometry to voxelize")
    boxes = np.array([part.bounds for _, part in parts])
    grid = grid_for((boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)), resolution, origin, shape)
    labels = np.full(tuple(grid.nxyz), -1, dtype=np.int32)
    materials, faces = {}, {}
    for name, body in parts:
        key = body.material_id or name
        index = materials.setdefault(key, len(materials))
        for piece in body.parts():
            vertices, triangles = tessellate_for_grid(piece.shape(), grid.dxyz_world)
            points = world_to_voxel_coords(vertices, grid)
            if piece.dimension == 2:
                for face in _sheet_faces(points, triangles, grid.nxyz):
                    faces[face] = index
                continue
            # Limit the temporary mask to this body's intersection with the grid.
            start = np.maximum(0, np.floor(points.min(axis=0) + 1e-9).astype(int))
            stop = np.minimum(grid.nxyz, np.ceil(points.max(axis=0) - 1e-9).astype(int))
            if np.any(stop <= start):
                continue
            mask = voxelise_solid_scanline(points - start, triangles, tuple(stop - start), supersample=supersample)
            block = labels[tuple(map(slice, start, stop))]
            block[mask] = index
    markers = {
        name: tuple(np.mean(assembly[name].bounds, axis=0))
        for name, record in assembly.metadata.items()
        if record.get("marker")
    }
    return Voxels(labels, grid.origin_world, grid.dxyz_world, tuple(materials), faces, markers)
