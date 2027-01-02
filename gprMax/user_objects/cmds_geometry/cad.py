"""Insert placed CAD on a Yee lattice, preserving thin sheets as grid faces."""

from copy import deepcopy

import numpy as np

from gprMax.cad import Assembly
from gprMax.cad_materials import assembly_materials
from gprMax.cython.geometry_primitives import (
    build_face_xy,
    build_face_xz,
    build_face_yz,
    build_voxels_from_array,
)
from gprMax.user_objects.user_objects import GeometryUserObject

from .cmds_geometry import (
    geometry_tag_args,
    resolve_geometry_materials,
    validate_geometry_rasterisation,
)


class PlacedCAD(GeometryUserObject):
    """A scene-owned snapshot. Only the grid build needs a voxel representation."""

    hash = "#cad"

    def __init__(self, geometry):
        self.named = isinstance(geometry, Assembly)
        if self.named:
            self.assembly = deepcopy(geometry)
        else:
            self.assembly = Assembly().add(geometry, name="body")
        super().__init__(parts=tuple(self.assembly.parts))

    def declared_geometry_tags(self):
        return tuple(
            tag
            for name, _ in self.assembly.ordered_parts()
            if (tag := self.assembly.metadata.get(name, {}).get("geometry_tag"))
        )

    def build(self, grid):
        """Use global coordinates, including the offset of an auto-translated subgrid."""
        uip = self._create_uip(grid)
        materials = {}
        parts = list(self.assembly.ordered_parts())
        if not parts:
            raise ValueError("No included CAD geometry on the Yee grid")
        for name, body in parts:
            if not body.material_id or body.material_ids is not None:
                raise ValueError(f"Assign a scalar material_id to CAD part {name!r} for FDTD")
            materials[name] = resolve_geometry_materials(grid, [body.material_id], geometry=f"CAD part {name!r}")[0]

        # Rasterize only one bounding box at a time. Paint surfaces last so
        # volume fills cannot erase tangential field constraints on a sheet.
        sheets = {}
        occupied = 0
        # Work in global lattice indices until the cropped array is placed.
        # A rank or subgrid can cover a small part of a large assembly.
        grid_lower = -uip.discretise_point(uip.origin)
        grid_upper = grid_lower + np.asarray(grid.solid.shape)
        is_pec = np.asarray([m.is_pec for m in grid.materials], dtype=np.uint8)
        averagable = np.asarray([m.averagable for m in grid.materials], dtype=np.uint8)
        for name, body in parts:
            tag = self.assembly.metadata.get(name, {}).get("geometry_tag")
            material = materials[name]
            for piece in body.parts():
                lo, hi = (np.asarray(piece.bounds) - uip.origin) / grid.dl
                # Give sheets one neighbouring cell on each side so a face
                # can coincide with the high boundary of the local grid.
                padding = int(piece.dimension == 2)
                lower = np.maximum(grid_lower, np.floor(lo + 1e-9) - padding).astype(int)
                upper = np.minimum(grid_upper, np.ceil(hi - 1e-9) + padding).astype(int)
                if np.any(upper <= lower):
                    continue
                voxels = piece.voxelize(grid.dl, origin=uip.static_position(lower), shape=upper - lower)
                start = lower - grid_lower
                if piece.dimension == 2:
                    for axis, *face in voxels.faces:
                        cell = start + face
                        limit = np.asarray(grid.solid.shape)
                        limit[axis] += 1
                        if np.all(cell >= 0) and np.all(cell < limit):
                            sheets[(axis, *cell)] = material
                    continue
                data = voxels.data
                occupied += np.count_nonzero(data >= 0)
                data[data >= 0] = material.numID
                build_voxels_from_array(
                    *start,
                    0,
                    grid.averagevolumeobjects,
                    is_pec,
                    averagable,
                    data,
                    grid.solid,
                    grid.rigidE,
                    grid.rigidH,
                    grid.ID,
                    *geometry_tag_args(grid, tag),
                )
        _build_sheets(grid, sheets)
        validate_geometry_rasterisation(grid, occupied + len(sheets), geometry=self.params_str())


def _build_sheets(grid, sheets):
    builders = (build_face_yz, build_face_xz, build_face_xy)
    impedance = {}
    for face, material in sheets.items():
        if hasattr(material, "surface_impedance_id"):
            impedance.setdefault(material.surface_impedance_id, []).append(face)
        else:
            axis, i, j, k = face
            builders[axis](i, j, k, material.numID, material.numID, grid.rigidE, grid.rigidH, grid.ID)
    if impedance:
        from gprMax.impedance_traces import register_sheet_faces

        for identifier, faces in impedance.items():
            register_sheet_faces(grid, identifier, faces)


def with_cad_materials(objects, geometry):
    """Seed CSV definitions before sources, giving explicit scene materials precedence."""
    assemblies = (obj.assembly for obj in geometry if isinstance(obj, PlacedCAD))
    return [*objects, *assembly_materials(assemblies, objects)]
