# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Generic

import h5py
import numpy as np

from gprMax.grid.coordinates import world_position
from tqdm import tqdm

from gprMax import config
from gprMax._version import __version__
from gprMax.geometry_outputs.grid_view import GridType, GridView, MPIGridView
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.impedance_surfaces import (
    impedance_marker_id,
    surface_impedance_model_to_geometry_metadata,
)
from gprMax.material_database import (
    create_database_document,
    make_database_id,
    material_to_database_entry,
    write_database,
)
from gprMax.materials import Material

if TYPE_CHECKING:
    from gprMax.grid.mpi_grid import MPIGrid


class GeometryObject(Generic[GridType]):
    """Geometry objects to be written to file."""

    @property
    def GRID_VIEW_TYPE(self) -> type[GridView]:
        return GridView

    def __init__(
        self, grid: GridType, xs: int, ys: int, zs: int, xf: int, yf: int, zf: int, filename: str
    ):
        """
        Args:
            xs, xf, ys, yf, zs, zf: ints for extent of the volume in cells.
            filename: string for filename.
        """
        self.grid_view = self.GRID_VIEW_TYPE(grid, xs, ys, zs, xf, yf, zf)

        # Set filenames
        parts = config.sim_config.input_file_path.with_suffix("").parts
        self.filename = Path(*parts[:-1], filename)
        if self.filename.suffix.lower() == ".h5":
            self.filename_hdf5 = self.filename.with_suffix(".h5")
        else:
            self.filename_hdf5 = self.filename.with_name(self.filename.name + ".h5")
        database_id = make_database_id(f"{self.filename.name}_materials", prefix="geometry")
        self.filename_materials = self.filename.parent / f"{database_id}.json"

        # Sizes of arrays to write necessary to update progress bar
        self.solidsize = (float)(np.prod(self.grid_view.size) * np.dtype(np.uint32).itemsize)
        self.rigidsize = (float)(18 * np.prod(self.grid_view.size) * np.dtype(np.int8).itemsize)
        self.IDsize = (float)(6 * np.prod(self.grid_view.size + 1) * np.dtype(np.uint32).itemsize)
        self._base_datawritesize = self.solidsize + self.rigidsize + self.IDsize

    @property
    def datawritesize(self):
        tag_size = 0
        if getattr(self.grid, "geometry_tag_map", None) is not None:
            tag_size = float(
                np.prod(self.grid_view.size) * self.grid.geometry_tag_map.data.dtype.itemsize
            )
        return self._base_datawritesize + tag_size

    @property
    def grid(self) -> GridType:
        return self.grid_view.grid

    def write_metadata(self, file_handler: h5py.File, title: str):
        file_handler.attrs["gprMax"] = __version__
        file_handler.attrs["Title"] = title
        start = getattr(self.grid_view, "global_start", self.grid_view.start)
        file_handler.attrs["origin_xyz"] = world_position(self.grid, start)
        file_handler.attrs["dx_dy_dz"] = (self.grid.dx, self.grid.dy, self.grid.dz)

    @staticmethod
    def _material_keys(materials):
        """Generate unique schema-safe keys while retaining original IDs."""

        if len(materials) > np.iinfo(np.int16).max + 1:
            raise ValueError("Geometry-object export supports at most 32768 distinct materials")
        keys = []
        for index, material in enumerate(materials):
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", material.ID).strip("_.-") or "material"
            if not slug[0].isalpha():
                slug = f"m_{slug}"
            keys.append(f"material_{index:03d}_{slug}")
        return keys

    def _sheet_rows(self):
        """Crop sheet faces and add their model keys to the export catalogue.

        A sheet occupies a face, so neither adjacent solid need reference
        its material. Keep those extra keys local to this geometry file.
        """
        sheets = getattr(self.grid, "impedance_sheets", {})
        if not sheets:
            return None
        view = self.grid_view
        materials = list(view.materials)
        markers = {model: numid for numid, model in self.grid.impedance_marker_models.items()}
        keys = {
            material.surface_impedance_id: i
            for i, material in enumerate(view.materials)
            if hasattr(material, "surface_impedance_id")
        }
        rows = []
        for (axis, *point), model in sorted(sheets.items()):
            # The upper normal face is a valid node. The two transverse
            # indices address cells and exclude the upper boundary.
            if any(
                coord < view.start[d] or coord >= view.stop[d] + (d == axis)
                for d, coord in enumerate(point)
            ):
                continue
            if model not in keys:
                keys[model] = len(materials)
                materials.append(self.grid.materials[markers[model]])
            rows.append((axis, *(point - view.start), keys[model]))
        if not rows:
            return None
        view.materials = np.asarray(materials, dtype=object)
        return np.asarray(rows, dtype=np.int32)

    def _material_document(self, keys):
        database_id = self.filename_materials.stem
        entries = {}
        key_by_id = {material.ID: key for key, material in zip(keys, self.grid_view.materials)}
        for key, material in zip(keys, self.grid_view.materials):
            # Database keys, not rank-local numeric IDs, retain tensor order
            # after cropping, MPI export, and namespaced geometry imports.
            entry = dict(material_to_database_entry(material, directional_keys=key_by_id))
            metadata = dict(entry.get("metadata", {}))
            metadata["original_id"] = material.ID
            surface_model_id = getattr(material, "surface_impedance_id", None)
            if surface_model_id is not None:
                if material.ID != impedance_marker_id(surface_model_id):
                    raise ValueError(
                        f"surface-impedance marker {material.ID!r} does not match model "
                        f"{surface_model_id!r}"
                    )
                model = self.grid.surface_impedance_models.get(surface_model_id)
                if model is None:
                    raise ValueError(
                        f"surface-impedance model {surface_model_id!r} is missing from the grid"
                    )
                metadata["surface_impedance_model"] = (
                    surface_impedance_model_to_geometry_metadata(model)
                )
            impedance_role = getattr(material, "impedance_role", None)
            if impedance_role is not None:
                metadata["impedance_private_role"] = impedance_role
            provenance = getattr(material, "database_provenance", None)
            if provenance is not None:
                metadata["source_database"] = provenance
            entry["metadata"] = metadata
            entries[key] = entry
        return create_database_document(
            database_id,
            entries,
            name=f"Materials for geometry object {self.filename_hdf5.name}",
            description="Generated by #geometry_objects_write; material keys match /material_keys in the HDF5 file.",
        )

    def write_hdf5(self, title: str, pbar: tqdm):
        """Writes a geometry objects file in HDF5 format.

        Args:
            G: FDTDGrid class describing a grid in a model.
            pbar: Progress bar class instance.
        """

        self.grid_view.initialise_materials(include_solid=True)
        sheet_rows = self._sheet_rows()
        material_keys = self._material_keys(self.grid_view.materials)

        ID = self.grid_view.get_ID()
        data = self.grid_view.get_solid()
        rigidE = self.grid_view.get_rigidE()
        rigidH = self.grid_view.get_rigidH()
        tag_data = (
            self.grid_view.get_geometry_tags()
            if getattr(self.grid, "geometry_tag_map", None) is not None
            else None
        )

        ID = self.grid_view.map_to_view_materials(ID)
        data = self.grid_view.map_to_view_materials(data).astype(np.int16)

        with h5py.File(self.filename_hdf5, "w") as fdata:
            self.write_metadata(fdata, title)

            fdata["/data"] = data
            pbar.update(self.solidsize)

            fdata["/rigidE"] = rigidE
            fdata["/rigidH"] = rigidH
            pbar.update(self.rigidsize)

            fdata["/ID"] = ID
            pbar.update(self.IDsize)

            if sheet_rows is not None:
                fdata["/impedance_sheets"] = sheet_rows
                fdata.attrs["ImpedanceSheetsSchemaVersion"] = 1

            if tag_data is not None:
                fdata["/tag_data"] = tag_data
                fdata.create_dataset(
                    "/tag_names",
                    data=np.asarray(self.grid.geometry_tag_registry.names, dtype="S"),
                )
                fdata.attrs["GeometryTagsSchemaVersion"] = 1
                pbar.update(tag_data.nbytes)

            fdata.create_dataset("/material_keys", data=np.asarray(material_keys, dtype="S"))
            fdata.attrs["MaterialDatabase"] = self.filename_materials.stem
            fdata.attrs["MaterialDatabaseSchemaVersion"] = 1
            if any(
                hasattr(material, "surface_impedance_id")
                for material in self.grid_view.materials
            ):
                fdata.attrs["ContainsSurfaceImpedance"] = 1

        write_database(self.filename_materials, self._material_document(material_keys))


class MPIGeometryObject(GeometryObject["MPIGrid"]):
    @property
    def GRID_VIEW_TYPE(self) -> type[MPIGridView]:
        return MPIGridView

    def _merge_negative_rigid_halos(
        self, output: np.ndarray, grid_array: np.ndarray, tag_base: int
    ) -> np.ndarray:
        """Merge rigid flags built in a neighbour's negative cell halo.

        Geometry primitives are built independently on every MPI rank. An
        object exactly on an internal rank face can therefore set one of the
        redundant rigid markers in the upper rank's negative halo, while the
        corresponding cell is written to HDF5 by the lower rank. Component
        IDs already have node ownership rules; cell-based rigid arrays need
        a one-plane bitwise union of volume and explicit edge claims before
        their non-overlapping write.
        """
        from gprMax.mpi_support import require_mpi

        MPI = require_mpi("distributed geometry-object output")
        for dimension in range(3):
            negative, positive = self.grid_view.comm.Shift(dimension, 1)
            send_plane = None
            if negative != MPI.PROC_NULL:
                spatial = [self.grid_view.getter_slice(axis) for axis in range(3)]
                start = self.grid_view.start[dimension] - self.grid_view.step[dimension]
                spatial[dimension] = slice(start, start + 1)
                send_plane = np.ascontiguousarray(grid_array[(..., *spatial)])

            received = self.grid_view.comm.sendrecv(
                sendobj=send_plane,
                dest=negative,
                sendtag=tag_base + dimension,
                source=positive,
                recvtag=tag_base + dimension,
            )
            if received is not None:
                target = [slice(None)] * output.ndim
                target[output.ndim - 3 + dimension] = slice(-1, None)
                np.bitwise_or(output[tuple(target)], received, out=output[tuple(target)])

        return output

    def write_hdf5(self, title: str, pbar: tqdm):
        """Writes a geometry objects file in HDF5 format.

        Args:
            G: FDTDGrid class describing a grid in a model.
            pbar: Progress bar class instance.
        """
        assert isinstance(self.grid_view, self.GRID_VIEW_TYPE)

        self.grid_view.initialise_materials(include_solid=True)
        # The full catalogue is coordinator-owned. Every collective writer
        # needs the same compact keys, not a duplicate catalogue of objects.
        material_count = self.grid_view.comm.bcast(
            len(self.grid_view.materials) if self.grid_view.comm.rank == 0 else None, root=0
        )
        if material_count > np.iinfo(np.int16).max + 1:
            raise ValueError("Geometry-object export supports at most 32768 distinct materials")
        material_keys = self.grid_view.comm.bcast(
            self._material_keys(self.grid_view.materials)
            if self.grid_view.comm.rank == 0
            else None,
            root=0,
        )
        contains_surface_impedance = self.grid_view.comm.bcast(
            any(
                hasattr(material, "surface_impedance_id")
                for material in self.grid_view.materials
            )
            if self.grid_view.comm.rank == 0
            else None,
            root=0,
        )

        ID = self.grid_view.get_ID()
        data = self.grid_view.get_solid()
        rigidE = self.grid_view.get_rigidE()
        rigidH = self.grid_view.get_rigidH()
        tag_data = (
            self.grid_view.get_geometry_tags()
            if getattr(self.grid, "geometry_tag_map", None) is not None
            else None
        )

        rigidE = self._merge_negative_rigid_halos(rigidE, self.grid.rigidE, 4100)
        rigidH = self._merge_negative_rigid_halos(rigidH, self.grid.rigidH, 4200)

        ID = self.grid_view.map_to_view_materials(ID)
        data = self.grid_view.map_to_view_materials(data).astype(np.int16)

        with h5py.File(self.filename_hdf5, "w", driver="mpio", comm=self.grid_view.comm) as fdata:
            self.write_metadata(fdata, title)

            dset_slice = self.grid_view.get_3d_output_slice()

            dset = fdata.create_dataset("/data", self.grid_view.global_size, dtype=data.dtype)
            dset[dset_slice] = data
            pbar.update(self.solidsize)

            rigid_E_dataset = fdata.create_dataset(
                "/rigidE", (12, *self.grid_view.global_size), dtype=rigidE.dtype
            )
            rigid_E_dataset[:, dset_slice[0], dset_slice[1], dset_slice[2]] = rigidE

            rigid_H_dataset = fdata.create_dataset(
                "/rigidH", (6, *self.grid_view.global_size), dtype=rigidH.dtype
            )
            rigid_H_dataset[:, dset_slice[0], dset_slice[1], dset_slice[2]] = rigidH
            pbar.update(self.rigidsize)

            dset_slice = self.grid_view.get_3d_output_slice(upper_bound_exclusive=False)

            dset = fdata.create_dataset(
                "/ID", (6, *(self.grid_view.global_size + 1)), dtype=ID.dtype
            )
            dset[:, dset_slice[0], dset_slice[1], dset_slice[2]] = ID
            pbar.update(self.IDsize)

            if tag_data is not None:
                tag_slice = self.grid_view.get_3d_output_slice()
                tag_dataset = fdata.create_dataset(
                    "/tag_data", self.grid_view.global_size, dtype=tag_data.dtype
                )
                tag_dataset[tag_slice] = tag_data
                fdata.create_dataset(
                    "/tag_names",
                    data=np.asarray(self.grid.geometry_tag_registry.names, dtype="S"),
                )
                fdata.attrs["GeometryTagsSchemaVersion"] = 1
                pbar.update(tag_data.nbytes)

            fdata.create_dataset("/material_keys", data=np.asarray(material_keys, dtype="S"))
            fdata.attrs["MaterialDatabase"] = self.filename_materials.stem
            fdata.attrs["MaterialDatabaseSchemaVersion"] = 1
            if contains_surface_impedance:
                fdata.attrs["ContainsSurfaceImpedance"] = 1

        if self.grid_view.comm.rank == 0:
            write_database(self.filename_materials, self._material_document(material_keys))
