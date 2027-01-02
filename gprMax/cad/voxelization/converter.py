# Copyright (C) 2026: The University of Edinburgh, United Kingdom
#
# This file is part of gprMax and is distributed under the GNU General Public
# License, version 3 or (at your option) any later version.
#
# The STEP conversion workflow is derived from STEP-to-gprMax, originally
# developed by Mahdee Abir and distributed under the MIT License. See
# gprMax/cad/third_party/STEP-to-gprMax-LICENSE.txt.

"""Coordinate STEP parsing, component voxelisation and geometry-file output.

The parser supplies placed CAD components and tessellations; assignment CSVs
select solids and give overlap priorities, materials and tags. Voxelisation
first records component ownership, then maps that result to material indices
and independent geometry tags. Reference geometry and marker coordinates are
written separately from the material cell volume.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from gprMax.material_database import create_database_document, write_database
from gprMax.toolboxes.GeometryImport.common import (
    build_tag_volume,
    unique_normalised_tags,
    validate_material_assignment_entries,
    validate_material_assignment_name,
    write_geometry_hdf5,
)

from ..io.assignments import (
    MATERIAL_COLUMNS,
    Assignment,
    MaterialSeed,
    read_assignments,
)
from .grouping import suggest_material_groups
from .markers import classify_marker_name, marker_record
from .voxeliser import TriangleMesh, resolve_sweep_axis, voxelise_material_grid


@dataclass(frozen=True)
class ConversionConfig:
    """Controls for parsing, tessellating and voxelising a STEP file.

    ``voxel_size`` is ordered x, y, z and the conversion workflow expects
    metres. The STEP reader applies the file units and instance locations.
    ``pad_cells`` counts whole cells on each side. If linear deflection is
    omitted, the surface tolerance is one tenth of the smallest voxel size.

    ``rotate_deg`` rotates the whole STEP model before voxelisation, by angles
    in degrees about the fixed x, y and z axes through a pivot. The rotations
    are applied in ``rotate_order`` (by default x first, then y, then z). The
    default pivot is the global origin. Use ``rotate_about="bbox"`` to rotate
    about the whole assembly centre. Translation in metres follows rotation.
    """

    voxel_size: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)
    pad_cells: int = 2
    supersample: int = 1
    sweep_axis: str = "auto"
    merge_mode: str = "priority"
    preserve_thin_features: bool = True
    material_grouping: str = "exact"
    grouping_relative_tolerance: float = 0.01
    linear_deflection: float | None = None
    angular_deflection: float = 0.1
    relative_deflection: bool = False
    rotate_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotate_about: str = "origin"
    rotate_order: str = "xyz"
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if (
            len(self.voxel_size) != 3
            or not np.isfinite(self.voxel_size).all()
            or any(value <= 0 for value in self.voxel_size)
        ):
            raise ValueError("voxel_size must contain three positive values")
        if self.pad_cells < 0:
            raise ValueError("pad_cells must be non-negative")
        if self.supersample < 1:
            raise ValueError("supersample must be at least one")
        if self.sweep_axis not in {"auto", "x", "y", "z"}:
            raise ValueError("sweep_axis must be auto, x, y, or z")
        if self.merge_mode not in {"priority", "first_wins", "last_wins"}:
            raise ValueError("merge_mode must be priority, first_wins, or last_wins")
        if self.material_grouping not in {"none", "exact", "similar"}:
            raise ValueError("material_grouping must be none, exact, or similar")
        if not 0 < self.grouping_relative_tolerance < 1:
            raise ValueError("grouping_relative_tolerance must be between zero and one")
        if len(self.translation) != 3 or not np.isfinite(self.translation).all():
            raise ValueError("translation must contain three finite distances in metres")
        if len(self.rotate_deg) != 3 or not np.isfinite(self.rotate_deg).all():
            raise ValueError("rotate_deg must contain three finite angles")
        if self.rotate_about not in {"bbox", "origin"}:
            raise ValueError("rotate_about must be bbox or origin")
        if sorted(self.rotate_order) != ["x", "y", "z"]:
            raise ValueError("rotate_order must be an ordering of x, y and z, such as xyz")


@dataclass(frozen=True)
class ConversionResult:
    """Files and grid metadata produced by :func:`convert_step`."""

    geometry_file: Path
    materials_file: Path
    manifest_file: Path
    markers_file: Path
    vtk_file: Path | None
    reference_geometry_cad_file: Path | None
    shape: tuple[int, int, int]
    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]
    component_cell_counts: dict[str, int]


def inspect_step(step_file: str | Path, config: ConversionConfig | None = None):
    """Parse *step_file* and return its OpenCascade-backed component records."""
    step_file = Path(step_file).expanduser().resolve()
    if not step_file.is_file():
        raise FileNotFoundError(step_file)
    config = config or ConversionConfig()
    from .. import occ
    from ..io import step_parser
    from ..transforms import pivot, rotation_matrix

    parts = step_parser.placed_parts(str(step_file))
    matrix = rotation_matrix(angles=config.rotate_deg, order=config.rotate_order)
    centre = pivot(config.rotate_about, occ.bounds(occ.compound(p.shape for p in parts)))
    offset = centre - matrix @ centre + 1000 * np.asarray(config.translation)
    for part in parts:
        part.shape = occ.transform(part.shape, matrix, offset)
        step_parser.attach_metrics(part)
    return parts


def _component_records(parts: Sequence[Any]) -> list[dict[str, Any]]:
    records = []
    for part in parts:
        cad = dict(getattr(part, "cad", None) or {})
        volume = float(cad.get("vol_m3") or 0.0)
        records.append(
            {
                "uid": int(part.uid),
                "name": str(part.name),
                "raw_step_name": getattr(part, "raw_step_name", None),
                "name_source": getattr(part, "name_source", None),
                "name_confidence": getattr(part, "name_confidence", None),
                "step_entity_id": getattr(part, "step_entity_id", None),
                "is_solid": volume > 0.0,
                "volume_m3": volume,
                "surface_area_m2": cad.get("area_m2"),
                "bbox_xyzxyz_m": cad.get("bbox_xyzxyz"),
                "bbox_dimensions_m": cad.get("bbox_dims_xyz"),
            }
        )
    return records


def write_material_template(
    step_file: str | Path,
    csv_file: str | Path,
    config: ConversionConfig | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Create an editable part-to-material CSV for a STEP assembly."""
    csv_file = Path(csv_file)
    if csv_file.exists() and not overwrite:
        raise FileExistsError(csv_file)

    config = config or ConversionConfig()
    parts = inspect_step(step_file, config)
    part_by_name = {str(part.name): part for part in parts}
    groups = suggest_material_groups(
        parts,
        mode=config.material_grouping,
        relative_tolerance=config.grouping_relative_tolerance,
    )

    csv_file.parent.mkdir(parents=True, exist_ok=True)
    with csv_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MATERIAL_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for group in groups:
            members = [part_by_name[name] for name in group.part_names]
            is_solid = all(float(part.cad.get("vol_m3") or 0.0) > 0.0 for part in members)
            is_marker = any(classify_marker_name(part.name) is not None for part in members)
            writer.writerow(
                {
                    "group_id": group.identifier,
                    "group_confidence": group.confidence,
                    "similar_group": group.similar_group,
                    "part_count": len(group.part_names),
                    "part_names": "|".join(group.part_names),
                    "include": "y" if is_solid and not is_marker else "n",
                    "priority": group.priority if is_solid else 0,
                    "material_name": "",
                    "geometry_tag": "",
                    "relative_permittivity": "",
                    "conductivity": "",
                    "relative_permeability": 1,
                    "magnetic_loss": 0,
                }
            )
    return csv_file


def _material_key(index: int, name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_.-") or "material"
    if not slug[0].isalpha():
        slug = f"m_{slug}"
    return f"material_{index:03d}_{slug}"


def _write_material_database(path: Path, materials: Sequence[MaterialSeed]) -> list[str]:
    """Write a material database once, preserving later user edits.

    STEP carries geometry and names but not the constitutive data needed by
    gprMax. The assignment CSV can seed constant values, while the generated
    JSON is the authoritative runtime database and may subsequently be edited
    to add dispersion or richer metadata.
    """

    for material in materials:
        validate_material_assignment_name(material.name)
    keys = [_material_key(index, material.name) for index, material in enumerate(materials)]
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Existing material database {path} is invalid JSON: {exc.msg}") from exc
        if existing.get("database", {}).get("id") != path.stem:
            raise ValueError(f"Existing material database {path} has the wrong database ID")
        existing_materials = existing.get("materials")
        if not isinstance(existing_materials, dict) or list(existing_materials) != keys:
            raise ValueError(
                f"Existing material database {path} has material keys that do not match the "
                "STEP assignments; move it aside before converting the changed geometry"
            )
        validate_material_assignment_entries(existing_materials)
        return keys

    entries = {}
    for key, material in zip(keys, materials):
        # JSON has no portable representation for infinity. gprMax material
        # databases use the explicit string ``"inf"`` for ideal electric or
        # magnetic conductivity, matching material_to_database_entry().
        electric_conductivity = "inf" if material.se is not None and np.isposinf(material.se) else material.se
        magnetic_conductivity = "inf" if material.sm is not None and np.isposinf(material.sm) else material.sm
        entries[key] = {
            "name": material.name,
            "model": "constant",
            "base": {
                "relative_permittivity": material.er,
                "electric_conductivity_s_per_m": electric_conductivity,
                "relative_permeability": material.mr,
                "magnetic_conductivity_s_per_m": magnetic_conductivity,
            },
            "metadata": {
                "original_id": material.name,
                "source": "CAD voxelization material assignment CSV",
            },
        }
    write_database(
        path,
        create_database_document(
            path.stem,
            entries,
            name="CAD voxelization material assignments",
            description="Material order is fixed by /material_keys in geometry.h5.",
        ),
    )
    return keys


def convert_step(
    step_file: str | Path,
    materials_csv: str | Path | None,
    output_dir: str | Path,
    config: ConversionConfig | None = None,
    *,
    write_vtk: bool = False,
) -> ConversionResult:
    """Convert assigned solids to HDF5 geometry and optional VTK previews.

    Components retain separate indices through overlap resolution, even when
    their material assignments are identical. The HDF5 cell array stores
    compact material indices, while the VTK preview stores component IDs.
    Open/zero-volume reference geometry and named markers are not painted
    as solids. Output grid shape is x, y, z; origin is the CAD-space lower
    corner and spacing is in metres for the normal metre-import workflow.
    """
    config = config or ConversionConfig()
    step_file = Path(step_file).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    parts = inspect_step(step_file, config)
    from ..io import step_parser

    if materials_csv is not None:
        assignments = read_assignments(Path(materials_csv).expanduser().resolve())
    else:
        assignments = {}
        for index, part in enumerate(parts):
            solid = float(part.cad.get("vol_m3") or 0.0) > 0 and not classify_marker_name(part.name)
            seed = MaterialSeed(part.name, None, None, None, None) if solid else None
            assignments[part.name] = Assignment(solid, index, seed)
    part_names = {part.name for part in parts}
    unknown = set(assignments) - part_names
    missing = part_names - set(assignments)
    if unknown or missing:
        raise ValueError(
            f"Material CSV does not match STEP components; unknown={sorted(unknown)}, " f"missing={sorted(missing)}"
        )

    selected = [part for part in parts if assignments[part.name].include]
    if not selected:
        raise ValueError("No components have include=y")
    selected_markers = [part.name for part in selected if classify_marker_name(part.name) is not None]
    if selected_markers:
        raise ValueError(
            "CAD source/receiver/port markers are non-physical and must use include=n: " + ", ".join(selected_markers)
        )
    surfaces = [part.name for part in selected if float(part.cad.get("vol_m3") or 0.0) <= 0.0]
    if surfaces:
        raise ValueError(
            "Open or zero-volume surfaces cannot be solid-voxelised; set include=n for " + ", ".join(surfaces)
        )

    material_indices: dict[MaterialSeed, int] = {}
    materials: list[MaterialSeed] = []
    component_material_ids: list[int] = []
    default_component_tags = unique_normalised_tags([str(part.name) for part in selected])
    component_tags: list[str] = []
    meshes = []
    from .grid import tessellate_for_grid

    def triangles_in_metres(part):
        if part.cad["topology_counts"]["faces"] == 0:
            points = np.asarray(step_parser.topology_vertices(part.shape), dtype=float)
            return points / 1000, np.empty((0, 3), dtype=np.int32)
        return tessellate_for_grid(
            part.shape,
            config.voxel_size,
            deflection=config.linear_deflection,
            angle=config.angular_deflection,
            relative=config.relative_deflection,
        )

    reference_parts = [
        part
        for part in parts
        if float(part.cad.get("vol_m3") or 0.0) <= 0.0 or classify_marker_name(part.name) is not None
    ]
    reference_geometry = []
    reference_meshes = {}
    for reference_id, part in enumerate(reference_parts):
        vertices, triangles = triangles_in_metres(part)
        reference_meshes[part.uid] = (vertices, triangles)
        if len(vertices):
            reference_geometry.append((reference_id, part.name, vertices, triangles))

    for component_id, part in enumerate(selected):
        assignment = assignments[part.name]
        assert assignment.material is not None
        if assignment.material not in material_indices:
            material_indices[assignment.material] = len(materials)
            materials.append(assignment.material)
        component_material_ids.append(material_indices[assignment.material])
        component_tags.append(assignment.geometry_tag or default_component_tags[component_id])

        vertices, triangles = triangles_in_metres(part)
        if len(triangles) == 0:
            raise RuntimeError(f"Tessellation produced no triangles for {part.name}")
        meshes.append(
            TriangleMesh(
                vertices_world=np.asarray(vertices, dtype=np.float64),
                triangles=np.asarray(triangles, dtype=np.int32),
                material_id=component_id,
                priority=assignment.priority,
                name=part.name,
            )
        )

    component_grid, grid = voxelise_material_grid(
        meshes,
        dx=config.voxel_size[0],
        dy=config.voxel_size[1],
        dz=config.voxel_size[2],
        pad=config.pad_cells,
        merge_mode=config.merge_mode,
        supersample=config.supersample,
        sweep_axis=config.sweep_axis,
        preserve_thin_features=config.preserve_thin_features,
    )
    if len(materials) > np.iinfo(np.int16).max + 1:
        raise ValueError("Imported geometry exceeds the int16 material-index schema")
    material_grid = component_grid.copy()
    # Remap only occupied cells: -1 must remain transparent to geometry import.
    # Keep component_grid for tags and previews, which distinguish equal materials.
    material_map = np.asarray(component_material_ids, dtype=np.int16)
    occupied = component_grid >= 0
    material_grid[occupied] = material_map[component_grid[occupied]]
    tag_data, tag_names = build_tag_volume(component_grid, component_tags)

    geometry_file = output_dir / "geometry.h5"
    materials_file = output_dir / "materials.json"
    manifest_file = output_dir / "conversion.json"
    markers_file = output_dir / "markers.json"
    vtk_file = output_dir / "geometry.vti" if write_vtk else None
    reference_geometry_cad_file = None
    material_keys = _write_material_database(materials_file, materials)
    write_geometry_hdf5(
        geometry_file,
        material_grid,
        grid.dxyz_world,
        origin=grid.origin_world,
        material_keys=material_keys,
        material_database=materials_file.stem,
        tag_data=tag_data,
        tag_names=tag_names,
    )

    if vtk_file is not None:
        try:
            from .visualisation import write_reference_geometry, write_vti

            write_vti(vtk_file, component_grid, grid, scalar_name="component_id")

            if reference_geometry:
                reference_geometry_cad_file = output_dir / "reference_geometry_cad.vtp"
                write_reference_geometry(reference_geometry_cad_file, reference_geometry)
        except ImportError as exc:
            raise RuntimeError(
                "VTK output requires PyVista. Install it with "
                "'conda install -c conda-forge pyvista', or use write_vtk=False or omit --vtk."
            ) from exc

    marker_records = []
    for part in parts:
        vertices, triangles = reference_meshes.get(part.uid, (None, None))
        record = marker_record(
            part,
            grid.origin_world,
            grid.dxyz_world,
            vertices=vertices,
            triangles=triangles,
        )
        if record is not None:
            marker_records.append(record)

    markers_payload = {
        "source_step": str(step_file),
        "voxel_grid_origin_cad_m": grid.origin_world.tolist(),
        "voxel_size_m": grid.dxyz_world.tolist(),
        "coordinate_translation": "model_position = geometry_import_p1 + local_position_m",
        "markers": marker_records,
    }
    markers_file.write_text(json.dumps(markers_payload, indent=2) + "\n", encoding="utf-8")

    counts = {part.name: int(np.count_nonzero(component_grid == index)) for index, part in enumerate(selected)}
    manifest = {
        "source_step": str(step_file),
        "voxel_size_m": list(config.voxel_size),
        "shape_cells": list(component_grid.shape),
        "origin_m": grid.origin_world.tolist(),
        "extent_m": (grid.dxyz_world * grid.nxyz).tolist(),
        "preserve_thin_features": config.preserve_thin_features,
        "supersample": config.supersample,
        "sweep_axis": config.sweep_axis,
        "resolved_sweep_axis": resolve_sweep_axis(grid.nxyz, config.sweep_axis),
        "material_grouping": config.material_grouping,
        "grouping_relative_tolerance": config.grouping_relative_tolerance,
        "translation_m": list(config.translation),
        "rotation": {
            "rotate_deg": [float(angle) for angle in config.rotate_deg],
            "rotate_about": config.rotate_about,
            "rotate_order": config.rotate_order,
        },
        "markers_file": markers_file.name,
        "markers": marker_records,
        "components": _component_records(parts),
        "included_components": [
            {
                "component_id": index,
                "name": part.name,
                "material_id": component_material_ids[index],
                "material_name": assignments[part.name].material.name,
                "geometry_tag": component_tags[index],
                "priority": assignments[part.name].priority,
                "material_group": assignments[part.name].group_id,
                "material_group_confidence": assignments[part.name].group_confidence,
                "cell_count": counts[part.name],
            }
            for index, part in enumerate(selected)
        ],
        "reference_geometry": [
            {
                "reference_id": reference_id,
                "name": part.name,
                "surface_area_m2": part.cad.get("area_m2"),
                "bbox_xyzxyz_m": part.cad.get("bbox_xyzxyz"),
            }
            for reference_id, part in enumerate(reference_parts)
        ],
    }
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return ConversionResult(
        geometry_file=geometry_file,
        materials_file=materials_file,
        manifest_file=manifest_file,
        markers_file=markers_file,
        vtk_file=vtk_file,
        reference_geometry_cad_file=reference_geometry_cad_file,
        shape=tuple(int(value) for value in component_grid.shape),
        origin=tuple(float(value) for value in grid.origin_world),
        spacing=tuple(float(value) for value in grid.dxyz_world),
        component_cell_counts=counts,
    )
