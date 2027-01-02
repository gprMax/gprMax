# SPDX-License-Identifier: GPL-3.0-or-later

"""STEP material table shared by assembly readers and grid exporters."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gprMax.toolboxes.GeometryImport.common import (
    normalise_tag_name,
    validate_material_assignment_name,
)

LEGACY_MATERIAL_COLUMNS = (
    "part_name",
    "include",
    "priority",
    "material_name",
    "relative_permittivity",
    "conductivity",
    "relative_permeability",
    "magnetic_loss",
)

MATERIAL_COLUMNS = (
    "group_id",
    "group_confidence",
    "similar_group",
    "part_count",
    "part_names",
    "include",
    "priority",
    "material_name",
    "geometry_tag",
    "relative_permittivity",
    "conductivity",
    "relative_permeability",
    "magnetic_loss",
)

# Keep ``geometry_tag`` optional when reading older grouped assignment CSVs.
GROUPED_REQUIRED_COLUMNS = tuple(column for column in MATERIAL_COLUMNS if column != "geometry_tag")


@dataclass(frozen=True)
class MaterialSeed:
    name: str
    er: float | None
    se: float | None
    mr: float | None
    sm: float | None


@dataclass(frozen=True)
class Assignment:
    include: bool
    priority: int
    material: MaterialSeed | None
    geometry_tag: str | None = None
    group_id: str = ""
    group_confidence: str = "legacy"


def _yes(value: str) -> bool:
    value = value.strip().lower()
    if value in {"y", "yes", "true", "1"}:
        return True
    if value in {"n", "no", "false", "0"}:
        return False
    raise ValueError(f"include must be y/n, got {value!r}")


def _float(value: str, field: str, part_name: str) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{part_name}: {field} must be numeric, got {value!r}") from exc


def _optional_float(value: str, field: str, part_name: str) -> float | None:
    """Return ``None`` for an unassigned template value."""

    return None if not value.strip() else _float(value, field, part_name)


def _validate_material(material: MaterialSeed, assignment_name: str) -> None:
    """Reject values which cannot form a valid material-database entry."""

    validate_material_assignment_name(material.name)
    for field, value in (
        ("relative_permittivity", material.er),
        ("relative_permeability", material.mr),
    ):
        if value is None:
            continue
        if not np.isfinite(value) or value < 1:
            raise ValueError(f"{assignment_name}: {field} must be finite and at least one")
    for field, value in (("conductivity", material.se), ("magnetic_loss", material.sm)):
        if value is None:
            continue
        if np.isnan(value) or np.isneginf(value) or value < 0:
            raise ValueError(f"{assignment_name}: {field} must be non-negative")


def read_assignments(csv_file: Path) -> dict[str, Assignment]:
    assignments: dict[str, Assignment] = {}
    with csv_file.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or ())
        grouped = set(GROUPED_REQUIRED_COLUMNS).issubset(fields)
        required = set(GROUPED_REQUIRED_COLUMNS if grouped else LEGACY_MATERIAL_COLUMNS)
        missing = required - fields
        if missing:
            raise ValueError(f"{csv_file} is missing columns: {sorted(missing)}")
        for row in reader:
            if grouped:
                group_id = row["group_id"].strip()
                group_confidence = row["group_confidence"].strip() or "unknown"
                part_names = tuple(name.strip() for name in row["part_names"].split("|") if name.strip())
                if not group_id or not part_names:
                    raise ValueError("group_id and part_names must be non-empty")
                try:
                    expected_count = int(row["part_count"])
                except ValueError as exc:
                    raise ValueError(f"{group_id}: part_count must be an integer") from exc
                if expected_count != len(part_names):
                    raise ValueError(
                        f"{group_id}: part_count={expected_count} does not match "
                        f"the {len(part_names)} names in part_names"
                    )
            else:
                group_id = ""
                group_confidence = "legacy"
                part_names = (row["part_name"].strip(),)
            if any(not name or name in assignments for name in part_names):
                raise ValueError(f"Part names must be non-empty and occur once: {part_names!r}")
            include = _yes(row["include"])
            try:
                priority = int(row["priority"])
            except ValueError as exc:
                raise ValueError(f"{group_id or part_names[0]}: priority must be an integer") from exc
            material = None
            requested_tag = row.get("geometry_tag", "").strip()
            geometry_tag = normalise_tag_name(requested_tag) if requested_tag else None
            if include:
                material_name = re.sub(r"\s+", "_", row["material_name"].strip())
                if not material_name:
                    raise ValueError(f"{group_id or part_names[0]}: material_name is required when include=y")
                material = MaterialSeed(
                    material_name,
                    _optional_float(
                        row["relative_permittivity"],
                        "relative_permittivity",
                        group_id or part_names[0],
                    ),
                    _optional_float(row["conductivity"], "conductivity", group_id or part_names[0]),
                    _optional_float(
                        row["relative_permeability"],
                        "relative_permeability",
                        group_id or part_names[0],
                    ),
                    _optional_float(row["magnetic_loss"], "magnetic_loss", group_id or part_names[0]),
                )
                _validate_material(material, group_id or part_names[0])
            for part_name in part_names:
                assignments[part_name] = Assignment(
                    include,
                    priority,
                    material,
                    geometry_tag=geometry_tag,
                    group_id=group_id,
                    group_confidence=group_confidence,
                )
    return assignments
