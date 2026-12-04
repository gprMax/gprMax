# Copyright (C) 2026: The University of Edinburgh, United Kingdom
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

"""Coverage for mesh region templates and editable assignment files."""

import csv
from dataclasses import FrozenInstanceError

import pytest

from gprMax.toolboxes.GeometryImport.mesh import (
    MESH_COLUMNS,
    MeshRegion,
    MeshSource,
    _yes,
    read_mesh_assignments,
    write_mesh_template,
)


def _write_csv(path, rows, columns=MESH_COLUMNS):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(region, include="y", priority=0, material="sand", tag=""):
    return {
        "region": region,
        "include": include,
        "priority": priority,
        "material_name": material,
        "geometry_tag": tag,
    }


def _source(regions):
    return MeshSource(
        dataset=object(),
        regions=tuple(regions),
        kind="surface",
        source_region_array=None,
    )


def _region(value, name=None, compact_id=0, cell_count=1):
    return MeshRegion(
        source_value=value,
        name=value if name is None else name,
        compact_id=compact_id,
        cell_count=cell_count,
    )


class TestMeshYes:
    @pytest.mark.parametrize("value", ["y", "yes", "true", "1", " Y ", "YES", "True"])
    def test_true_variants(self, value):
        assert _yes(value) is True

    @pytest.mark.parametrize("value", ["n", "no", "false", "0", " N ", "NO", "False"])
    def test_false_variants(self, value):
        assert _yes(value) is False

    @pytest.mark.parametrize("value", ["", "maybe", "2", "on", "off"])
    def test_invalid_values_are_rejected(self, value):
        with pytest.raises(ValueError, match="include must be"):
            _yes(value)

    def test_non_string_value_is_rejected(self):
        with pytest.raises(AttributeError):
            _yes(None)


class TestWriteMeshTemplate:
    def test_header_columns_are_written(self, tmp_path):
        path = write_mesh_template(_source([_region("1")]), tmp_path / "mesh.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            assert next(csv.reader(stream)) == list(MESH_COLUMNS)

    def test_region_values_are_preserved(self, tmp_path):
        path = write_mesh_template(
            _source([_region("10"), _region("20")]), tmp_path / "mesh.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["region"] for row in rows] == ["10", "20"]

    def test_all_regions_are_included(self, tmp_path):
        path = write_mesh_template(
            _source([_region("1"), _region("2")]), tmp_path / "mesh.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["include"] for row in rows] == ["y", "y"]

    def test_priorities_start_at_zero(self, tmp_path):
        path = write_mesh_template(
            _source([_region("1"), _region("2"), _region("3")]),
            tmp_path / "mesh.csv",
        )
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [int(row["priority"]) for row in rows] == [0, 1, 2]

    def test_material_name_defaults_to_region_name(self, tmp_path):
        path = write_mesh_template(
            _source([_region("1", name="sand")]), tmp_path / "mesh.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["material_name"] == "sand"

    def test_geometry_tag_is_normalised(self, tmp_path):
        path = write_mesh_template(
            _source([_region("1", name="left eye")]), tmp_path / "mesh.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["geometry_tag"] == "left_eye"

    def test_duplicate_region_names_get_unique_tags(self, tmp_path):
        path = write_mesh_template(
            _source([_region("1", name="left eye"), _region("2", name="left eye")]),
            tmp_path / "mesh.csv",
        )
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["geometry_tag"] == "left_eye"
        assert rows[1]["geometry_tag"] == "left_eye_2"

    def test_reserved_untagged_name_is_renamed(self, tmp_path):
        path = write_mesh_template(
            _source([_region("1", name="untagged")]), tmp_path / "mesh.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["geometry_tag"] == "untagged_region"

    def test_existing_file_is_not_overwritten_by_default(self, tmp_path):
        path = tmp_path / "mesh.csv"
        path.write_text("keep", encoding="utf-8")
        with pytest.raises(FileExistsError):
            write_mesh_template(_source([_region("1")]), path)
        assert path.read_text(encoding="utf-8") == "keep"

    def test_overwrite_replaces_existing_file(self, tmp_path):
        path = tmp_path / "mesh.csv"
        path.write_text("old", encoding="utf-8")
        write_mesh_template(_source([_region("1")]), path, overwrite=True)
        assert "region" in path.read_text(encoding="utf-8")

    def test_parent_directory_is_created(self, tmp_path):
        path = write_mesh_template(
            _source([_region("1")]), tmp_path / "nested" / "mesh.csv"
        )
        assert path.is_file()

    def test_empty_regions_write_header_only(self, tmp_path):
        path = write_mesh_template(_source([]), tmp_path / "mesh.csv")
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines == [",".join(MESH_COLUMNS)]

    def test_file_uses_lf_line_endings(self, tmp_path):
        path = write_mesh_template(_source([_region("1")]), tmp_path / "mesh.csv")
        assert "\r\n" not in path.read_text(encoding="utf-8")

    def test_returns_target_path(self, tmp_path):
        target = tmp_path / "mesh.csv"
        assert write_mesh_template(_source([_region("1")]), target) == target

    def test_compact_id_is_not_written(self, tmp_path):
        path = write_mesh_template(
            _source([_region("external", compact_id=99)]), tmp_path / "mesh.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["region"] == "external"


class TestReadMeshAssignments:
    def test_single_assignment_is_read(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1")])
        assignments = read_mesh_assignments(path)
        assert len(assignments) == 1
        assert assignments[0].region == "1"
        assert assignments[0].include is True
        assert assignments[0].priority == 0
        assert assignments[0].material_name == "sand"
        assert assignments[0].geometry_tag is None

    def test_multiple_assignments_preserve_order(self, tmp_path):
        path = _write_csv(
            tmp_path / "mesh.csv",
            [_row("2", priority=2), _row("1", priority=1)],
        )
        assignments = read_mesh_assignments(path)
        assert [assignment.region for assignment in assignments] == ["2", "1"]
        assert [assignment.priority for assignment in assignments] == [2, 1]

    def test_missing_columns_are_rejected(self, tmp_path):
        path = _write_csv(
            tmp_path / "mesh.csv",
            [{"region": "1", "include": "y"}],
            columns=("region", "include"),
        )
        with pytest.raises(ValueError, match="missing columns"):
            read_mesh_assignments(path)

    def test_empty_region_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("")])
        with pytest.raises(ValueError, match="non-empty and unique"):
            read_mesh_assignments(path)

    def test_whitespace_region_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("   ")])
        with pytest.raises(ValueError, match="non-empty and unique"):
            read_mesh_assignments(path)

    def test_duplicate_region_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1"), _row("1")])
        with pytest.raises(ValueError, match="non-empty and unique"):
            read_mesh_assignments(path)

    def test_duplicate_after_stripping_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1"), _row(" 1 ")])
        with pytest.raises(ValueError, match="non-empty and unique"):
            read_mesh_assignments(path)

    def test_region_is_stripped(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("  region  ")])
        assert read_mesh_assignments(path)[0].region == "region"

    @pytest.mark.parametrize("value", ["y", "yes", "true", "1", " Y ", "TRUE"])
    def test_true_include_variants(self, tmp_path, value):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", include=value)])
        assert read_mesh_assignments(path)[0].include is True

    @pytest.mark.parametrize("value", ["n", "no", "false", "0", " N ", "FALSE"])
    def test_false_include_variants(self, tmp_path, value):
        path = _write_csv(
            tmp_path / "mesh.csv", [_row("1", include=value, material="")]
        )
        assert read_mesh_assignments(path)[0].include is False

    def test_invalid_include_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", include="maybe")])
        with pytest.raises(ValueError, match="include must be"):
            read_mesh_assignments(path)

    def test_included_region_requires_material(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", material="")])
        with pytest.raises(ValueError, match="material_name is required"):
            read_mesh_assignments(path)

    def test_excluded_region_may_omit_material(self, tmp_path):
        path = _write_csv(
            tmp_path / "mesh.csv", [_row("1", include="n", material="")]
        )
        assignment = read_mesh_assignments(path)[0]
        assert assignment.include is False
        assert assignment.material_name is None

    def test_material_name_is_stripped(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", material="  sand  ")])
        assert read_mesh_assignments(path)[0].material_name == "sand"

    def test_blank_tag_is_none(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", tag="")])
        assert read_mesh_assignments(path)[0].geometry_tag is None

    def test_explicit_tag_is_normalised(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", tag="left/eye")])
        assert read_mesh_assignments(path)[0].geometry_tag == "left_eye"

    def test_tag_is_stripped_before_normalisation(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", tag="  left eye  ")])
        assert read_mesh_assignments(path)[0].geometry_tag == "left_eye"

    def test_excluded_region_discards_explicit_tag(self, tmp_path):
        path = _write_csv(
            tmp_path / "mesh.csv",
            [_row("1", include="n", material="", tag="background")],
        )
        assert read_mesh_assignments(path)[0].geometry_tag is None

    def test_priority_is_parsed_as_integer(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", priority="7")])
        assert read_mesh_assignments(path)[0].priority == 7

    def test_negative_priority_is_accepted(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", priority="-3")])
        assert read_mesh_assignments(path)[0].priority == -3

    def test_non_integer_priority_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1", priority="first")])
        with pytest.raises(ValueError):
            read_mesh_assignments(path)

    def test_empty_file_with_header_returns_empty_tuple(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [])
        assert read_mesh_assignments(path) == ()

    def test_extra_columns_are_ignored(self, tmp_path):
        path = _write_csv(
            tmp_path / "mesh.csv",
            [_row("1") | {"notes": "ignored"}],
            columns=MESH_COLUMNS + ("notes",),
        )
        assert read_mesh_assignments(path)[0].region == "1"

    def test_returned_assignments_are_frozen_dataclasses(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("1")])
        assignment = read_mesh_assignments(path)[0]
        with pytest.raises(FrozenInstanceError):
            assignment.region = "2"

    def test_numeric_region_string_is_preserved(self, tmp_path):
        path = _write_csv(tmp_path / "mesh.csv", [_row("001")])
        assert read_mesh_assignments(path)[0].region == "001"
