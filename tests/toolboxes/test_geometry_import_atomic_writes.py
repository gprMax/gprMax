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

"""Transactional-write regression coverage for geometry-import outputs."""

import json
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pytest

from gprMax.geometry_tags import UNTAGGED_NAME
from gprMax.toolboxes.GeometryImport import common
from gprMax.toolboxes.GeometryImport.common import (
    write_geometry_hdf5,
    write_geometry_preview,
    write_null_material_database,
)


def _seed_geometry(path):
    with h5py.File(path, "w") as geometry:
        geometry.create_dataset("keep", data=np.arange(6).reshape(1, 2, 3))
        geometry.attrs["keep_attr"] = 7
        geometry.attrs["origin_xyz"] = (9.0, 8.0, 7.0)
    return path


def _assert_seed_geometry(path):
    with h5py.File(path) as geometry:
        assert list(geometry.keys()) == ["keep"]
        assert int(geometry.attrs["keep_attr"]) == 7
        np.testing.assert_array_equal(geometry.attrs["origin_xyz"], (9.0, 8.0, 7.0))
        np.testing.assert_array_equal(geometry["keep"][:], np.arange(6).reshape(1, 2, 3))


def _staging_entries(directory):
    return [item for item in directory.iterdir() if item.name.startswith(".")]


class TestWriteGeometryPreservesDestination:
    @pytest.mark.parametrize(
        "data",
        [
            pytest.param(np.zeros((2, 2)), id="two-dimensional"),
            pytest.param(np.zeros((2, 2, 2, 2)), id="four-dimensional"),
            pytest.param(np.zeros((1, 1, 1), dtype=float), id="float"),
            pytest.param(np.zeros((1, 1, 1), dtype=complex), id="complex"),
            pytest.param(np.zeros((1, 1, 1), dtype=bool), id="boolean"),
            pytest.param(np.zeros((1, 1, 1), dtype=object), id="object"),
        ],
    )
    def test_invalid_data_dtype_or_rank_preserves_existing(self, tmp_path, data):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError):
            write_geometry_hdf5(path, data, (1, 1, 1))
        _assert_seed_geometry(path)

    def test_data_minimum_below_negative_one_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        data = np.asarray([[[-2]]], dtype=np.int16)
        with pytest.raises(ValueError, match="signed int16"):
            write_geometry_hdf5(path, data, (1, 1, 1))
        _assert_seed_geometry(path)

    def test_data_maximum_above_int16_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        data = np.asarray([[[32768]]], dtype=np.int32)
        with pytest.raises(ValueError, match="signed int16"):
            write_geometry_hdf5(path, data, (1, 1, 1))
        _assert_seed_geometry(path)

    @pytest.mark.parametrize(
        "spacing",
        [
            pytest.param((1, 1), id="two-values"),
            pytest.param((1, 1, 1, 1), id="four-values"),
            pytest.param((1, 1, 0), id="zero"),
            pytest.param((1, 1, -1), id="negative"),
            pytest.param((1, 1, float("nan")), id="nan"),
            pytest.param((1, 1, float("inf")), id="infinity"),
            pytest.param((1, 1, float("-inf")), id="negative-infinity"),
        ],
    )
    def test_invalid_spacing_preserves_existing(self, tmp_path, spacing):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="spacing"):
            write_geometry_hdf5(path, np.zeros((1, 1, 1), dtype=np.int16), spacing)
        _assert_seed_geometry(path)

    @pytest.mark.parametrize(
        "origin",
        [
            pytest.param((0, 0), id="two-values"),
            pytest.param((0, 0, 0, 0), id="four-values"),
            pytest.param((0, 0, float("nan")), id="nan"),
            pytest.param((0, float("inf"), 0), id="infinity"),
            pytest.param((float("-inf"), 0, 0), id="negative-infinity"),
        ],
    )
    def test_invalid_origin_preserves_existing(self, tmp_path, origin):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="origin"):
            write_geometry_hdf5(
                path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), origin=origin
            )
        _assert_seed_geometry(path)

    def test_missing_material_key_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        data = np.asarray([[[0]]], dtype=np.int16)
        with pytest.raises(ValueError, match="material_keys"):
            write_geometry_hdf5(path, data, (1, 1, 1), material_keys=())
        _assert_seed_geometry(path)

    def test_material_key_index_equal_to_length_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        data = np.asarray([[[1]]], dtype=np.int16)
        with pytest.raises(ValueError, match="material_keys"):
            write_geometry_hdf5(path, data, (1, 1, 1), material_keys=("only",))
        _assert_seed_geometry(path)

    def test_negative_material_indices_do_not_require_keys(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        write_geometry_hdf5(
            path, np.full((1, 1, 1), -1, dtype=np.int16), (1, 1, 1), material_keys=()
        )
        with h5py.File(path) as geometry:
            assert "keep" not in geometry
            assert len(geometry["material_keys"]) == 0

    def test_tag_shape_mismatch_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="shape"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_data=np.zeros((2, 2, 2), dtype=np.uint8),
                tag_names=(UNTAGGED_NAME,),
            )
        _assert_seed_geometry(path)

    def test_signed_tag_dtype_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="unsigned"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_data=np.zeros((1, 1, 1), dtype=np.int8),
                tag_names=(UNTAGGED_NAME,),
            )
        _assert_seed_geometry(path)

    def test_float_tag_dtype_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="unsigned"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_data=np.zeros((1, 1, 1), dtype=float),
                tag_names=(UNTAGGED_NAME,),
            )
        _assert_seed_geometry(path)

    def test_tag_names_without_data_preserve_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="without tag_data"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_names=(UNTAGGED_NAME, "rock"),
            )
        _assert_seed_geometry(path)

    def test_tag_data_without_names_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="untagged"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_data=np.zeros((1, 1, 1), dtype=np.uint8),
            )
        _assert_seed_geometry(path)

    def test_tag_names_without_untagged_entry_preserve_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="untagged"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_data=np.zeros((1, 1, 1), dtype=np.uint8),
                tag_names=("rock",),
            )
        _assert_seed_geometry(path)

    def test_duplicate_tag_names_preserve_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="unique"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_data=np.zeros((1, 1, 1), dtype=np.uint8),
                tag_names=(UNTAGGED_NAME, "rock", "rock"),
            )
        _assert_seed_geometry(path)

    def test_invalid_tag_name_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_data=np.zeros((1, 1, 1), dtype=np.uint8),
                tag_names=(UNTAGGED_NAME, "bad tag"),
            )
        _assert_seed_geometry(path)

    def test_unknown_tag_id_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="absent"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                tag_data=np.full((1, 1, 1), 2, dtype=np.uint8),
                tag_names=(UNTAGGED_NAME, "rock"),
            )
        _assert_seed_geometry(path)

    def test_invalid_compression_preserves_existing(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError, match="Compression"):
            write_geometry_hdf5(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                compression="not-a-real-filter",
            )
        _assert_seed_geometry(path)

    def test_failure_leaves_no_staging_directory(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with pytest.raises(ValueError):
            write_geometry_hdf5(path, np.zeros((2, 2)), (1, 1, 1))
        assert _staging_entries(tmp_path) == []
        assert sorted(item.name for item in tmp_path.iterdir()) == ["geometry.h5"]

    def test_failure_with_absent_destination_creates_nothing(self, tmp_path):
        path = tmp_path / "geometry.h5"
        with pytest.raises(ValueError):
            write_geometry_hdf5(path, np.zeros((2, 2)), (1, 1, 1))
        assert not path.exists()
        assert list(tmp_path.iterdir()) == []

    def test_failure_preserves_other_files_in_directory(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        sibling = tmp_path / "notes.txt"
        sibling.write_text("keep me", encoding="utf-8")
        with pytest.raises(ValueError):
            write_geometry_hdf5(path, np.zeros((2, 2)), (1, 1, 1))
        assert sibling.read_text(encoding="utf-8") == "keep me"

    def test_destination_bytes_are_unchanged_after_failure(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        original = path.read_bytes()
        with pytest.raises(ValueError):
            write_geometry_hdf5(path, np.zeros((2, 2)), (1, 1, 1))
        assert path.read_bytes() == original


class TestWriteGeometryAtomicPublication:
    def test_replacement_removes_old_datasets(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        write_geometry_hdf5(path, np.zeros((2, 2, 2), dtype=np.int16), (1, 1, 1))
        with h5py.File(path) as geometry:
            assert list(geometry.keys()) == ["data"]
            assert "keep_attr" not in geometry.attrs

    def test_replacement_removes_old_origin_when_not_supplied(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        write_geometry_hdf5(path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1))
        with h5py.File(path) as geometry:
            assert "origin_xyz" not in geometry.attrs

    def test_replacement_removes_old_tags_when_not_supplied(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with h5py.File(path, "a") as geometry:
            geometry.create_dataset("tag_data", data=np.zeros((1, 2, 3), dtype=np.uint8))
            geometry.create_dataset("tag_names", data=np.asarray([UNTAGGED_NAME], dtype="S"))
            geometry.attrs["GeometryTagsSchemaVersion"] = 1
        write_geometry_hdf5(path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1))
        with h5py.File(path) as geometry:
            assert "tag_data" not in geometry
            assert "GeometryTagsSchemaVersion" not in geometry.attrs

    def test_replacement_removes_old_material_database_metadata(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        with h5py.File(path, "a") as geometry:
            geometry.attrs["MaterialDatabase"] = "old_database"
            geometry.attrs["MaterialDatabaseSchemaVersion"] = 1
        write_geometry_hdf5(path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1))
        with h5py.File(path) as geometry:
            assert "MaterialDatabase" not in geometry.attrs
            assert "MaterialDatabaseSchemaVersion" not in geometry.attrs

    def test_replacement_is_readable_after_success(self, tmp_path):
        path = _seed_geometry(tmp_path / "geometry.h5")
        data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
        write_geometry_hdf5(path, data, (0.1, 0.2, 0.3), origin=(1, 2, 3))
        with h5py.File(path) as geometry:
            np.testing.assert_array_equal(geometry["data"][:], data)
            np.testing.assert_array_equal(geometry.attrs["dx_dy_dz"], (0.1, 0.2, 0.3))
            np.testing.assert_array_equal(geometry.attrs["origin_xyz"], (1, 2, 3))

    def test_no_temporary_file_remains_after_success(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1))
        assert _staging_entries(tmp_path) == []


class TestWriteNullDatabaseAtomicity:
    def test_write_failure_does_not_publish_target(self, tmp_path, monkeypatch):
        path = tmp_path / "materials.json"

        def failing_writer(temporary, document):
            Path(temporary).write_text('{"partial": true}\n', encoding="utf-8")
            raise OSError("simulated write failure")

        monkeypatch.setattr(common, "write_database", failing_writer)
        with pytest.raises(OSError, match="simulated"):
            write_null_material_database(
                path, "geometry_test", ("sand",), source="unit test"
            )
        assert not path.exists()

    def test_write_failure_leaves_no_staging_directory(self, tmp_path, monkeypatch):
        path = tmp_path / "materials.json"

        def failing_writer(temporary, document):
            Path(temporary).write_text("{}\n", encoding="utf-8")
            raise OSError("simulated write failure")

        monkeypatch.setattr(common, "write_database", failing_writer)
        with pytest.raises(OSError):
            write_null_material_database(
                path, "geometry_test", ("sand",), source="unit test"
            )
        assert list(tmp_path.iterdir()) == []

    def test_invalid_json_destination_is_not_overwritten(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text("{broken", encoding="utf-8")
        original = path.read_bytes()
        with pytest.raises(ValueError, match="invalid JSON"):
            write_null_material_database(
                path, "geometry_test", ("sand",), source="unit test"
            )
        assert path.read_bytes() == original

    def test_non_object_destination_is_not_overwritten(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        original = path.read_bytes()
        with pytest.raises(ValueError, match="JSON object"):
            write_null_material_database(
                path, "geometry_test", ("sand",), source="unit test"
            )
        assert path.read_bytes() == original

    def test_incompatible_destination_is_not_overwritten(self, tmp_path):
        path = tmp_path / "materials.json"
        write_null_material_database(path, "other_geometry", ("sand",), source="test")
        original = path.read_bytes()
        with pytest.raises(ValueError, match="not compatible"):
            write_null_material_database(
                path, "geometry_test", ("sand",), source="unit test"
            )
        assert path.read_bytes() == original

    def test_key_mismatch_is_not_overwritten(self, tmp_path):
        path = tmp_path / "materials.json"
        write_null_material_database(path, "geometry_test", ("sand",), source="test")
        original = path.read_bytes()
        with pytest.raises(ValueError, match="keys which do not match"):
            write_null_material_database(
                path, "geometry_test", ("clay",), source="unit test"
            )
        assert path.read_bytes() == original

    def test_metadata_length_error_does_not_create_destination(self, tmp_path):
        path = tmp_path / "materials.json"
        with pytest.raises(ValueError, match="one entry per material"):
            write_null_material_database(
                path,
                "geometry_test",
                ("sand", "clay"),
                source="unit test",
                metadata=({},),
            )
        assert not path.exists()

    def test_invalid_database_id_does_not_create_destination(self, tmp_path):
        path = tmp_path / "materials.json"
        with pytest.raises(ValueError, match="Invalid generated material database ID"):
            write_null_material_database(
                path, "invalid id", ("sand",), source="unit test"
            )
        assert not path.exists()

    def test_existing_compatible_database_is_not_rewritten(self, tmp_path, monkeypatch):
        path = tmp_path / "materials.json"
        write_null_material_database(path, "geometry_test", ("sand",), source="first")
        original = path.read_bytes()

        def unexpected_writer(temporary, document):
            raise AssertionError("compatible database should not be rewritten")

        monkeypatch.setattr(common, "write_database", unexpected_writer)
        write_null_material_database(path, "geometry_test", ("sand",), source="second")
        assert path.read_bytes() == original

    def test_metadata_sequence_can_be_list(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path,
            "geometry_test",
            ("sand", "clay"),
            source="unit test",
            metadata=[{"a": 1}, {"b": 2}],
        )
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["materials"][keys[0]]["metadata"]["a"] == 1
        assert document["materials"][keys[1]]["metadata"]["b"] == 2

    def test_material_names_can_be_generator(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", (name for name in ("sand", "clay")), source="test"
        )
        assert keys == ("material_000_sand", "material_001_clay")

    def test_success_replaces_previous_regular_file(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text("not a database", encoding="utf-8")
        with pytest.raises(ValueError):
            write_null_material_database(path, "geometry_test", ("sand",), source="test")
        assert path.read_text(encoding="utf-8") == "not a database"


class _FakeImageData:
    instances = []

    def __init__(self, *, dimensions, spacing, origin):
        self.dimensions = tuple(dimensions)
        self.spacing = tuple(spacing)
        self.origin = tuple(origin)
        self.cell_data = {}
        self.field_data = {}
        type(self).instances.append(self)

    def save(self, path):
        Path(path).write_bytes(b"preview")


class _FailingImageData(_FakeImageData):
    def save(self, path):
        Path(path).write_bytes(b"partial preview")
        raise RuntimeError("simulated save failure")


def _install_fake_pyvista(monkeypatch, image_class=_FakeImageData):
    module = types.ModuleType("pyvista")
    module.ImageData = image_class
    image_class.instances = []
    monkeypatch.setitem(sys.modules, "pyvista", module)
    return image_class


class TestWriteGeometryPreview:
    def test_missing_pyvista_returns_false_without_writing(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "pyvista", None)
        path = tmp_path / "preview.vti"
        assert (
            write_geometry_preview(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                origin=(0, 0, 0),
            )
            is False
        )
        assert not path.exists()

    def test_missing_pyvista_does_not_touch_existing_file(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "pyvista", None)
        path = tmp_path / "preview.vti"
        path.write_bytes(b"old preview")
        assert (
            write_geometry_preview(
                path,
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                origin=(0, 0, 0),
            )
            is False
        )
        assert path.read_bytes() == b"old preview"

    def test_success_returns_true(self, tmp_path, monkeypatch):
        _install_fake_pyvista(monkeypatch)
        assert write_geometry_preview(
            tmp_path / "preview.vti",
            np.zeros((1, 1, 1), dtype=np.int16),
            (1, 1, 1),
            origin=(0, 0, 0),
        )

    def test_success_writes_preview_bytes(self, tmp_path, monkeypatch):
        _install_fake_pyvista(monkeypatch)
        path = tmp_path / "preview.vti"
        write_geometry_preview(
            path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), origin=(0, 0, 0)
        )
        assert path.read_bytes() == b"preview"

    def test_success_replaces_previous_preview(self, tmp_path, monkeypatch):
        _install_fake_pyvista(monkeypatch)
        path = tmp_path / "preview.vti"
        path.write_bytes(b"old preview")
        write_geometry_preview(
            path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), origin=(0, 0, 0)
        )
        assert path.read_bytes() == b"preview"

    def test_success_leaves_no_staging_directory(self, tmp_path, monkeypatch):
        _install_fake_pyvista(monkeypatch)
        path = tmp_path / "preview.vti"
        write_geometry_preview(
            path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), origin=(0, 0, 0)
        )
        assert _staging_entries(tmp_path) == []

    def test_image_dimensions_are_one_larger_than_cells(self, tmp_path, monkeypatch):
        image_class = _install_fake_pyvista(monkeypatch)
        write_geometry_preview(
            tmp_path / "preview.vti",
            np.zeros((2, 3, 4), dtype=np.int16),
            (1, 1, 1),
            origin=(0, 0, 0),
        )
        assert image_class.instances[0].dimensions == (3, 4, 5)

    def test_spacing_and_origin_are_forwarded(self, tmp_path, monkeypatch):
        image_class = _install_fake_pyvista(monkeypatch)
        write_geometry_preview(
            tmp_path / "preview.vti",
            np.zeros((1, 1, 1), dtype=np.int16),
            (0.1, 0.2, 0.3),
            origin=(4, 5, 6),
        )
        image = image_class.instances[0]
        assert image.spacing == (0.1, 0.2, 0.3)
        assert image.origin == (4.0, 5.0, 6.0)

    def test_material_index_is_flattened_fortran_order(self, tmp_path, monkeypatch):
        image_class = _install_fake_pyvista(monkeypatch)
        data = np.arange(6, dtype=np.int16).reshape(1, 2, 3)
        write_geometry_preview(
            tmp_path / "preview.vti", data, (1, 1, 1), origin=(0, 0, 0)
        )
        np.testing.assert_array_equal(
            image_class.instances[0].cell_data["MaterialIndex"], data.ravel(order="F")
        )

    def test_tag_id_is_flattened_fortran_order(self, tmp_path, monkeypatch):
        image_class = _install_fake_pyvista(monkeypatch)
        tags = np.arange(6, dtype=np.uint8).reshape(1, 2, 3)
        write_geometry_preview(
            tmp_path / "preview.vti",
            np.zeros((1, 2, 3), dtype=np.int16),
            (1, 1, 1),
            origin=(0, 0, 0),
            tag_data=tags,
            tag_names=(UNTAGGED_NAME, "a", "b", "c", "d", "e"),
        )
        np.testing.assert_array_equal(
            image_class.instances[0].cell_data["TagID"], tags.ravel(order="F")
        )

    def test_tag_names_are_stored_as_field_data(self, tmp_path, monkeypatch):
        image_class = _install_fake_pyvista(monkeypatch)
        write_geometry_preview(
            tmp_path / "preview.vti",
            np.zeros((1, 1, 1), dtype=np.int16),
            (1, 1, 1),
            origin=(0, 0, 0),
            tag_data=np.zeros((1, 1, 1), dtype=np.uint8),
            tag_names=(UNTAGGED_NAME, "rock"),
        )
        field = image_class.instances[0].field_data["TagNames"]
        assert list(field) == [UNTAGGED_NAME, "rock"]

    def test_material_keys_are_stored_as_field_data(self, tmp_path, monkeypatch):
        image_class = _install_fake_pyvista(monkeypatch)
        write_geometry_preview(
            tmp_path / "preview.vti",
            np.zeros((1, 1, 1), dtype=np.int16),
            (1, 1, 1),
            origin=(0, 0, 0),
            material_keys=("sand", "clay"),
        )
        field = image_class.instances[0].field_data["MaterialKeys"]
        assert list(field) == ["sand", "clay"]

    def test_absent_tags_do_not_create_tag_fields(self, tmp_path, monkeypatch):
        image_class = _install_fake_pyvista(monkeypatch)
        write_geometry_preview(
            tmp_path / "preview.vti",
            np.zeros((1, 1, 1), dtype=np.int16),
            (1, 1, 1),
            origin=(0, 0, 0),
        )
        image = image_class.instances[0]
        assert "TagID" not in image.cell_data
        assert "TagNames" not in image.field_data

    def test_save_failure_preserves_existing_preview(self, tmp_path, monkeypatch):
        _install_fake_pyvista(monkeypatch, _FailingImageData)
        path = tmp_path / "preview.vti"
        path.write_bytes(b"old preview")
        with pytest.raises(RuntimeError, match="simulated"):
            write_geometry_preview(
                path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), origin=(0, 0, 0)
            )
        assert path.read_bytes() == b"old preview"

    def test_save_failure_leaves_no_staging_directory(self, tmp_path, monkeypatch):
        _install_fake_pyvista(monkeypatch, _FailingImageData)
        path = tmp_path / "preview.vti"
        with pytest.raises(RuntimeError):
            write_geometry_preview(
                path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), origin=(0, 0, 0)
            )
        assert list(tmp_path.iterdir()) == []

    def test_save_failure_with_absent_destination_creates_nothing(
        self, tmp_path, monkeypatch
    ):
        _install_fake_pyvista(monkeypatch, _FailingImageData)
        path = tmp_path / "preview.vti"
        with pytest.raises(RuntimeError):
            write_geometry_preview(
                path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), origin=(0, 0, 0)
            )
        assert not path.exists()

    @pytest.mark.parametrize(
        "data",
        [
            pytest.param(np.zeros((2, 2)), id="two-dimensional"),
            pytest.param(np.zeros((2, 2, 2, 2)), id="four-dimensional"),
        ],
    )
    def test_invalid_data_is_rejected_before_image_construction(
        self, tmp_path, monkeypatch, data
    ):
        image_class = _install_fake_pyvista(monkeypatch)
        with pytest.raises(ValueError, match="3D"):
            write_geometry_preview(
                tmp_path / "preview.vti", data, (1, 1, 1), origin=(0, 0, 0)
            )
        assert image_class.instances == []

    @pytest.mark.parametrize(
        "spacing",
        [
            pytest.param((1, 1), id="two-values"),
            pytest.param((1, 1, 0), id="zero"),
            pytest.param((1, 1, -1), id="negative"),
            pytest.param((1, 1, float("nan")), id="nan"),
            pytest.param((1, 1, float("inf")), id="infinity"),
        ],
    )
    def test_invalid_spacing_is_rejected_before_image_construction(
        self, tmp_path, monkeypatch, spacing
    ):
        image_class = _install_fake_pyvista(monkeypatch)
        with pytest.raises(ValueError, match="spacing"):
            write_geometry_preview(
                tmp_path / "preview.vti",
                np.zeros((1, 1, 1), dtype=np.int16),
                spacing,
                origin=(0, 0, 0),
            )
        assert image_class.instances == []

    @pytest.mark.parametrize(
        "origin",
        [
            pytest.param((0, 0), id="two-values"),
            pytest.param((0, 0, float("nan")), id="nan"),
            pytest.param((0, float("inf"), 0), id="infinity"),
        ],
    )
    def test_invalid_origin_is_rejected_before_image_construction(
        self, tmp_path, monkeypatch, origin
    ):
        image_class = _install_fake_pyvista(monkeypatch)
        with pytest.raises(ValueError, match="origin"):
            write_geometry_preview(
                tmp_path / "preview.vti",
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                origin=origin,
            )
        assert image_class.instances == []

    def test_invalid_tags_are_rejected_before_image_construction(
        self, tmp_path, monkeypatch
    ):
        image_class = _install_fake_pyvista(monkeypatch)
        with pytest.raises(ValueError, match="shape"):
            write_geometry_preview(
                tmp_path / "preview.vti",
                np.zeros((1, 1, 1), dtype=np.int16),
                (1, 1, 1),
                origin=(0, 0, 0),
                tag_data=np.zeros((2, 2, 2), dtype=np.uint8),
                tag_names=(UNTAGGED_NAME,),
            )
        assert image_class.instances == []

    def test_invalid_preview_does_not_touch_existing_file(self, tmp_path, monkeypatch):
        _install_fake_pyvista(monkeypatch)
        path = tmp_path / "preview.vti"
        path.write_bytes(b"old preview")
        with pytest.raises(ValueError):
            write_geometry_preview(
                path, np.zeros((2, 2)), (1, 1, 1), origin=(0, 0, 0)
            )
        assert path.read_bytes() == b"old preview"
