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

"""Unit coverage for the shared geometry-import schema helpers."""

import json

import h5py
import numpy as np
import pytest

from gprMax.geometry_tags import UNTAGGED_NAME, validate_geometry_tag
from gprMax.toolboxes.GeometryImport.common import (
    build_tag_volume,
    material_key,
    normalise_tag_name,
    unique_normalised_tags,
    validate_material_assignment_entries,
    validate_material_assignment_name,
    write_geometry_hdf5,
    write_null_material_database,
    write_tag_datasets,
)


def _geometry_with_keep_dataset(path):
    with h5py.File(path, "w") as geometry:
        geometry.create_dataset("keep", data=np.arange(3))
        geometry.attrs["keep_attr"] = 7
    return path


class TestMaterialAssignmentNames:
    def test_plain_user_name_is_accepted(self):
        validate_material_assignment_name("concrete")

    def test_name_with_underscore_is_accepted(self):
        validate_material_assignment_name("dry_sand")

    def test_name_with_dash_is_accepted(self):
        validate_material_assignment_name("dry-sand")

    def test_generated_average_marker_is_rejected(self):
        with pytest.raises(ValueError, match="reserved"):
            validate_material_assignment_name("sand+gravel")

    def test_leading_plus_is_rejected(self):
        with pytest.raises(ValueError, match="reserved"):
            validate_material_assignment_name("+sand")

    def test_trailing_plus_is_rejected(self):
        with pytest.raises(ValueError, match="reserved"):
            validate_material_assignment_name("sand+")

    def test_multiple_plus_markers_are_rejected(self):
        with pytest.raises(ValueError, match="reserved"):
            validate_material_assignment_name("a+b+c")

    def test_non_string_is_rejected(self):
        with pytest.raises(TypeError):
            validate_material_assignment_name(None)


class TestMaterialAssignmentEntries:
    def test_non_mapping_entry_is_ignored(self):
        validate_material_assignment_entries({"first": "not-a-mapping"})

    def test_entry_without_name_uses_key(self):
        validate_material_assignment_entries({"sand": {}})

    def test_entry_with_plain_name_is_accepted(self):
        validate_material_assignment_entries({"key": {"name": "sand"}})

    def test_entry_with_generated_name_is_rejected(self):
        with pytest.raises(ValueError, match="reserved"):
            validate_material_assignment_entries({"key": {"name": "sand+gravel"}})

    def test_metadata_original_id_is_checked(self):
        with pytest.raises(ValueError, match="reserved"):
            validate_material_assignment_entries(
                {"key": {"name": "safe", "metadata": {"original_id": "sand+gravel"}}}
            )

    def test_non_string_name_is_ignored(self):
        validate_material_assignment_entries({"key": {"name": 7}})

    def test_non_mapping_metadata_is_ignored(self):
        validate_material_assignment_entries({"key": {"name": "safe", "metadata": []}})

    def test_non_string_original_id_is_ignored(self):
        validate_material_assignment_entries(
            {"key": {"name": "safe", "metadata": {"original_id": 7}}}
        )

    def test_original_id_falls_back_to_key(self):
        validate_material_assignment_entries({"safe": {"name": "display"}})

    def test_invalid_original_id_key_is_checked(self):
        with pytest.raises(ValueError, match="reserved"):
            validate_material_assignment_entries({"sand+gravel": {"name": "safe"}})

    def test_empty_entries_are_accepted(self):
        validate_material_assignment_entries({})


class TestNormaliseTagName:
    def test_simple_name_is_preserved(self):
        assert normalise_tag_name("rock") == "rock"

    def test_spaces_become_underscores(self):
        assert normalise_tag_name("left eye") == "left_eye"

    def test_punctuation_becomes_underscores(self):
        assert normalise_tag_name("left/eye+cornea") == "left_eye_cornea"

    def test_dots_colons_and_dashes_are_preserved(self):
        assert normalise_tag_name("part.one:left-right") == "part.one:left-right"

    def test_leading_separators_are_removed(self):
        assert normalise_tag_name("___rock") == "rock"

    def test_trailing_separators_are_removed(self):
        assert normalise_tag_name("rock___") == "rock"

    def test_mixed_surrounding_separators_are_removed(self):
        assert normalise_tag_name("_.:-rock-.:_") == "rock"

    def test_empty_name_uses_default_fallback(self):
        assert normalise_tag_name("") == "region"

    def test_whitespace_only_name_uses_default_fallback(self):
        assert normalise_tag_name("   \t\n") == "region"

    def test_explicit_valid_fallback_is_used_verbatim(self):
        assert normalise_tag_name("---", fallback="part_7") == "part_7"

    def test_reserved_untagged_name_is_renamed(self):
        assert normalise_tag_name(UNTAGGED_NAME) == "untagged_region"

    def test_reserved_untagged_name_with_spaces_is_renamed(self):
        assert normalise_tag_name(" untagged ") == "untagged_region"

    def test_unicode_letters_are_replaced(self):
        assert normalise_tag_name("caf\u00e9") == "caf"

    def test_non_string_value_is_converted(self):
        assert normalise_tag_name(12345) == "12345"

    def test_result_starts_with_alphanumeric(self):
        assert normalise_tag_name("--9 lives--") == "9_lives"

    def test_result_can_contain_colon(self):
        assert normalise_tag_name("group:part") == "group:part"

    def test_result_is_valid_geometry_tag(self):
        result = normalise_tag_name("some name/with punctuation")
        assert validate_geometry_tag(result) == result

    def test_invalid_fallback_is_rejected(self):
        with pytest.raises(ValueError):
            normalise_tag_name("", fallback="bad fallback?")

    def test_fallback_untagged_is_renamed(self):
        assert normalise_tag_name("", fallback="untagged") == "untagged_region"

    def test_long_name_is_not_truncated(self):
        name = "a" * 200
        assert normalise_tag_name(name) == name

    def test_name_is_stripped_before_replacement(self):
        assert normalise_tag_name("  rock  ") == "rock"

    def test_multiple_spaces_collapse_to_one_underscore(self):
        assert normalise_tag_name("left   eye") == "left_eye"

    def test_repeated_punctuation_collapses_to_one_underscore(self):
        assert normalise_tag_name("left///eye") == "left_eye"


class TestUniqueNormalisedTags:
    def test_empty_sequence_returns_empty_tuple(self):
        assert unique_normalised_tags(()) == ()

    def test_distinct_names_are_preserved_in_order(self):
        assert unique_normalised_tags(("rock", "soil", "air")) == ("rock", "soil", "air")

    def test_duplicate_normalised_names_get_suffixes(self):
        assert unique_normalised_tags(("left eye", "left eye", "left eye")) == (
            "left_eye",
            "left_eye_2",
            "left_eye_3",
        )

    def test_names_that_normalise_differently_do_not_collide(self):
        assert unique_normalised_tags(("left eye", "left-eye")) == ("left_eye", "left-eye")

    def test_existing_suffix_is_respected(self):
        assert unique_normalised_tags(("a", "a", "a_2")) == ("a", "a_2", "a_2_2")

    def test_generated_suffix_does_not_collide_with_later_name(self):
        assert unique_normalised_tags(("a", "a", "a_2", "a")) == (
            "a",
            "a_2",
            "a_2_2",
            "a_3",
        )

    def test_empty_names_use_indexed_fallbacks(self):
        assert unique_normalised_tags(("", "")) == ("region_1", "region_2")

    def test_untagged_names_are_renamed(self):
        assert unique_normalised_tags(("untagged", "untagged")) == (
            "untagged_region",
            "untagged_region_2",
        )

    def test_non_string_names_are_converted(self):
        assert unique_normalised_tags((1, 2)) == ("1", "2")

    def test_long_duplicate_names_are_suffixed(self):
        name = "x" * 100
        assert unique_normalised_tags((name, name)) == (name, f"{name}_2")

    def test_order_is_stable_with_many_duplicates(self):
        result = unique_normalised_tags(tuple("part" for _ in range(20)))
        assert result[0] == "part"
        assert result[1] == "part_2"
        assert result[19] == "part_20"
        assert len(set(result)) == 20

    def test_different_punctuation_can_merge_after_normalisation(self):
        assert unique_normalised_tags(("a b", "a/b", "a+b")) == ("a_b", "a_b_2", "a_b_3")

    def test_result_is_tuple(self):
        assert isinstance(unique_normalised_tags(("a",)), tuple)

    def test_single_empty_name_uses_first_indexed_fallback(self):
        assert unique_normalised_tags(("",)) == ("region_1",)

    def test_indexed_fallback_can_still_collide(self):
        assert unique_normalised_tags(("region_2", "", "")) == (
            "region_2",
            "region_2_2",
            "region_3",
        )


class TestMaterialKey:
    def test_key_contains_zero_padded_index(self):
        assert material_key(0, "sand") == "material_000_sand"

    def test_key_contains_three_digit_index(self):
        assert material_key(7, "sand") == "material_007_sand"

    def test_key_keeps_four_digit_index(self):
        assert material_key(1234, "sand") == "material_1234_sand"

    def test_spaces_become_underscores(self):
        assert material_key(1, "dry sand") == "material_001_dry_sand"

    def test_plus_becomes_underscore(self):
        assert material_key(1, "sand+gravel") == "material_001_sand_gravel"

    def test_leading_separators_are_removed(self):
        assert material_key(1, "---sand") == "material_001_sand"

    def test_trailing_separators_are_removed(self):
        assert material_key(1, "sand---") == "material_001_sand"

    def test_empty_name_uses_material_fallback(self):
        assert material_key(1, "") == "material_001_material"

    def test_name_starting_with_digit_gets_prefix(self):
        assert material_key(1, "7up") == "material_001_m_7up"

    def test_name_starting_with_dot_is_stripped(self):
        assert material_key(1, ".hidden") == "material_001_hidden"

    def test_name_starting_with_dash_is_stripped(self):
        assert material_key(1, "-hidden") == "material_001_hidden"

    def test_unicode_name_is_replaced(self):
        assert material_key(1, "caf\u00e9") == "material_001_caf"

    def test_key_is_deterministic(self):
        assert material_key(3, "x y") == material_key(3, "x y")

    def test_different_indices_produce_different_keys(self):
        assert material_key(1, "sand") != material_key(2, "sand")

    def test_key_starts_with_letter(self):
        assert material_key(0, "1").startswith("material_")

    def test_colon_is_replaced(self):
        assert material_key(1, "group:part") == "material_001_group_part"

    def test_non_string_name_is_converted(self):
        assert material_key(1, 42) == "material_001_m_42"


class TestBuildTagVolume:
    def test_no_components_returns_none(self):
        tags, names = build_tag_volume(np.full((2, 2, 2), -1, dtype=np.int16), ())
        assert tags is None
        assert names == (UNTAGGED_NAME,)

    def test_all_untagged_components_return_none(self):
        tags, names = build_tag_volume(
            np.asarray([[[0, 1]]], dtype=np.int16), (None, None)
        )
        assert tags is None
        assert names == (UNTAGGED_NAME,)

    def test_single_tag_is_assigned_id_one(self):
        tags, names = build_tag_volume(np.asarray([[[0]]], dtype=np.int16), ("rock",))
        assert names == (UNTAGGED_NAME, "rock")
        np.testing.assert_array_equal(tags, [[[1]]])

    def test_negative_cells_remain_zero(self):
        components = np.asarray([[[-1, 0]]], dtype=np.int16)
        tags, names = build_tag_volume(components, ("rock",))
        assert names == (UNTAGGED_NAME, "rock")
        np.testing.assert_array_equal(tags, [[[0, 1]]])

    def test_duplicate_tags_share_one_id(self):
        components = np.asarray([[[0, 1, 2]]], dtype=np.int16)
        tags, names = build_tag_volume(components, ("rock", "rock", "soil"))
        assert names == (UNTAGGED_NAME, "rock", "soil")
        np.testing.assert_array_equal(tags, [[[1, 1, 2]]])

    def test_none_tag_between_named_tags_uses_zero(self):
        components = np.asarray([[[0, 1, 2]]], dtype=np.int16)
        tags, names = build_tag_volume(components, ("rock", None, "soil"))
        assert names == (UNTAGGED_NAME, "rock", "soil")
        np.testing.assert_array_equal(tags, [[[1, 0, 2]]])

    def test_uint8_is_used_for_255_names(self):
        components = np.arange(255, dtype=np.int16).reshape(1, 15, 17)
        tags, names = build_tag_volume(
            components, tuple(f"part_{index}" for index in range(255))
        )
        assert len(names) == 256
        assert tags.dtype == np.uint8

    def test_uint16_is_used_for_256_names(self):
        components = np.arange(256, dtype=np.int16).reshape(1, 16, 16)
        tags, names = build_tag_volume(
            components, tuple(f"part_{index}" for index in range(256))
        )
        assert len(names) == 257
        assert tags.dtype == np.uint16

    def test_uint16_is_used_for_65535_names(self):
        components = np.arange(65535, dtype=np.int32).reshape(1, 255, 257)
        tags, names = build_tag_volume(
            components, tuple(f"part_{index}" for index in range(65535))
        )
        assert len(names) == 65536
        assert tags.dtype == np.uint16

    def test_uint32_is_used_for_65536_names(self):
        components = np.arange(65536, dtype=np.int32).reshape(1, 256, 256)
        tags, names = build_tag_volume(
            components, tuple(f"part_{index}" for index in range(65536))
        )
        assert len(names) == 65537
        assert tags.dtype == np.uint32

    def test_non_3d_component_grid_is_rejected(self):
        with pytest.raises(ValueError, match="3D"):
            build_tag_volume(np.zeros((2, 2), dtype=np.int16), ("rock",))

    def test_component_index_outside_tags_is_rejected(self):
        with pytest.raises(ValueError, match="absent"):
            build_tag_volume(np.asarray([[[2]]], dtype=np.int16), ("rock", "soil"))

    def test_negative_component_index_is_not_checked_against_tags(self):
        tags, names = build_tag_volume(np.asarray([[[-99]]], dtype=np.int16), ())
        assert tags is None
        assert names == (UNTAGGED_NAME,)

    def test_invalid_tag_is_rejected(self):
        with pytest.raises(ValueError):
            build_tag_volume(np.asarray([[[0]]], dtype=np.int16), ("bad tag",))

    def test_reserved_untagged_tag_is_rejected(self):
        with pytest.raises(ValueError, match="reserved"):
            build_tag_volume(np.asarray([[[0]]], dtype=np.int16), (UNTAGGED_NAME,))

    def test_empty_component_grid_returns_none(self):
        tags, names = build_tag_volume(np.empty((0, 0, 0), dtype=np.int16), ())
        assert tags is None
        assert names == (UNTAGGED_NAME,)

    def test_shape_is_preserved(self):
        components = np.zeros((2, 3, 4), dtype=np.int16)
        tags, names = build_tag_volume(components, ("rock",))
        assert tags.shape == (2, 3, 4)

    def test_names_order_follows_first_appearance(self):
        components = np.asarray([[[0, 1, 2]]], dtype=np.int16)
        tags, names = build_tag_volume(components, ("soil", "rock", "soil"))
        assert names == (UNTAGGED_NAME, "soil", "rock")
        np.testing.assert_array_equal(tags, [[[1, 2, 1]]])

    def test_all_negative_cells_with_tags_still_returns_volume(self):
        components = np.asarray([[[-1, -1]]], dtype=np.int16)
        tags, names = build_tag_volume(components, ("rock",))
        assert names == (UNTAGGED_NAME, "rock")
        np.testing.assert_array_equal(tags, [[[0, 0]]])

    def test_unreferenced_tags_are_still_catalogued(self):
        components = np.asarray([[[0]]], dtype=np.int16)
        tags, names = build_tag_volume(components, ("rock", "unused"))
        assert names == (UNTAGGED_NAME, "rock", "unused")
        np.testing.assert_array_equal(tags, [[[1]]])

    def test_large_negative_values_are_ignored(self):
        components = np.asarray([[[-1000]]], dtype=np.int32)
        tags, names = build_tag_volume(components, ("rock",))
        assert tags is not None
        assert names == (UNTAGGED_NAME, "rock")
        np.testing.assert_array_equal(tags, [[[0]]])


class TestWriteTagDatasets:
    def test_absent_tags_write_nothing(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            write_tag_datasets(output, None, None, shape=(1, 1, 1))
        with h5py.File(path) as output:
            assert "tag_data" not in output
            assert "tag_names" not in output
            assert "GeometryTagsSchemaVersion" not in output.attrs

    def test_empty_names_without_data_write_nothing(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            write_tag_datasets(output, None, (), shape=(1, 1, 1))
        with h5py.File(path) as output:
            assert "tag_data" not in output

    def test_only_untagged_name_without_data_writes_nothing(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            write_tag_datasets(output, None, (UNTAGGED_NAME,), shape=(1, 1, 1))
        with h5py.File(path) as output:
            assert "tag_data" not in output

    def test_tags_write_datasets_and_schema_version(self, tmp_path):
        path = tmp_path / "tags.h5"
        tags = np.asarray([[[1]]], dtype=np.uint8)
        with h5py.File(path, "w") as output:
            write_tag_datasets(
                output, tags, (UNTAGGED_NAME, "rock"), shape=(1, 1, 1)
            )
        with h5py.File(path) as output:
            np.testing.assert_array_equal(output["tag_data"][:], tags)
            assert [value.decode() for value in output["tag_names"][:]] == [
                UNTAGGED_NAME,
                "rock",
            ]
            assert int(output.attrs["GeometryTagsSchemaVersion"]) == 1

    def test_tags_can_be_written_without_compression(self, tmp_path):
        path = tmp_path / "tags.h5"
        tags = np.asarray([[[1]]], dtype=np.uint8)
        with h5py.File(path, "w") as output:
            write_tag_datasets(
                output,
                tags,
                (UNTAGGED_NAME, "rock"),
                shape=(1, 1, 1),
                compression=None,
            )
        with h5py.File(path) as output:
            np.testing.assert_array_equal(output["tag_data"][:], tags)

    def test_wrong_shape_is_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="shape"):
                write_tag_datasets(
                    output,
                    np.zeros((2, 2, 2), dtype=np.uint8),
                    (UNTAGGED_NAME, "rock"),
                    shape=(1, 1, 1),
                )

    def test_signed_dtype_is_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="unsigned"):
                write_tag_datasets(
                    output,
                    np.zeros((1, 1, 1), dtype=np.int8),
                    (UNTAGGED_NAME, "rock"),
                    shape=(1, 1, 1),
                )

    def test_float_dtype_is_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="unsigned"):
                write_tag_datasets(
                    output,
                    np.zeros((1, 1, 1), dtype=float),
                    (UNTAGGED_NAME, "rock"),
                    shape=(1, 1, 1),
                )

    def test_names_without_data_are_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="without tag_data"):
                write_tag_datasets(
                    output, None, (UNTAGGED_NAME, "rock"), shape=(1, 1, 1)
                )

    def test_data_without_names_is_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="untagged"):
                write_tag_datasets(
                    output,
                    np.zeros((1, 1, 1), dtype=np.uint8),
                    None,
                    shape=(1, 1, 1),
                )

    def test_names_must_start_with_untagged(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="untagged"):
                write_tag_datasets(
                    output,
                    np.zeros((1, 1, 1), dtype=np.uint8),
                    ("rock",),
                    shape=(1, 1, 1),
                )

    def test_duplicate_names_are_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="unique"):
                write_tag_datasets(
                    output,
                    np.zeros((1, 1, 1), dtype=np.uint8),
                    (UNTAGGED_NAME, "rock", "rock"),
                    shape=(1, 1, 1),
                )

    def test_invalid_nonzero_name_is_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError):
                write_tag_datasets(
                    output,
                    np.zeros((1, 1, 1), dtype=np.uint8),
                    (UNTAGGED_NAME, "bad tag"),
                    shape=(1, 1, 1),
                )

    def test_repeated_untagged_nonzero_name_is_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="unique"):
                write_tag_datasets(
                    output,
                    np.zeros((1, 1, 1), dtype=np.uint8),
                    (UNTAGGED_NAME, UNTAGGED_NAME),
                    shape=(1, 1, 1),
                )

    def test_tag_id_outside_names_is_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="absent"):
                write_tag_datasets(
                    output,
                    np.full((1, 1, 1), 2, dtype=np.uint8),
                    (UNTAGGED_NAME, "rock"),
                    shape=(1, 1, 1),
                )

    def test_empty_tag_names_are_rejected(self, tmp_path):
        path = tmp_path / "tags.h5"
        with h5py.File(path, "w") as output:
            with pytest.raises(ValueError, match="untagged"):
                write_tag_datasets(
                    output,
                    np.zeros((1, 1, 1), dtype=np.uint8),
                    (),
                    shape=(1, 1, 1),
                )


class TestWriteGeometryHdf5Success:
    def test_minimal_file_contains_data_and_attributes(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(path, np.zeros((2, 3, 4), dtype=np.int16), (1e-3, 2e-3, 3e-3))
        with h5py.File(path) as geometry:
            np.testing.assert_array_equal(geometry["data"][:], np.zeros((2, 3, 4)))
            np.testing.assert_array_equal(geometry.attrs["dx_dy_dz"], (1e-3, 2e-3, 3e-3))
            np.testing.assert_array_equal(geometry.attrs["shape_nxyz"], (2, 3, 4))
            assert "origin_xyz" not in geometry.attrs
            assert "material_keys" not in geometry
            assert "MaterialDatabase" not in geometry.attrs
            assert "tag_data" not in geometry

    def test_data_is_stored_as_signed_int16(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(path, np.asarray([[[0, 1]]], dtype=np.uint8), (1, 1, 1))
        with h5py.File(path) as geometry:
            assert geometry["data"].dtype == np.int16

    def test_origin_is_written_when_supplied(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(
            path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), origin=(0.1, 0.2, 0.3)
        )
        with h5py.File(path) as geometry:
            np.testing.assert_array_equal(geometry.attrs["origin_xyz"], (0.1, 0.2, 0.3))

    def test_material_keys_are_written(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(
            path,
            np.asarray([[[0, 1]]], dtype=np.int16),
            (1, 1, 1),
            material_keys=("first", "second"),
        )
        with h5py.File(path) as geometry:
            assert [value.decode() for value in geometry["material_keys"][:]] == [
                "first",
                "second",
            ]

    def test_material_database_metadata_is_written(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(
            path,
            np.zeros((1, 1, 1), dtype=np.int16),
            (1, 1, 1),
            material_database="database_1",
        )
        with h5py.File(path) as geometry:
            assert geometry.attrs["MaterialDatabase"] == "database_1"
            assert int(geometry.attrs["MaterialDatabaseSchemaVersion"]) == 1

    def test_tags_are_written_when_supplied(self, tmp_path):
        path = tmp_path / "geometry.h5"
        tags = np.asarray([[[1, 0]]], dtype=np.uint8)
        write_geometry_hdf5(
            path,
            np.asarray([[[0, -1]]], dtype=np.int16),
            (1, 1, 1),
            tag_data=tags,
            tag_names=(UNTAGGED_NAME, "rock"),
        )
        with h5py.File(path) as geometry:
            np.testing.assert_array_equal(geometry["tag_data"][:], tags)
            assert [value.decode() for value in geometry["tag_names"][:]] == [
                UNTAGGED_NAME,
                "rock",
            ]
            assert int(geometry.attrs["GeometryTagsSchemaVersion"]) == 1

    def test_compression_none_is_supported(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(
            path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1), compression=None
        )
        with h5py.File(path) as geometry:
            assert "data" in geometry

    def test_compression_gzip_is_supported(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(
            path,
            np.zeros((2, 2, 2), dtype=np.int16),
            (1, 1, 1),
            compression="gzip",
        )
        with h5py.File(path) as geometry:
            assert geometry["data"].compression == "gzip"

    def test_successful_write_replaces_previous_contents(self, tmp_path):
        path = _geometry_with_keep_dataset(tmp_path / "geometry.h5")
        write_geometry_hdf5(path, np.ones((1, 1, 1), dtype=np.int16), (1, 1, 1))
        with h5py.File(path) as geometry:
            assert list(geometry.keys()) == ["data"]
            assert "keep_attr" not in geometry.attrs
            np.testing.assert_array_equal(geometry["data"][:], np.ones((1, 1, 1)))

    def test_successful_write_leaves_no_staging_files(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(path, np.zeros((1, 1, 1), dtype=np.int16), (1, 1, 1))
        assert sorted(item.name for item in tmp_path.iterdir()) == ["geometry.h5"]

    def test_material_keys_can_be_empty_when_no_cells_are_written(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(
            path,
            np.full((1, 1, 1), -1, dtype=np.int16),
            (1, 1, 1),
            material_keys=(),
        )
        with h5py.File(path) as geometry:
            assert len(geometry["material_keys"]) == 0

    def test_single_axis_spacing_is_written_as_tuple(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(path, np.zeros((1, 1, 1), dtype=np.int16), (1, 2, 3))
        with h5py.File(path) as geometry:
            assert tuple(float(value) for value in geometry.attrs["dx_dy_dz"]) == (1, 2, 3)

    def test_integer_spacing_is_converted_to_float(self, tmp_path):
        path = tmp_path / "geometry.h5"
        write_geometry_hdf5(path, np.zeros((1, 1, 1), dtype=np.int16), (1, 2, 3))
        with h5py.File(path) as geometry:
            assert all(isinstance(float(value), float) for value in geometry.attrs["dx_dy_dz"])

    def test_tags_and_material_metadata_can_be_combined(self, tmp_path):
        path = tmp_path / "geometry.h5"
        tags = np.asarray([[[1, 0]]], dtype=np.uint8)
        write_geometry_hdf5(
            path,
            np.asarray([[[0, -1]]], dtype=np.int16),
            (1, 1, 1),
            origin=(0, 0, 0),
            material_keys=("sand",),
            material_database="database_1",
            tag_data=tags,
            tag_names=(UNTAGGED_NAME, "rock"),
        )
        with h5py.File(path) as geometry:
            np.testing.assert_array_equal(geometry["tag_data"][:], tags)
            np.testing.assert_array_equal(geometry.attrs["origin_xyz"], (0, 0, 0))
            assert geometry.attrs["MaterialDatabase"] == "database_1"


class TestWriteNullMaterialDatabaseSuccess:
    def test_new_database_contains_expected_keys(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", ("sand", "clay"), source="unit test"
        )
        assert keys == ("material_000_sand", "material_001_clay")
        document = json.loads(path.read_text(encoding="utf-8"))
        assert list(document["materials"]) == list(keys)

    def test_new_database_records_database_id(self, tmp_path):
        path = tmp_path / "materials.json"
        write_null_material_database(path, "geometry_test", ("sand",), source="unit test")
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["database"]["id"] == "geometry_test"

    def test_new_database_entries_have_null_constitutive_values(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", ("sand",), source="unit test"
        )
        entry = json.loads(path.read_text(encoding="utf-8"))["materials"][keys[0]]
        assert entry["model"] == "constant"
        assert entry["base"] == {
            "relative_permittivity": None,
            "electric_conductivity_s_per_m": None,
            "relative_permeability": None,
            "magnetic_conductivity_s_per_m": None,
        }

    def test_new_database_records_source_and_original_id(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", ("sand",), source="unit test"
        )
        entry = json.loads(path.read_text(encoding="utf-8"))["materials"][keys[0]]
        assert entry["metadata"]["source"] == "unit test"
        assert entry["metadata"]["original_id"] == "sand"

    def test_extra_metadata_is_merged(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path,
            "geometry_test",
            ("sand",),
            source="unit test",
            metadata=({"source_labels": [3, 4]},),
        )
        entry = json.loads(path.read_text(encoding="utf-8"))["materials"][keys[0]]
        assert entry["metadata"]["source_labels"] == [3, 4]

    def test_extra_metadata_can_override_source(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path,
            "geometry_test",
            ("sand",),
            source="unit test",
            metadata=({"source": "override"},),
        )
        entry = json.loads(path.read_text(encoding="utf-8"))["materials"][keys[0]]
        assert entry["metadata"]["source"] == "override"

    def test_metadata_length_mismatch_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="one entry per material"):
            write_null_material_database(
                tmp_path / "materials.json",
                "geometry_test",
                ("sand", "clay"),
                source="unit test",
                metadata=({},),
            )

    def test_empty_material_list_writes_empty_database(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", (), source="unit test"
        )
        assert keys == ()
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["materials"] == {}

    def test_existing_compatible_database_is_reused(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", ("sand",), source="unit test"
        )
        original = path.read_bytes()
        assert write_null_material_database(
            path, "geometry_test", ("sand",), source="different"
        ) == keys
        assert path.read_bytes() == original

    def test_existing_database_with_different_id_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        write_null_material_database(path, "geometry_one", ("sand",), source="unit test")
        with pytest.raises(ValueError, match="not compatible"):
            write_null_material_database(
                path, "geometry_two", ("sand",), source="unit test"
            )

    def test_existing_database_with_different_keys_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        write_null_material_database(path, "geometry_test", ("sand",), source="unit test")
        with pytest.raises(ValueError, match="keys which do not match"):
            write_null_material_database(
                path, "geometry_test", ("clay",), source="unit test"
            )

    def test_existing_invalid_json_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_root_list_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_root_string_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text('"database"', encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_database_field_list_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text(json.dumps({"database": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="not compatible"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_database_field_string_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text(json.dumps({"database": "geometry_test"}), encoding="utf-8")
        with pytest.raises(ValueError, match="not compatible"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_materials_field_list_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text(
            json.dumps({"database": {"id": "geometry_test"}, "materials": []}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="not compatible"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_materials_field_string_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text(
            json.dumps({"database": {"id": "geometry_test"}, "materials": "bad"}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="not compatible"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_database_without_materials_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text(
            json.dumps({"database": {"id": "geometry_test"}}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="not compatible"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_database_without_id_is_rejected(self, tmp_path):
        path = tmp_path / "materials.json"
        path.write_text(json.dumps({"materials": {}}), encoding="utf-8")
        with pytest.raises(ValueError, match="not compatible"):
            write_null_material_database(path, "geometry_test", ("sand",), source="unit test")

    def test_existing_database_preserves_user_edits(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", ("sand",), source="unit test"
        )
        document = json.loads(path.read_text(encoding="utf-8"))
        document["materials"][keys[0]]["base"]["relative_permittivity"] = 3.5
        path.write_text(json.dumps(document), encoding="utf-8")
        write_null_material_database(path, "geometry_test", ("sand",), source="again")
        edited = json.loads(path.read_text(encoding="utf-8"))
        assert edited["materials"][keys[0]]["base"]["relative_permittivity"] == 3.5

    def test_material_key_order_matches_indices(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", ("first", "second", "third"), source="unit test"
        )
        assert keys == (
            "material_000_first",
            "material_001_second",
            "material_002_third",
        )

    def test_names_are_converted_to_strings(self, tmp_path):
        path = tmp_path / "materials.json"
        keys = write_null_material_database(
            path, "geometry_test", (1,), source="unit test"
        )
        assert keys == ("material_000_m_1",)

    def test_database_file_is_written_with_trailing_newline(self, tmp_path):
        path = tmp_path / "materials.json"
        write_null_material_database(path, "geometry_test", ("sand",), source="unit test")
        assert path.read_text(encoding="utf-8").endswith("\n")

    def test_database_file_is_human_readable(self, tmp_path):
        path = tmp_path / "materials.json"
        write_null_material_database(path, "geometry_test", ("sand",), source="unit test")
        assert "\n  " in path.read_text(encoding="utf-8")
