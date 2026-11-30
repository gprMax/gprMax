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

"""Focused coverage for label-volume axis, unit, and assignment helpers."""

import csv
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from gprMax.toolboxes.GeometryImport import volume as volume_module
from gprMax.toolboxes.GeometryImport.volume import (
    LABEL_COLUMNS,
    LabelVolume,
    _canonicalise_axis_aligned,
    _integer_labels,
    _nrrd_segment_names,
    _unit_factor,
    load_label_volume,
    read_label_assignments,
    write_label_template,
)


def _write_csv(path, rows, columns=LABEL_COLUMNS):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(label, name="sand", include="y", material="sand", tag=""):
    return {
        "label": label,
        "name": name,
        "include": include,
        "material_name": material,
        "geometry_tag": tag,
    }


def _volume(labels, *, names=None):
    labels = np.asarray(labels)
    return LabelVolume(
        labels=labels,
        spacing_m=(1.0, 1.0, 1.0),
        first_cell_centre_m=(0.0, 0.0, 0.0),
        label_names={} if names is None else names,
        source_format="test",
    )


class TestUnitFactor:
    @pytest.mark.parametrize(
        "unit,expected",
        [
            ("m", 1.0),
            ("meter", 1.0),
            ("metre", 1.0),
            ("mm", 1e-3),
            ("millimeter", 1e-3),
            ("millimetre", 1e-3),
            ("um", 1e-6),
            ("micron", 1e-6),
            ("micrometer", 1e-6),
            ("micrometre", 1e-6),
        ],
    )
    def test_explicit_supported_units(self, unit, expected):
        assert _unit_factor(unit, None) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "unit,expected",
        [
            ("m", 1.0),
            ("M", 1.0),
            ("MM", 1e-3),
            ("millimeter", 1e-3),
            ("UM", 1e-6),
            ("micron", 1e-6),
        ],
    )
    def test_unit_is_case_insensitive(self, unit, expected):
        assert _unit_factor(unit, None) == pytest.approx(expected)

    def test_surrounding_whitespace_is_ignored(self):
        assert _unit_factor("  mm  ", None) == pytest.approx(1e-3)

    def test_surrounding_quotes_are_ignored(self):
        assert _unit_factor('"mm"', None) == pytest.approx(1e-3)

    def test_micro_sign_is_accepted(self):
        assert _unit_factor("\u00b5m", None) == pytest.approx(1e-6)

    def test_greek_mu_is_not_silently_accepted(self):
        with pytest.raises(ValueError, match="Unsupported"):
            _unit_factor("\u03bcm", None)

    def test_auto_uses_encoded_unit(self):
        assert _unit_factor("auto", "mm") == pytest.approx(1e-3)

    def test_auto_uses_encoded_micro_sign(self):
        assert _unit_factor("auto", "\u00b5m") == pytest.approx(1e-6)

    def test_auto_without_encoded_unit_is_rejected(self):
        with pytest.raises(ValueError, match="does not define physical units"):
            _unit_factor("auto", None)

    def test_auto_with_empty_encoded_unit_is_rejected(self):
        with pytest.raises(ValueError, match="Unsupported"):
            _unit_factor("auto", "")

    def test_explicit_unit_overrides_encoded_unit(self):
        assert _unit_factor("m", "mm") == pytest.approx(1.0)

    def test_explicit_unit_overrides_missing_encoded_unit(self):
        assert _unit_factor("mm", None) == pytest.approx(1e-3)

    def test_unknown_unit_is_rejected(self):
        with pytest.raises(ValueError, match="Unsupported or unknown"):
            _unit_factor("furlong", None)

    def test_empty_unit_is_rejected(self):
        with pytest.raises(ValueError, match="Unsupported or unknown"):
            _unit_factor("", None)

    def test_plural_units_are_not_supported(self):
        with pytest.raises(ValueError, match="Unsupported"):
            _unit_factor("millimeters", None)


class TestIntegerLabels:
    def test_small_positive_values_use_uint8(self):
        result = _integer_labels(np.asarray([[[0, 1, 255]]], dtype=np.int64))
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, [[[0, 1, 255]]])

    def test_value_256_uses_uint16(self):
        result = _integer_labels(np.asarray([[[256]]], dtype=np.int64))
        assert result.dtype == np.uint16

    def test_value_65535_uses_uint16(self):
        result = _integer_labels(np.asarray([[[65535]]], dtype=np.int64))
        assert result.dtype == np.uint16

    def test_value_65536_uses_uint32(self):
        result = _integer_labels(np.asarray([[[65536]]], dtype=np.int64))
        assert result.dtype == np.uint32

    def test_negative_values_use_signed_dtype(self):
        result = _integer_labels(np.asarray([[[-1]]], dtype=np.int64))
        assert result.dtype == np.int8
        np.testing.assert_array_equal(result, [[[-1]]])

    def test_negative_128_uses_int8(self):
        result = _integer_labels(np.asarray([[[-128]]], dtype=np.int64))
        assert result.dtype == np.int8

    def test_negative_129_uses_int16(self):
        result = _integer_labels(np.asarray([[[-129]]], dtype=np.int64))
        assert result.dtype == np.int16

    def test_mixed_sign_range_uses_signed_dtype(self):
        result = _integer_labels(np.asarray([[[-1, 127]]], dtype=np.int64))
        assert result.dtype == np.int8

    def test_mixed_sign_range_that_needs_int16(self):
        result = _integer_labels(np.asarray([[[-1, 128]]], dtype=np.int64))
        assert result.dtype == np.int16

    def test_float_integral_values_are_converted(self):
        result = _integer_labels(np.asarray([[[1.0, 2.0]]], dtype=float))
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, [[[1, 2]]])

    def test_float_values_within_tolerance_are_rounded(self):
        result = _integer_labels(np.asarray([[[1.0000001]]], dtype=float))
        np.testing.assert_array_equal(result, [[[1]]])

    def test_float_non_integer_values_are_rejected(self):
        with pytest.raises(ValueError, match="integer-valued"):
            _integer_labels(np.asarray([[[1.5]]], dtype=float))

    def test_float_nan_is_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            _integer_labels(np.asarray([[[float("nan")]]], dtype=float))

    def test_float_infinity_is_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            _integer_labels(np.asarray([[[float("inf")]]], dtype=float))

    def test_float_negative_infinity_is_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            _integer_labels(np.asarray([[[float("-inf")]]], dtype=float))

    def test_complex_values_are_rejected(self):
        with pytest.raises(ValueError, match="complex"):
            _integer_labels(np.asarray([[[1 + 0j]]], dtype=complex))

    def test_boolean_values_are_rejected(self):
        with pytest.raises(ValueError, match="numeric"):
            _integer_labels(np.zeros((1, 1, 1), dtype=bool))

    def test_string_values_are_rejected(self):
        with pytest.raises(ValueError, match="numeric"):
            _integer_labels(np.asarray([[["a"]]], dtype="U1"))

    def test_object_values_are_rejected(self):
        with pytest.raises(ValueError, match="numeric"):
            _integer_labels(np.asarray([[[1]]], dtype=object))

    def test_two_dimensional_input_is_rejected(self):
        with pytest.raises(ValueError, match="three spatial"):
            _integer_labels(np.zeros((2, 2), dtype=np.int16))

    def test_four_dimensional_input_is_rejected(self):
        with pytest.raises(ValueError, match="three spatial"):
            _integer_labels(np.zeros((2, 2, 2, 2), dtype=np.int16))

    def test_empty_volume_is_accepted(self):
        result = _integer_labels(np.empty((0, 0, 0), dtype=float))
        assert result.shape == (0, 0, 0)
        assert result.dtype == np.uint8

    def test_shape_is_preserved(self):
        result = _integer_labels(np.zeros((2, 3, 4), dtype=np.int16))
        assert result.shape == (2, 3, 4)

    def test_output_is_c_contiguous(self):
        source = np.asfortranarray(np.zeros((2, 3, 4), dtype=np.int16))
        result = _integer_labels(source)
        assert result.flags["C_CONTIGUOUS"]

    def test_input_list_is_converted(self):
        result = _integer_labels([[[1, 2], [3, 4]]])
        assert result.shape == (1, 2, 2)
        assert result.dtype == np.uint8

    def test_large_uint32_values_are_preserved(self):
        result = _integer_labels(np.asarray([[[2**32 - 1]]], dtype=np.int64))
        assert result.dtype == np.uint32
        assert int(result[0, 0, 0]) == 2**32 - 1


class TestCanonicaliseAxisAligned:
    def test_identity_geometry_is_preserved(self):
        data = np.arange(24).reshape(2, 3, 4)
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data,
            np.diag([2.0, 3.0, 4.0]),
            (10.0, 20.0, 30.0),
            unit_factor=1.0,
        )
        np.testing.assert_array_equal(canonical, data)
        assert spacing == (2.0, 3.0, 4.0)
        assert origin == (10.0, 20.0, 30.0)

    def test_unit_factor_scales_spacing_and_origin(self):
        data = np.zeros((2, 3, 4), dtype=np.int16)
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data,
            np.diag([2.0, 3.0, 4.0]),
            (10.0, 20.0, 30.0),
            unit_factor=1e-3,
        )
        assert canonical.shape == (2, 3, 4)
        assert spacing == pytest.approx((0.002, 0.003, 0.004))
        assert origin == pytest.approx((0.01, 0.02, 0.03))

    def test_axis_permutation_reorders_data_and_spacing(self):
        data = np.arange(24).reshape(2, 3, 4)
        vectors = np.asarray(
            [
                [0.0, 2.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 4.0],
            ]
        )
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data, vectors, (1.0, 2.0, 3.0), unit_factor=1.0
        )
        np.testing.assert_array_equal(canonical, np.transpose(data, (1, 0, 2)))
        assert canonical.shape == (3, 2, 4)
        assert spacing == (3.0, 2.0, 4.0)
        assert origin == (1.0, 2.0, 3.0)

    def test_axis_permutation_with_unit_conversion(self):
        data = np.zeros((2, 3, 4), dtype=np.int16)
        vectors = np.asarray(
            [
                [0.0, 2000.0, 0.0],
                [3000.0, 0.0, 0.0],
                [0.0, 0.0, 4000.0],
            ]
        )
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data, vectors, (1000.0, 2000.0, 3000.0), unit_factor=1e-3
        )
        assert canonical.shape == (3, 2, 4)
        assert spacing == pytest.approx((3.0, 2.0, 4.0))
        assert origin == pytest.approx((1.0, 2.0, 3.0))

    def test_negative_first_axis_flips_data_and_moves_origin(self):
        data = np.asarray([[[0]], [[1]], [[2]]])
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data,
            np.diag([-2.0, 1.0, 1.0]),
            (10.0, 0.0, 0.0),
            unit_factor=1.0,
        )
        np.testing.assert_array_equal(canonical, np.asarray([[[2]], [[1]], [[0]]]))
        assert spacing == (2.0, 1.0, 1.0)
        assert origin == (6.0, 0.0, 0.0)

    def test_negative_second_axis_flips_data_and_moves_origin(self):
        data = np.arange(6).reshape(1, 3, 2)
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data,
            np.diag([1.0, -3.0, 1.0]),
            (0.0, 20.0, 0.0),
            unit_factor=1.0,
        )
        np.testing.assert_array_equal(canonical, np.flip(data, axis=1))
        assert spacing == (1.0, 3.0, 1.0)
        assert origin == (0.0, 14.0, 0.0)

    def test_negative_third_axis_flips_data_and_moves_origin(self):
        data = np.arange(8).reshape(1, 1, 8)
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data,
            np.diag([1.0, 1.0, -4.0]),
            (0.0, 0.0, 30.0),
            unit_factor=1.0,
        )
        np.testing.assert_array_equal(canonical, np.flip(data, axis=2))
        assert spacing == (1.0, 1.0, 4.0)
        assert origin == (0.0, 0.0, 2.0)

    def test_negative_permuted_axis_flips_after_transpose(self):
        data = np.arange(6).reshape(2, 3, 1)
        vectors = np.asarray(
            [
                [0.0, -2.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 4.0],
            ]
        )
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data, vectors, (0.0, 10.0, 0.0), unit_factor=1.0
        )
        expected = np.flip(np.transpose(data, (1, 0, 2)), axis=1)
        np.testing.assert_array_equal(canonical, expected)
        assert spacing == (3.0, 2.0, 4.0)
        assert origin == (0.0, 8.0, 0.0)

    def test_non_unit_vector_length_sets_spacing(self):
        data = np.zeros((1, 1, 1), dtype=np.int16)
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data,
            np.diag([10.0, 20.0, 30.0]),
            (0.0, 0.0, 0.0),
            unit_factor=1.0,
        )
        assert spacing == (10.0, 20.0, 30.0)
        assert origin == (0.0, 0.0, 0.0)

    def test_duplicate_physical_axes_are_rejected(self):
        with pytest.raises(ValueError, match="map uniquely"):
            _canonicalise_axis_aligned(
                np.zeros((1, 1, 1)),
                np.asarray(
                    [
                        [1.0, 0.0, 0.0],
                        [2.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
                (0.0, 0.0, 0.0),
                unit_factor=1.0,
            )

    def test_zero_spacing_is_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            _canonicalise_axis_aligned(
                np.zeros((1, 1, 1)),
                np.diag([0.0, 1.0, 1.0]),
                (0.0, 0.0, 0.0),
                unit_factor=1.0,
            )

    def test_negative_zero_length_vector_is_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            _canonicalise_axis_aligned(
                np.zeros((1, 1, 1)),
                np.asarray(
                    [
                        [0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
                (0.0, 0.0, 0.0),
                unit_factor=1.0,
            )

    def test_wrong_axis_vector_shape_is_rejected(self):
        with pytest.raises(ValueError, match="three spatial"):
            _canonicalise_axis_aligned(
                np.zeros((1, 1, 1)),
                np.diag([1.0, 1.0]),
                (0.0, 0.0, 0.0),
                unit_factor=1.0,
            )

    def test_oblique_axis_is_rejected(self):
        vectors = np.diag([1.0, 1.0, 1.0])
        vectors[0, 1] = 0.001
        with pytest.raises(ValueError, match="Oblique"):
            _canonicalise_axis_aligned(
                np.zeros((1, 1, 1)),
                vectors,
                (0.0, 0.0, 0.0),
                unit_factor=1.0,
            )

    def test_sheared_axis_is_rejected(self):
        vectors = np.asarray(
            [
                [1.0, 0.5, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        with pytest.raises(ValueError, match="Oblique"):
            _canonicalise_axis_aligned(
                np.zeros((1, 1, 1)),
                vectors,
                (0.0, 0.0, 0.0),
                unit_factor=1.0,
            )

    def test_small_axis_deviation_within_tolerance_is_accepted(self):
        vectors = np.diag([1.0, 1.0, 1.0])
        vectors[0, 1] = 1e-7
        canonical, spacing, origin = _canonicalise_axis_aligned(
            np.zeros((1, 1, 1)),
            vectors,
            (0.0, 0.0, 0.0),
            unit_factor=1.0,
        )
        assert canonical.shape == (1, 1, 1)
        assert spacing == pytest.approx((1.0, 1.0, 1.0))

    def test_negative_direction_magnitude_is_normalised(self):
        data = np.asarray([[[0]], [[1]]])
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data,
            np.diag([-5.0, 5.0, 5.0]),
            (10.0, 0.0, 0.0),
            unit_factor=1.0,
        )
        np.testing.assert_array_equal(canonical, np.flip(data, axis=0))
        assert spacing == (5.0, 5.0, 5.0)
        assert origin == (5.0, 0.0, 0.0)

    def test_output_is_c_contiguous(self):
        data = np.asfortranarray(np.zeros((2, 3, 4), dtype=np.int16))
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data, np.diag([1.0, 1.0, 1.0]), (0.0, 0.0, 0.0), unit_factor=1.0
        )
        assert canonical.flags["C_CONTIGUOUS"]

    def test_data_dtype_is_preserved(self):
        data = np.zeros((2, 2, 2), dtype=np.int16)
        canonical, spacing, origin = _canonicalise_axis_aligned(
            data, np.diag([1.0, 1.0, 1.0]), (0.0, 0.0, 0.0), unit_factor=1.0
        )
        assert canonical.dtype == np.int16

    def test_axis_vectors_are_not_modified(self):
        vectors = np.diag([1.0, -2.0, 3.0])
        original = vectors.copy()
        _canonicalise_axis_aligned(
            np.zeros((2, 2, 2)),
            vectors,
            (1.0, 2.0, 3.0),
            unit_factor=1.0,
        )
        np.testing.assert_array_equal(vectors, original)


class TestNrrdSegmentNames:
    def test_segment_name_and_label_value_are_mapped(self):
        header = {"Segment0_Name": "Skin", "Segment0_LabelValue": 1}
        assert _nrrd_segment_names(header) == {1: "Skin"}

    def test_multiple_segments_are_mapped(self):
        header = {
            "Segment0_Name": "Skin",
            "Segment0_LabelValue": 1,
            "Segment1_Name": "Bone",
            "Segment1_LabelValue": 2,
        }
        assert _nrrd_segment_names(header) == {1: "Skin", 2: "Bone"}

    def test_name_without_label_value_is_ignored(self):
        assert _nrrd_segment_names({"Segment0_Name": "Skin"}) == {}

    def test_label_value_without_name_is_ignored(self):
        assert _nrrd_segment_names({"Segment0_LabelValue": 1}) == {}

    def test_non_segment_keys_are_ignored(self):
        header = {"Segment0_Name": "Skin", "Segment0_LabelValue": 1, "other": 2}
        assert _nrrd_segment_names(header) == {1: "Skin"}

    def test_key_not_ending_in_name_is_ignored(self):
        header = {"Segment0_NameX": "Skin", "Segment0_LabelValue": 1}
        assert _nrrd_segment_names(header) == {}

    def test_empty_header_returns_empty_mapping(self):
        assert _nrrd_segment_names({}) == {}

    def test_numeric_string_label_value_is_converted(self):
        header = {"Segment0_Name": "Skin", "Segment0_LabelValue": "7"}
        assert _nrrd_segment_names(header) == {7: "Skin"}

    def test_non_string_name_is_converted(self):
        header = {"Segment0_Name": 42, "Segment0_LabelValue": 1}
        assert _nrrd_segment_names(header) == {1: "42"}

    def test_duplicate_label_value_keeps_last_name(self):
        header = {
            "Segment0_Name": "Skin",
            "Segment0_LabelValue": 1,
            "Segment1_Name": "Bone",
            "Segment1_LabelValue": 1,
        }
        assert _nrrd_segment_names(header) == {1: "Bone"}

    def test_empty_name_is_preserved(self):
        header = {"Segment0_Name": "", "Segment0_LabelValue": 1}
        assert _nrrd_segment_names(header) == {1: ""}


class TestWriteLabelTemplate:
    def test_header_columns_are_written(self, tmp_path):
        path = write_label_template(_volume([[[0, 1]]]), tmp_path / "labels.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream))
        assert header == list(LABEL_COLUMNS)

    def test_labels_are_sorted(self, tmp_path):
        path = write_label_template(_volume([[[2, 0, 1]]]), tmp_path / "labels.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [int(row["label"]) for row in rows] == [0, 1, 2]

    def test_label_zero_is_excluded(self, tmp_path):
        path = write_label_template(_volume([[[0, 1]]]), tmp_path / "labels.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["include"] == "n"

    def test_nonzero_labels_are_included(self, tmp_path):
        path = write_label_template(_volume([[[0, 1, 2]]]), tmp_path / "labels.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[1]["include"] == "y"
        assert rows[2]["include"] == "y"

    def test_material_name_defaults_to_source_name(self, tmp_path):
        path = write_label_template(
            _volume([[[1]]], names={1: "sand"}), tmp_path / "labels.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["name"] == "sand"
        assert row["material_name"] == "sand"

    def test_missing_source_name_uses_label_fallback(self, tmp_path):
        path = write_label_template(_volume([[[7]]]), tmp_path / "labels.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["name"] == "label_7"

    def test_geometry_tag_is_normalised(self, tmp_path):
        path = write_label_template(
            _volume([[[1]]], names={1: "left eye"}), tmp_path / "labels.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["geometry_tag"] == "left_eye"

    def test_duplicate_source_names_get_unique_tags(self, tmp_path):
        path = write_label_template(
            _volume([[[1, 2]]], names={1: "left eye", 2: "left eye"}),
            tmp_path / "labels.csv",
        )
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["geometry_tag"] == "left_eye"
        assert rows[1]["geometry_tag"] == "left_eye_2"

    def test_reserved_untagged_name_is_renamed(self, tmp_path):
        path = write_label_template(
            _volume([[[1]]], names={1: "untagged"}), tmp_path / "labels.csv"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["geometry_tag"] == "untagged_region"

    def test_existing_file_is_not_overwritten_by_default(self, tmp_path):
        path = tmp_path / "labels.csv"
        path.write_text("keep", encoding="utf-8")
        with pytest.raises(FileExistsError):
            write_label_template(_volume([[[1]]]), path)
        assert path.read_text(encoding="utf-8") == "keep"

    def test_overwrite_replaces_existing_file(self, tmp_path):
        path = tmp_path / "labels.csv"
        path.write_text("old", encoding="utf-8")
        write_label_template(_volume([[[1]]]), path, overwrite=True)
        assert "label" in path.read_text(encoding="utf-8")

    def test_parent_directory_is_created(self, tmp_path):
        path = write_label_template(
            _volume([[[1]]]), tmp_path / "nested" / "labels.csv"
        )
        assert path.is_file()

    def test_empty_volume_writes_header_only(self, tmp_path):
        path = write_label_template(
            _volume(np.empty((0, 0, 0), dtype=np.int16)), tmp_path / "labels.csv"
        )
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert lines[0] == ",".join(LABEL_COLUMNS)

    def test_file_uses_lf_line_endings(self, tmp_path):
        path = write_label_template(_volume([[[1]]]), tmp_path / "labels.csv")
        assert "\r\n" not in path.read_text(encoding="utf-8")

    def test_returns_target_path(self, tmp_path):
        target = tmp_path / "labels.csv"
        assert write_label_template(_volume([[[1]]]), target) == target


class TestReadLabelAssignments:
    def test_single_assignment_is_read(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1)])
        assignments = read_label_assignments(path)
        assert len(assignments) == 1
        assert assignments[0].label == 1
        assert assignments[0].name == "sand"
        assert assignments[0].include is True
        assert assignments[0].material_name == "sand"
        assert assignments[0].geometry_tag == "sand"

    def test_multiple_assignments_preserve_order(self, tmp_path):
        path = _write_csv(
            tmp_path / "labels.csv",
            [_row(2, name="clay"), _row(1, name="sand")],
        )
        assignments = read_label_assignments(path)
        assert [assignment.label for assignment in assignments] == [2, 1]

    def test_missing_columns_are_rejected(self, tmp_path):
        path = _write_csv(
            tmp_path / "labels.csv",
            [{"label": 1, "name": "sand", "include": "y"}],
            columns=("label", "name", "include"),
        )
        with pytest.raises(ValueError, match="missing columns"):
            read_label_assignments(path)

    def test_duplicate_label_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1), _row(1)])
        with pytest.raises(ValueError, match="more than once"):
            read_label_assignments(path)

    @pytest.mark.parametrize("value", ["y", "yes", "true", "1", " Y ", "TRUE"])
    def test_true_include_variants(self, tmp_path, value):
        path = _write_csv(tmp_path / "labels.csv", [_row(1, include=value)])
        assert read_label_assignments(path)[0].include is True

    @pytest.mark.parametrize("value", ["n", "no", "false", "0", " N ", "FALSE"])
    def test_false_include_variants(self, tmp_path, value):
        path = _write_csv(
            tmp_path / "labels.csv", [_row(1, include=value, material="")]
        )
        assert read_label_assignments(path)[0].include is False

    def test_invalid_include_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1, include="maybe")])
        with pytest.raises(ValueError, match="include must be"):
            read_label_assignments(path)

    def test_included_label_requires_material(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1, material="")])
        with pytest.raises(ValueError, match="material_name is required"):
            read_label_assignments(path)

    def test_excluded_label_may_omit_material(self, tmp_path):
        path = _write_csv(
            tmp_path / "labels.csv", [_row(0, include="n", material="")]
        )
        assignment = read_label_assignments(path)[0]
        assert assignment.include is False
        assert assignment.material_name is None

    def test_empty_name_uses_label_fallback(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(3, name="")])
        assert read_label_assignments(path)[0].name == "label_3"

    def test_name_is_stripped(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1, name="  sand  ")])
        assert read_label_assignments(path)[0].name == "sand"

    def test_material_name_is_stripped(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1, material="  sand  ")])
        assert read_label_assignments(path)[0].material_name == "sand"

    def test_blank_tag_uses_normalised_name(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1, name="left eye", tag="")])
        assert read_label_assignments(path)[0].geometry_tag == "left_eye"

    def test_explicit_tag_is_normalised(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1, tag="left/eye")])
        assert read_label_assignments(path)[0].geometry_tag == "left_eye"

    def test_excluded_label_discards_explicit_tag(self, tmp_path):
        path = _write_csv(
            tmp_path / "labels.csv",
            [_row(0, include="n", material="", tag="background")],
        )
        assert read_label_assignments(path)[0].geometry_tag is None

    def test_non_integer_label_is_rejected(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row("one")])
        with pytest.raises(ValueError):
            read_label_assignments(path)

    def test_empty_file_with_header_returns_empty_tuple(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [])
        assert read_label_assignments(path) == ()

    def test_extra_columns_are_ignored(self, tmp_path):
        path = _write_csv(
            tmp_path / "labels.csv",
            [_row(1) | {"notes": "ignored"}],
            columns=LABEL_COLUMNS + ("notes",),
        )
        assert read_label_assignments(path)[0].label == 1

    def test_negative_label_is_accepted(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(-1)])
        assert read_label_assignments(path)[0].label == -1

    def test_returned_assignments_are_frozen_dataclasses(self, tmp_path):
        path = _write_csv(tmp_path / "labels.csv", [_row(1)])
        assignment = read_label_assignments(path)[0]
        with pytest.raises(FrozenInstanceError):
            assignment.label = 2


class TestLoadLabelVolumeDispatch:
    @pytest.mark.parametrize(
        "filename,loader_name",
        [
            ("scan.nii", "_load_nifti"),
            ("scan.nii.gz", "_load_nifti"),
            ("scan.NII", "_load_nifti"),
            ("scan.NII.GZ", "_load_nifti"),
            ("scan.nrrd", "_load_nrrd"),
            ("scan.nhdr", "_load_nrrd"),
            ("scan.seg.nrrd", "_load_nrrd"),
            ("scan.NRRD", "_load_nrrd"),
            ("scan.mha", "_load_metaimage"),
            ("scan.mhd", "_load_metaimage"),
            ("scan.MHA", "_load_metaimage"),
            ("scan.MHD", "_load_metaimage"),
        ],
    )
    def test_supported_extensions_dispatch_to_expected_loader(
        self, tmp_path, monkeypatch, filename, loader_name
    ):
        path = tmp_path / filename
        path.write_bytes(b"")
        calls = []

        def loader(source, unit):
            calls.append((source, unit))
            return "loaded"

        monkeypatch.setattr(volume_module, loader_name, loader)
        assert load_label_volume(path, unit="mm") == "loaded"
        assert calls == [(path.resolve(), "mm")]

    def test_explicit_unit_is_forwarded(self, tmp_path, monkeypatch):
        path = tmp_path / "scan.nii"
        path.write_bytes(b"")
        calls = []

        def loader(source, unit):
            calls.append(unit)
            return "loaded"

        monkeypatch.setattr(volume_module, "_load_nifti", loader)
        load_label_volume(path, unit="um")
        assert calls == ["um"]

    def test_auto_unit_is_forwarded(self, tmp_path, monkeypatch):
        path = tmp_path / "scan.nrrd"
        path.write_bytes(b"")
        calls = []

        def loader(source, unit):
            calls.append(unit)
            return "loaded"

        monkeypatch.setattr(volume_module, "_load_nrrd", loader)
        load_label_volume(path, unit="auto")
        assert calls == ["auto"]

    def test_string_path_is_accepted(self, tmp_path, monkeypatch):
        path = tmp_path / "scan.mha"
        path.write_bytes(b"")
        calls = []

        def loader(source, unit):
            calls.append(source)
            return "loaded"

        monkeypatch.setattr(volume_module, "_load_metaimage", loader)
        assert load_label_volume(str(path)) == "loaded"
        assert calls == [path.resolve()]

    def test_relative_path_is_resolved(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        path = Path("scan.nii")
        path.write_bytes(b"")
        calls = []

        def loader(source, unit):
            calls.append(source)
            return "loaded"

        monkeypatch.setattr(volume_module, "_load_nifti", loader)
        load_label_volume(path)
        assert calls == [path.resolve()]

    def test_unsupported_extension_is_rejected(self, tmp_path):
        path = tmp_path / "scan.txt"
        path.write_bytes(b"")
        with pytest.raises(ValueError, match="Supported label volumes"):
            load_label_volume(path)

    def test_missing_extension_is_rejected(self, tmp_path):
        path = tmp_path / "scan"
        path.write_bytes(b"")
        with pytest.raises(ValueError, match="Supported label volumes"):
            load_label_volume(path)

    def test_missing_supported_file_is_rejected(self, tmp_path):
        path = tmp_path / "missing.nii"
        with pytest.raises(FileNotFoundError):
            load_label_volume(path)

    def test_directory_with_supported_suffix_is_rejected(self, tmp_path):
        path = tmp_path / "scan.nii"
        path.mkdir()
        with pytest.raises(FileNotFoundError):
            load_label_volume(path)

    def test_loader_exceptions_are_propagated(self, tmp_path, monkeypatch):
        path = tmp_path / "scan.nii"
        path.write_bytes(b"")

        def loader(source, unit):
            raise RuntimeError("loader failure")

        monkeypatch.setattr(volume_module, "_load_nifti", loader)
        with pytest.raises(RuntimeError, match="loader failure"):
            load_label_volume(path)

    def test_uppercase_compressed_nifti_uses_nifti_loader(self, tmp_path, monkeypatch):
        path = tmp_path / "SCAN.NII.GZ"
        path.write_bytes(b"")
        calls = []

        def loader(source, unit):
            calls.append(source)
            return "loaded"

        monkeypatch.setattr(volume_module, "_load_nifti", loader)
        assert load_label_volume(path) == "loaded"
        assert calls == [path.resolve()]

    def test_nrrd_segmentation_uses_nrrd_loader(self, tmp_path, monkeypatch):
        path = tmp_path / "scan.seg.nrrd"
        path.write_bytes(b"")
        calls = []

        def loader(source, unit):
            calls.append(source)
            return "loaded"

        monkeypatch.setattr(volume_module, "_load_nrrd", loader)
        assert load_label_volume(path) == "loaded"
        assert calls == [path.resolve()]
