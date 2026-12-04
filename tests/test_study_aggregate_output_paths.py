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

"""Regression coverage for aggregate study output filenames.

Port and eigenmode studies write one aggregate HDF5 file beside their
per-case files.  The aggregate name is the output prefix plus ``_study.h5``.
A prefix may contain dots, so constructing that name with
``Path.with_suffix`` silently discards everything after the final dot and can
make unrelated studies overwrite each other.  These tests pin the literal
suffix construction and the model-number stripping used for per-case names.
"""

from pathlib import Path

import pytest

from gprMax.studies import _aggregate_study_output_path


def test_single_dot_prefix_is_preserved():
    assert _aggregate_study_output_path("patch_v1.2", "") == Path("patch_v1.2_study.h5")


def test_multiple_dots_in_prefix_are_preserved():
    assert _aggregate_study_output_path("archive.tar.gz", "") == Path("archive.tar.gz_study.h5")


def test_prefix_that_looks_like_an_extension_is_preserved():
    assert _aggregate_study_output_path("results/run.out", "") == Path("results/run.out_study.h5")


def test_prefix_with_a_numeric_decimal_is_preserved():
    assert _aggregate_study_output_path("antenna_0.5mm", "") == Path("antenna_0.5mm_study.h5")


def test_prefix_with_a_version_suffix_is_preserved():
    assert _aggregate_study_output_path("guide_v2.10", "") == Path("guide_v2.10_study.h5")


def test_prefix_with_a_trailing_dot_is_preserved():
    assert _aggregate_study_output_path("patch.", "") == Path("patch._study.h5")


def test_prefix_with_repeated_trailing_dots_is_preserved():
    assert _aggregate_study_output_path("patch...", "") == Path("patch..._study.h5")


def test_prefix_with_an_extension_that_is_not_hdf5_is_preserved():
    assert _aggregate_study_output_path("results/run.json", "") == Path(
        "results/run.json_study.h5"
    )


def test_prefix_with_an_extension_that_is_hdf5_is_preserved_when_not_stripped():
    assert _aggregate_study_output_path("results/run.h5", "") == Path(
        "results/run.h5_study.h5"
    )


def test_prefix_with_an_extension_that_is_input_is_preserved():
    assert _aggregate_study_output_path("models/patch.in", "") == Path(
        "models/patch.in_study.h5"
    )


def test_prefix_with_a_dotted_directory_is_preserved():
    assert _aggregate_study_output_path("results/v1.2/patch", "") == Path(
        "results/v1.2/patch_study.h5"
    )


def test_prefix_with_dots_in_directory_and_filename_is_preserved():
    assert _aggregate_study_output_path("results/v1.2/patch.v3.4", "") == Path(
        "results/v1.2/patch.v3.4_study.h5"
    )


def test_prefix_with_spaces_is_preserved():
    assert _aggregate_study_output_path("results/my patch v1.2", "") == Path(
        "results/my patch v1.2_study.h5"
    )


def test_prefix_with_hyphens_and_underscores_is_preserved():
    assert _aggregate_study_output_path("results/patch-v1.2_final", "") == Path(
        "results/patch-v1.2_final_study.h5"
    )


def test_prefix_with_parentheses_is_preserved():
    assert _aggregate_study_output_path("results/patch (v1.2)", "") == Path(
        "results/patch (v1.2)_study.h5"
    )


def test_prefix_with_unicode_is_preserved():
    assert _aggregate_study_output_path("results/ge\u00e4nde_v1.2", "") == Path(
        "results/ge\u00e4nde_v1.2_study.h5"
    )


def test_prefix_with_a_leading_dot_is_preserved():
    assert _aggregate_study_output_path(".patch_v1.2", "") == Path(
        ".patch_v1.2_study.h5"
    )


def test_hidden_prefix_without_extension_is_preserved():
    assert _aggregate_study_output_path(".patch", "") == Path(".patch_study.h5")


def test_single_digit_case_suffix_is_removed_before_appending():
    assert _aggregate_study_output_path("patch_v1.21", "1") == Path(
        "patch_v1.2_study.h5"
    )


def test_second_single_digit_case_suffix_is_removed_before_appending():
    assert _aggregate_study_output_path("patch_v1.22", "2") == Path(
        "patch_v1.2_study.h5"
    )


def test_ninth_single_digit_case_suffix_is_removed_before_appending():
    assert _aggregate_study_output_path("patch_v1.29", "9") == Path(
        "patch_v1.2_study.h5"
    )


def test_two_digit_case_suffix_is_removed_before_appending():
    assert _aggregate_study_output_path("patch_v1.210", "10") == Path(
        "patch_v1.2_study.h5"
    )


def test_three_digit_case_suffix_is_removed_before_appending():
    assert _aggregate_study_output_path("patch_v1.2123", "123") == Path(
        "patch_v1.2_study.h5"
    )


def test_extension_like_case_suffix_is_removed_before_appending():
    assert _aggregate_study_output_path("results/run.out1", "1") == Path(
        "results/run.out_study.h5"
    )


def test_multiple_dot_case_suffix_is_removed_before_appending():
    assert _aggregate_study_output_path("archive.tar.gz1", "1") == Path(
        "archive.tar.gz_study.h5"
    )


def test_decimal_case_suffix_is_removed_before_appending():
    assert _aggregate_study_output_path("antenna_0.5mm1", "1") == Path(
        "antenna_0.5mm_study.h5"
    )


def test_case_suffix_that_is_not_terminal_is_not_removed():
    assert _aggregate_study_output_path("patch_v1.21", "2") == Path(
        "patch_v1.21_study.h5"
    )


def test_case_suffix_that_does_not_occur_is_not_removed():
    assert _aggregate_study_output_path("patch_v1.2", "1") == Path(
        "patch_v1.2_study.h5"
    )


def test_empty_case_suffix_leaves_the_name_unchanged():
    assert _aggregate_study_output_path("patch_v1.21", "") == Path(
        "patch_v1.21_study.h5"
    )


def test_none_case_suffix_leaves_the_name_unchanged():
    assert _aggregate_study_output_path("patch_v1.21", None) == Path(
        "patch_v1.21_study.h5"
    )


def test_path_object_input_is_supported():
    assert _aggregate_study_output_path(Path("patch_v1.2"), "") == Path(
        "patch_v1.2_study.h5"
    )


def test_absolute_path_parent_is_preserved(tmp_path):
    output = tmp_path / "patch_v1.2"
    assert _aggregate_study_output_path(output, "") == tmp_path / "patch_v1.2_study.h5"


def test_absolute_path_with_case_suffix_is_supported(tmp_path):
    output = tmp_path / "patch_v1.21"
    assert _aggregate_study_output_path(output, "1") == tmp_path / "patch_v1.2_study.h5"


def test_relative_path_parent_is_preserved():
    assert _aggregate_study_output_path("models/patch_v1.2", "") == Path(
        "models/patch_v1.2_study.h5"
    )


def test_current_directory_prefix_is_supported():
    assert _aggregate_study_output_path("patch_v1.2", "") == Path("patch_v1.2_study.h5")


def test_parent_directory_is_not_rewritten():
    assert _aggregate_study_output_path("a.b/patch", "") == Path("a.b/patch_study.h5")


def test_sibling_prefixes_remain_distinct():
    first = _aggregate_study_output_path("patch_v1.2", "")
    second = _aggregate_study_output_path("patch_v1.3", "")
    assert first != second
    assert first == Path("patch_v1.2_study.h5")
    assert second == Path("patch_v1.3_study.h5")


def test_dotted_prefix_does_not_collide_with_plain_prefix():
    dotted = _aggregate_study_output_path("patch_v1.2", "")
    plain = _aggregate_study_output_path("patch_v1", "")
    assert dotted != plain
    assert dotted == Path("patch_v1.2_study.h5")
    assert plain == Path("patch_v1_study.h5")


def test_dotted_prefix_does_not_collide_with_another_extension_prefix():
    first = _aggregate_study_output_path("run.out", "")
    second = _aggregate_study_output_path("run.in", "")
    assert first != second
    assert first == Path("run.out_study.h5")
    assert second == Path("run.in_study.h5")


def test_decimal_prefixes_do_not_collide():
    first = _aggregate_study_output_path("antenna_0.5mm", "")
    second = _aggregate_study_output_path("antenna_0.6mm", "")
    assert first != second
    assert first == Path("antenna_0.5mm_study.h5")
    assert second == Path("antenna_0.6mm_study.h5")


def test_version_prefixes_do_not_collide():
    first = _aggregate_study_output_path("guide_v1.2", "")
    second = _aggregate_study_output_path("guide_v1.3", "")
    assert first != second
    assert first == Path("guide_v1.2_study.h5")
    assert second == Path("guide_v1.3_study.h5")


def test_archive_prefixes_do_not_collide():
    first = _aggregate_study_output_path("archive.tar.gz", "")
    second = _aggregate_study_output_path("archive.tar.bz2", "")
    assert first != second
    assert first == Path("archive.tar.gz_study.h5")
    assert second == Path("archive.tar.bz2_study.h5")


def test_repeated_calls_are_deterministic():
    first = _aggregate_study_output_path("patch_v1.2", "")
    second = _aggregate_study_output_path("patch_v1.2", "")
    assert first == second


def test_repeated_calls_with_case_suffix_are_deterministic():
    first = _aggregate_study_output_path("patch_v1.21", "1")
    second = _aggregate_study_output_path("patch_v1.21", "1")
    assert first == second


def test_result_has_hdf5_suffix_exactly_once():
    result = _aggregate_study_output_path("patch_v1.2", "")
    assert result.name.endswith("_study.h5")
    assert result.suffix == ".h5"


def test_result_does_not_end_with_repeated_hdf5_suffix():
    result = _aggregate_study_output_path("patch_v1.2.h5", "")
    assert result.name == "patch_v1.2.h5_study.h5"
    assert not result.name.endswith("_study.h5.h5")


def test_result_does_not_use_stem_only_name():
    result = _aggregate_study_output_path("patch_v1.2", "")
    assert result.name != "patch_v1_study.h5"


def test_result_preserves_every_character_before_the_literal_suffix():
    result = _aggregate_study_output_path("a.b.c.d.e.f", "")
    assert result.name == "a.b.c.d.e.f_study.h5"


def test_result_preserves_long_dotted_name():
    prefix = "study_" + ".".join(str(index) for index in range(40))
    result = _aggregate_study_output_path(prefix, "")
    assert result.name == f"{prefix}_study.h5"


def test_result_preserves_dotted_directory_and_long_dotted_name():
    prefix = "dir.with.dots/" + ".".join(str(index) for index in range(40))
    result = _aggregate_study_output_path(prefix, "")
    assert result == Path("dir.with.dots") / f"{Path(prefix).name}_study.h5"


def test_result_is_relative_when_input_is_relative():
    result = _aggregate_study_output_path("patch_v1.2", "")
    assert not result.is_absolute()


def test_result_is_absolute_when_input_is_absolute(tmp_path):
    result = _aggregate_study_output_path(tmp_path / "patch_v1.2", "")
    assert result.is_absolute()
    assert result.parent == tmp_path


def test_result_does_not_modify_the_input_path_object(tmp_path):
    output = tmp_path / "patch_v1.2"
    original = Path(output)
    _aggregate_study_output_path(output, "")
    assert output == original


def test_result_does_not_modify_the_input_string():
    output = "patch_v1.2"
    _aggregate_study_output_path(output, "")
    assert output == "patch_v1.2"


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("patch_v1.2", "patch_v1.2_study.h5"),
        ("patch_v1.20", "patch_v1.20_study.h5"),
        ("patch_v1.200", "patch_v1.200_study.h5"),
        ("patch_v0.0", "patch_v0.0_study.h5"),
        ("patch_v0.1", "patch_v0.1_study.h5"),
        ("patch_v0.10", "patch_v0.10_study.h5"),
        ("patch_v1.2.3", "patch_v1.2.3_study.h5"),
        ("patch_v1.2.3.4", "patch_v1.2.3.4_study.h5"),
        ("patch.1.2.3.4.5", "patch.1.2.3.4.5_study.h5"),
        ("antenna_0.5mm", "antenna_0.5mm_study.h5"),
        ("antenna_0.6mm", "antenna_0.6mm_study.h5"),
        ("antenna_1.25mm", "antenna_1.25mm_study.h5"),
        ("antenna_10.5mm", "antenna_10.5mm_study.h5"),
        ("antenna_100.25mm", "antenna_100.25mm_study.h5"),
        ("guide_v1.2", "guide_v1.2_study.h5"),
        ("guide_v2.0", "guide_v2.0_study.h5"),
        ("guide_v2.10", "guide_v2.10_study.h5"),
        ("guide_v10.20", "guide_v10.20_study.h5"),
        ("run.out", "run.out_study.h5"),
        ("run.in", "run.in_study.h5"),
        ("run.csv", "run.csv_study.h5"),
        ("run.json", "run.json_study.h5"),
        ("run.yaml", "run.yaml_study.h5"),
        ("run.yml", "run.yml_study.h5"),
        ("run.txt", "run.txt_study.h5"),
        ("run.log", "run.log_study.h5"),
        ("run.dat", "run.dat_study.h5"),
        ("run.h5", "run.h5_study.h5"),
        ("run.hdf5", "run.hdf5_study.h5"),
        ("run.tar", "run.tar_study.h5"),
        ("run.tar.gz", "run.tar.gz_study.h5"),
        ("run.tar.bz2", "run.tar.bz2_study.h5"),
        ("run.tar.xz", "run.tar.xz_study.h5"),
        ("run.tar.zst", "run.tar.zst_study.h5"),
        ("run.7z", "run.7z_study.h5"),
        ("run.zip", "run.zip_study.h5"),
        ("run.rar", "run.rar_study.h5"),
        ("run.gz", "run.gz_study.h5"),
        ("run.bz2", "run.bz2_study.h5"),
        ("run.xz", "run.xz_study.h5"),
        ("run.zst", "run.zst_study.h5"),
        ("run.1", "run.1_study.h5"),
        ("run.2", "run.2_study.h5"),
        ("run.10", "run.10_study.h5"),
        ("run.100", "run.100_study.h5"),
        ("run.001", "run.001_study.h5"),
        ("run.0", "run.0_study.h5"),
        ("run.00", "run.00_study.h5"),
        ("run.000", "run.000_study.h5"),
        ("run.01", "run.01_study.h5"),
        ("run.001.002", "run.001.002_study.h5"),
        ("run..", "run.._study.h5"),
        ("run...", "run..._study.h5"),
        ("run.", "run._study.h5"),
        (".run", ".run_study.h5"),
        (".run.out", ".run.out_study.h5"),
        ("..run", "..run_study.h5"),
        ("a", "a_study.h5"),
        ("ab", "ab_study.h5"),
        ("abc", "abc_study.h5"),
        ("a.b", "a.b_study.h5"),
        ("ab.cd", "ab.cd_study.h5"),
        ("abc.def", "abc.def_study.h5"),
        ("a-b.c_d", "a-b.c_d_study.h5"),
        ("a b.c d", "a b.c d_study.h5"),
        ("a(b).c[d]", "a(b).c[d]_study.h5"),
        ("a@b.c#d", "a@b.c#d_study.h5"),
        ("a+b.c=d", "a+b.c=d_study.h5"),
        ("a,b.c;d", "a,b.c;d_study.h5"),
        ("a!b.c$d", "a!b.c$d_study.h5"),
        ("a%b.c&d", "a%b.c&d_study.h5"),
        ("a'b.c\"d", "a'b.c\"d_study.h5"),
        ("a~b.c`d", "a~b.c`d_study.h5"),
        ("a^b.c|d", "a^b.c|d_study.h5"),
        ("a{b}.c<d>", "a{b}.c<d>_study.h5"),
    ],
)
def test_dotted_prefix_matrix(prefix, expected):
    assert _aggregate_study_output_path(prefix, "") == Path(expected)


@pytest.mark.parametrize(
    ("output", "suffix", "expected"),
    [
        ("patch_v1.21", "1", "patch_v1.2_study.h5"),
        ("patch_v1.22", "2", "patch_v1.2_study.h5"),
        ("patch_v1.23", "3", "patch_v1.2_study.h5"),
        ("patch_v1.24", "4", "patch_v1.2_study.h5"),
        ("patch_v1.25", "5", "patch_v1.2_study.h5"),
        ("patch_v1.26", "6", "patch_v1.2_study.h5"),
        ("patch_v1.27", "7", "patch_v1.2_study.h5"),
        ("patch_v1.28", "8", "patch_v1.2_study.h5"),
        ("patch_v1.29", "9", "patch_v1.2_study.h5"),
        ("patch_v1.210", "10", "patch_v1.2_study.h5"),
        ("patch_v1.211", "11", "patch_v1.2_study.h5"),
        ("patch_v1.299", "99", "patch_v1.2_study.h5"),
        ("patch_v1.2100", "100", "patch_v1.2_study.h5"),
        ("patch_v1.2999", "999", "patch_v1.2_study.h5"),
        ("guide_v1.21", "1", "guide_v1.2_study.h5"),
        ("guide_v1.22", "2", "guide_v1.2_study.h5"),
        ("guide_v1.210", "10", "guide_v1.2_study.h5"),
        ("antenna_0.5mm1", "1", "antenna_0.5mm_study.h5"),
        ("antenna_0.5mm2", "2", "antenna_0.5mm_study.h5"),
        ("antenna_0.5mm10", "10", "antenna_0.5mm_study.h5"),
        ("run.out1", "1", "run.out_study.h5"),
        ("run.out2", "2", "run.out_study.h5"),
        ("run.out10", "10", "run.out_study.h5"),
        ("run.in1", "1", "run.in_study.h5"),
        ("run.in2", "2", "run.in_study.h5"),
        ("run.in10", "10", "run.in_study.h5"),
        ("run.tar.gz1", "1", "run.tar.gz_study.h5"),
        ("run.tar.gz2", "2", "run.tar.gz_study.h5"),
        ("run.tar.gz10", "10", "run.tar.gz_study.h5"),
        ("patch_v1.21", "2", "patch_v1.21_study.h5"),
        ("patch_v1.21", "10", "patch_v1.21_study.h5"),
        ("patch_v1.210", "1", "patch_v1.210_study.h5"),
        ("patch_v1.210", "2", "patch_v1.210_study.h5"),
        ("patch_v1.2", "", "patch_v1.2_study.h5"),
        ("patch_v1.2", None, "patch_v1.2_study.h5"),
    ],
)
def test_case_suffix_matrix(output, suffix, expected):
    assert _aggregate_study_output_path(output, suffix) == Path(expected)


@pytest.mark.parametrize(
    "prefix",
    [
        "patch.1",
        "patch.2",
        "patch.3",
        "patch.4",
        "patch.5",
        "patch.6",
        "patch.7",
        "patch.8",
        "patch.9",
        "patch.10",
        "patch.11",
        "patch.12",
        "patch.13",
        "patch.14",
        "patch.15",
        "patch.16",
        "patch.17",
        "patch.18",
        "patch.19",
        "patch.20",
        "patch.21",
        "patch.22",
        "patch.23",
        "patch.24",
        "patch.25",
        "patch.26",
        "patch.27",
        "patch.28",
        "patch.29",
        "patch.30",
        "patch.31",
        "patch.32",
        "patch.33",
        "patch.34",
        "patch.35",
        "patch.36",
        "patch.37",
        "patch.38",
        "patch.39",
        "patch.40",
        "patch.41",
        "patch.42",
        "patch.43",
        "patch.44",
        "patch.45",
        "patch.46",
        "patch.47",
        "patch.48",
        "patch.49",
        "patch.50",
        "patch.51",
        "patch.52",
        "patch.53",
        "patch.54",
        "patch.55",
        "patch.56",
        "patch.57",
        "patch.58",
        "patch.59",
        "patch.60",
        "patch.61",
        "patch.62",
        "patch.63",
        "patch.64",
        "patch.65",
        "patch.66",
        "patch.67",
        "patch.68",
        "patch.69",
        "patch.70",
        "patch.71",
        "patch.72",
        "patch.73",
        "patch.74",
        "patch.75",
        "patch.76",
        "patch.77",
        "patch.78",
        "patch.79",
        "patch.80",
        "patch.81",
        "patch.82",
        "patch.83",
        "patch.84",
        "patch.85",
        "patch.86",
        "patch.87",
        "patch.88",
        "patch.89",
        "patch.90",
        "patch.91",
        "patch.92",
        "patch.93",
        "patch.94",
        "patch.95",
        "patch.96",
        "patch.97",
        "patch.98",
        "patch.99",
        "patch.100",
        "patch.101",
        "patch.102",
        "patch.103",
        "patch.104",
        "patch.105",
        "patch.106",
        "patch.107",
        "patch.108",
        "patch.109",
        "patch.110",
        "patch.111",
        "patch.112",
        "patch.113",
        "patch.114",
        "patch.115",
        "patch.116",
        "patch.117",
        "patch.118",
        "patch.119",
        "patch.120",
        "patch.121",
        "patch.122",
        "patch.123",
        "patch.124",
        "patch.125",
        "patch.126",
        "patch.127",
        "patch.128",
        "patch.129",
        "patch.130",
    ],
)
def test_literal_suffix_is_appended_to_many_dotted_prefixes(prefix):
    assert _aggregate_study_output_path(prefix, "") == Path(f"{prefix}_study.h5")


@pytest.mark.parametrize(
    ("output", "suffix", "expected"),
    [
        ("patch.11", "1", "patch.1_study.h5"),
        ("patch.12", "2", "patch.1_study.h5"),
        ("patch.13", "3", "patch.1_study.h5"),
        ("patch.14", "4", "patch.1_study.h5"),
        ("patch.15", "5", "patch.1_study.h5"),
        ("patch.16", "6", "patch.1_study.h5"),
        ("patch.17", "7", "patch.1_study.h5"),
        ("patch.18", "8", "patch.1_study.h5"),
        ("patch.19", "9", "patch.1_study.h5"),
        ("patch.110", "10", "patch.1_study.h5"),
        ("patch.111", "11", "patch.1_study.h5"),
        ("patch.112", "12", "patch.1_study.h5"),
        ("patch.113", "13", "patch.1_study.h5"),
        ("patch.114", "14", "patch.1_study.h5"),
        ("patch.115", "15", "patch.1_study.h5"),
        ("patch.116", "16", "patch.1_study.h5"),
        ("patch.117", "17", "patch.1_study.h5"),
        ("patch.118", "18", "patch.1_study.h5"),
        ("patch.119", "19", "patch.1_study.h5"),
        ("patch.120", "20", "patch.1_study.h5"),
        ("patch.121", "21", "patch.1_study.h5"),
        ("patch.122", "22", "patch.1_study.h5"),
        ("patch.123", "23", "patch.1_study.h5"),
        ("patch.124", "24", "patch.1_study.h5"),
        ("patch.125", "25", "patch.1_study.h5"),
        ("patch.126", "26", "patch.1_study.h5"),
        ("patch.127", "27", "patch.1_study.h5"),
        ("patch.128", "28", "patch.1_study.h5"),
        ("patch.129", "29", "patch.1_study.h5"),
        ("patch.130", "30", "patch.1_study.h5"),
        ("patch.131", "31", "patch.1_study.h5"),
        ("patch.132", "32", "patch.1_study.h5"),
        ("patch.133", "33", "patch.1_study.h5"),
        ("patch.134", "34", "patch.1_study.h5"),
        ("patch.135", "35", "patch.1_study.h5"),
        ("patch.136", "36", "patch.1_study.h5"),
        ("patch.137", "37", "patch.1_study.h5"),
        ("patch.138", "38", "patch.1_study.h5"),
        ("patch.139", "39", "patch.1_study.h5"),
        ("patch.140", "40", "patch.1_study.h5"),
        ("patch.141", "41", "patch.1_study.h5"),
        ("patch.142", "42", "patch.1_study.h5"),
        ("patch.143", "43", "patch.1_study.h5"),
        ("patch.144", "44", "patch.1_study.h5"),
        ("patch.145", "45", "patch.1_study.h5"),
        ("patch.146", "46", "patch.1_study.h5"),
        ("patch.147", "47", "patch.1_study.h5"),
        ("patch.148", "48", "patch.1_study.h5"),
        ("patch.149", "49", "patch.1_study.h5"),
        ("patch.150", "50", "patch.1_study.h5"),
        ("patch.151", "51", "patch.1_study.h5"),
        ("patch.152", "52", "patch.1_study.h5"),
        ("patch.153", "53", "patch.1_study.h5"),
        ("patch.154", "54", "patch.1_study.h5"),
        ("patch.155", "55", "patch.1_study.h5"),
        ("patch.156", "56", "patch.1_study.h5"),
        ("patch.157", "57", "patch.1_study.h5"),
        ("patch.158", "58", "patch.1_study.h5"),
        ("patch.159", "59", "patch.1_study.h5"),
        ("patch.160", "60", "patch.1_study.h5"),
        ("patch.161", "61", "patch.1_study.h5"),
        ("patch.162", "62", "patch.1_study.h5"),
        ("patch.163", "63", "patch.1_study.h5"),
        ("patch.164", "64", "patch.1_study.h5"),
        ("patch.165", "65", "patch.1_study.h5"),
        ("patch.166", "66", "patch.1_study.h5"),
        ("patch.167", "67", "patch.1_study.h5"),
        ("patch.168", "68", "patch.1_study.h5"),
        ("patch.169", "69", "patch.1_study.h5"),
        ("patch.170", "70", "patch.1_study.h5"),
        ("patch.171", "71", "patch.1_study.h5"),
        ("patch.172", "72", "patch.1_study.h5"),
        ("patch.173", "73", "patch.1_study.h5"),
        ("patch.174", "74", "patch.1_study.h5"),
        ("patch.175", "75", "patch.1_study.h5"),
        ("patch.176", "76", "patch.1_study.h5"),
        ("patch.177", "77", "patch.1_study.h5"),
        ("patch.178", "78", "patch.1_study.h5"),
        ("patch.179", "79", "patch.1_study.h5"),
        ("patch.180", "80", "patch.1_study.h5"),
        ("patch.181", "81", "patch.1_study.h5"),
        ("patch.182", "82", "patch.1_study.h5"),
        ("patch.183", "83", "patch.1_study.h5"),
        ("patch.184", "84", "patch.1_study.h5"),
        ("patch.185", "85", "patch.1_study.h5"),
        ("patch.186", "86", "patch.1_study.h5"),
        ("patch.187", "87", "patch.1_study.h5"),
        ("patch.188", "88", "patch.1_study.h5"),
        ("patch.189", "89", "patch.1_study.h5"),
        ("patch.190", "90", "patch.1_study.h5"),
        ("patch.191", "91", "patch.1_study.h5"),
        ("patch.192", "92", "patch.1_study.h5"),
        ("patch.193", "93", "patch.1_study.h5"),
        ("patch.194", "94", "patch.1_study.h5"),
        ("patch.195", "95", "patch.1_study.h5"),
        ("patch.196", "96", "patch.1_study.h5"),
        ("patch.197", "97", "patch.1_study.h5"),
        ("patch.198", "98", "patch.1_study.h5"),
        ("patch.199", "99", "patch.1_study.h5"),
        ("patch.1100", "100", "patch.1_study.h5"),
    ],
)
def test_many_model_number_suffixes_are_removed(output, suffix, expected):
    assert _aggregate_study_output_path(output, suffix) == Path(expected)


def test_large_dotted_prefix_family_has_unique_aggregate_paths():
    prefixes = [f"patch_v1.{index}" for index in range(200)]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))
    assert aggregates[0] == Path("patch_v1.0_study.h5")
    assert aggregates[-1] == Path("patch_v1.199_study.h5")


def test_large_decimal_prefix_family_has_unique_aggregate_paths():
    prefixes = [f"antenna_{index / 10:.1f}mm" for index in range(200)]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))
    assert aggregates[0] == Path("antenna_0.0mm_study.h5")
    assert aggregates[-1] == Path("antenna_19.9mm_study.h5")


def test_large_extension_prefix_family_has_unique_aggregate_paths():
    extensions = [
        "out",
        "in",
        "csv",
        "json",
        "yaml",
        "yml",
        "txt",
        "log",
        "dat",
        "tar",
        "gz",
        "bz2",
        "xz",
        "zst",
        "7z",
        "zip",
        "rar",
        "h5",
        "hdf5",
        "study",
    ]
    prefixes = [f"run.{extension}" for extension in extensions]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))
    assert aggregates == [Path(f"run.{extension}_study.h5") for extension in extensions]


def test_large_directory_family_has_unique_aggregate_paths():
    prefixes = [f"results/v1.{index}/patch" for index in range(200)]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))
    assert aggregates[0] == Path("results/v1.0/patch_study.h5")
    assert aggregates[-1] == Path("results/v1.199/patch_study.h5")


def test_large_case_family_has_unique_aggregate_paths_for_one_prefix():
    outputs = [f"patch_v1.2{index}" for index in range(1, 200)]
    suffixes = [str(index) for index in range(1, 200)]
    aggregates = [
        _aggregate_study_output_path(output, suffix)
        for output, suffix in zip(outputs, suffixes)
    ]
    assert len(set(aggregates)) == 1
    assert aggregates[0] == Path("patch_v1.2_study.h5")


def test_aggregate_path_for_dotted_prefix_is_not_a_parent_path():
    result = _aggregate_study_output_path("patch_v1.2", "")
    assert result != Path("patch_v1")
    assert result != Path("patch_v1.h5")
    assert result != Path("patch_v1_study.h5")


def test_aggregate_path_for_extension_prefix_is_not_a_parent_path():
    result = _aggregate_study_output_path("run.out", "")
    assert result != Path("run")
    assert result != Path("run.h5")
    assert result != Path("run_study.h5")


def test_aggregate_path_for_decimal_prefix_is_not_a_parent_path():
    result = _aggregate_study_output_path("antenna_0.5mm", "")
    assert result != Path("antenna_0")
    assert result != Path("antenna_0.h5")
    assert result != Path("antenna_0_study.h5")


def test_aggregate_path_for_archive_prefix_is_not_a_parent_path():
    result = _aggregate_study_output_path("archive.tar.gz", "")
    assert result != Path("archive")
    assert result != Path("archive.tar")
    assert result != Path("archive.tar.h5")
    assert result != Path("archive.tar_study.h5")


def test_aggregate_path_is_not_truncated_at_first_dot():
    result = _aggregate_study_output_path("a.b.c.d", "")
    assert result.name == "a.b.c.d_study.h5"
    assert result.name != "a_study.h5"


def test_aggregate_path_is_not_truncated_at_second_dot():
    result = _aggregate_study_output_path("a.b.c.d", "")
    assert result.name == "a.b.c.d_study.h5"
    assert result.name != "a.b_study.h5"


def test_aggregate_path_is_not_truncated_at_third_dot():
    result = _aggregate_study_output_path("a.b.c.d", "")
    assert result.name == "a.b.c.d_study.h5"
    assert result.name != "a.b.c_study.h5"


def test_aggregate_path_keeps_dotted_prefix_and_case_suffix_separate():
    result = _aggregate_study_output_path("a.b.c1", "1")
    assert result.name == "a.b.c_study.h5"


def test_aggregate_path_keeps_extension_like_prefix_and_case_suffix_separate():
    result = _aggregate_study_output_path("a.b.c.out1", "1")
    assert result.name == "a.b.c.out_study.h5"


def test_aggregate_path_keeps_archive_prefix_and_case_suffix_separate():
    result = _aggregate_study_output_path("a.b.c.tar.gz1", "1")
    assert result.name == "a.b.c.tar.gz_study.h5"


def test_aggregate_path_does_not_replace_a_dotted_parent_directory():
    result = _aggregate_study_output_path("a.b.c/patch_v1.21", "1")
    assert result == Path("a.b.c/patch_v1.2_study.h5")


def test_aggregate_path_does_not_replace_a_dotted_grandparent_directory():
    result = _aggregate_study_output_path("a.b/c.d/patch_v1.21", "1")
    assert result == Path("a.b/c.d/patch_v1.2_study.h5")


def test_aggregate_path_preserves_a_trailing_dot_in_the_prefix():
    result = _aggregate_study_output_path("patch_v1.", "")
    assert result.name == "patch_v1._study.h5"


def test_aggregate_path_preserves_two_trailing_dots_in_the_prefix():
    result = _aggregate_study_output_path("patch_v1..", "")
    assert result.name == "patch_v1.._study.h5"


def test_aggregate_path_preserves_three_trailing_dots_in_the_prefix():
    result = _aggregate_study_output_path("patch_v1...", "")
    assert result.name == "patch_v1..._study.h5"


def test_aggregate_path_preserves_a_dot_before_a_case_suffix():
    result = _aggregate_study_output_path("patch_v1.1", "1")
    assert result.name == "patch_v1._study.h5"


def test_aggregate_path_preserves_two_dots_before_a_case_suffix():
    result = _aggregate_study_output_path("patch_v1..1", "1")
    assert result.name == "patch_v1.._study.h5"


def test_aggregate_path_preserves_three_dots_before_a_case_suffix():
    result = _aggregate_study_output_path("patch_v1...1", "1")
    assert result.name == "patch_v1..._study.h5"


def test_aggregate_path_preserves_a_dot_inside_the_case_suffix():
    result = _aggregate_study_output_path("patch_v1.2.3", "3")
    assert result.name == "patch_v1.2._study.h5"


def test_aggregate_path_preserves_two_dots_inside_the_case_suffix():
    result = _aggregate_study_output_path("patch_v1.2.3.4", "4")
    assert result.name == "patch_v1.2.3._study.h5"


def test_aggregate_path_preserves_extension_like_case_suffix():
    result = _aggregate_study_output_path("patch_v1.2.out3", "3")
    assert result.name == "patch_v1.2.out_study.h5"


def test_aggregate_path_preserves_archive_like_case_suffix():
    result = _aggregate_study_output_path("patch_v1.2.tar.gz3", "3")
    assert result.name == "patch_v1.2.tar.gz_study.h5"


def test_aggregate_path_preserves_hidden_prefix_with_case_suffix():
    result = _aggregate_study_output_path(".patch1", "1")
    assert result.name == ".patch_study.h5"


def test_aggregate_path_preserves_hidden_dotted_prefix():
    result = _aggregate_study_output_path(".patch_v1.2", "")
    assert result.name == ".patch_v1.2_study.h5"


def test_aggregate_path_preserves_dot_only_prefix():
    result = _aggregate_study_output_path(".", "")
    assert result.name == "_study.h5"


def test_aggregate_path_preserves_double_dot_only_prefix():
    result = _aggregate_study_output_path("..", "")
    assert result.name == ".._study.h5"


def test_aggregate_path_preserves_triple_dot_only_prefix():
    result = _aggregate_study_output_path("...", "")
    assert result.name == "..._study.h5"


def test_aggregate_path_preserves_dot_only_directory():
    result = _aggregate_study_output_path("./patch_v1.2", "")
    assert result == Path("patch_v1.2_study.h5")


def test_aggregate_path_preserves_parent_directory_component():
    result = _aggregate_study_output_path("../patch_v1.2", "")
    assert result == Path("../patch_v1.2_study.h5")


def test_aggregate_path_preserves_parent_directory_with_dot():
    result = _aggregate_study_output_path("../v1.2/patch", "")
    assert result == Path("../v1.2/patch_study.h5")


def test_aggregate_path_preserves_dot_directory_with_case_suffix():
    result = _aggregate_study_output_path("./patch_v1.21", "1")
    assert result == Path("patch_v1.2_study.h5")


def test_aggregate_path_preserves_parent_directory_with_case_suffix():
    result = _aggregate_study_output_path("../patch_v1.21", "1")
    assert result == Path("../patch_v1.2_study.h5")


@pytest.mark.parametrize(
    "prefix",
    [
        "patch.0",
        "patch.1",
        "patch.2",
        "patch.3",
        "patch.4",
        "patch.5",
        "patch.6",
        "patch.7",
        "patch.8",
        "patch.9",
        "patch.10",
        "patch.11",
        "patch.12",
        "patch.13",
        "patch.14",
        "patch.15",
        "patch.16",
        "patch.17",
        "patch.18",
        "patch.19",
        "patch.20",
        "patch.21",
        "patch.22",
        "patch.23",
        "patch.24",
        "patch.25",
        "patch.26",
        "patch.27",
        "patch.28",
        "patch.29",
        "patch.30",
        "patch.31",
        "patch.32",
        "patch.33",
        "patch.34",
        "patch.35",
        "patch.36",
        "patch.37",
        "patch.38",
        "patch.39",
        "patch.40",
        "patch.41",
        "patch.42",
        "patch.43",
        "patch.44",
        "patch.45",
        "patch.46",
        "patch.47",
        "patch.48",
        "patch.49",
        "patch.50",
        "patch.51",
        "patch.52",
        "patch.53",
        "patch.54",
        "patch.55",
        "patch.56",
        "patch.57",
        "patch.58",
        "patch.59",
        "patch.60",
        "patch.61",
        "patch.62",
        "patch.63",
        "patch.64",
        "patch.65",
        "patch.66",
        "patch.67",
        "patch.68",
        "patch.69",
        "patch.70",
        "patch.71",
        "patch.72",
        "patch.73",
        "patch.74",
        "patch.75",
        "patch.76",
        "patch.77",
        "patch.78",
        "patch.79",
        "patch.80",
        "patch.81",
        "patch.82",
        "patch.83",
        "patch.84",
        "patch.85",
        "patch.86",
        "patch.87",
        "patch.88",
        "patch.89",
        "patch.90",
        "patch.91",
        "patch.92",
        "patch.93",
        "patch.94",
        "patch.95",
        "patch.96",
        "patch.97",
        "patch.98",
        "patch.99",
        "patch.100",
        "patch.101",
        "patch.102",
        "patch.103",
        "patch.104",
        "patch.105",
        "patch.106",
        "patch.107",
        "patch.108",
        "patch.109",
        "patch.110",
        "patch.111",
        "patch.112",
        "patch.113",
        "patch.114",
        "patch.115",
        "patch.116",
        "patch.117",
        "patch.118",
        "patch.119",
        "patch.120",
        "patch.121",
        "patch.122",
        "patch.123",
        "patch.124",
        "patch.125",
        "patch.126",
        "patch.127",
        "patch.128",
        "patch.129",
        "patch.130",
    ],
)
def test_aggregate_path_differs_from_legacy_with_suffix_construction(prefix):
    legacy = Path(prefix).with_name(Path(prefix).name + "_study").with_suffix(".h5")
    expected = Path(f"{prefix}_study.h5")
    assert _aggregate_study_output_path(prefix, "") == expected
    assert legacy != expected


@pytest.mark.parametrize(
    "prefix",
    [
        "results/patch.0",
        "results/patch.1",
        "results/patch.2",
        "results/patch.3",
        "results/patch.4",
        "results/patch.5",
        "results/patch.6",
        "results/patch.7",
        "results/patch.8",
        "results/patch.9",
        "results/patch.10",
        "results/patch.11",
        "results/patch.12",
        "results/patch.13",
        "results/patch.14",
        "results/patch.15",
        "results/patch.16",
        "results/patch.17",
        "results/patch.18",
        "results/patch.19",
        "results/patch.20",
        "results/patch.21",
        "results/patch.22",
        "results/patch.23",
        "results/patch.24",
        "results/patch.25",
        "results/patch.26",
        "results/patch.27",
        "results/patch.28",
        "results/patch.29",
        "results/patch.30",
        "results/patch.31",
        "results/patch.32",
        "results/patch.33",
        "results/patch.34",
        "results/patch.35",
        "results/patch.36",
        "results/patch.37",
        "results/patch.38",
        "results/patch.39",
        "results/patch.40",
        "results/patch.41",
        "results/patch.42",
        "results/patch.43",
        "results/patch.44",
        "results/patch.45",
        "results/patch.46",
        "results/patch.47",
        "results/patch.48",
        "results/patch.49",
    ],
)
def test_aggregate_path_differs_from_legacy_for_dotted_directories(prefix):
    legacy = Path(prefix).with_name(Path(prefix).name + "_study").with_suffix(".h5")
    expected = Path(f"{prefix}_study.h5")
    assert _aggregate_study_output_path(prefix, "") == expected
    assert legacy != expected


@pytest.mark.parametrize(
    ("output", "suffix"),
    [
        ("patch.01", "1"),
        ("patch.02", "2"),
        ("patch.03", "3"),
        ("patch.04", "4"),
        ("patch.05", "5"),
        ("patch.06", "6"),
        ("patch.07", "7"),
        ("patch.08", "8"),
        ("patch.09", "9"),
        ("patch.010", "10"),
        ("patch.011", "11"),
        ("patch.012", "12"),
        ("patch.013", "13"),
        ("patch.014", "14"),
        ("patch.015", "15"),
        ("patch.016", "16"),
        ("patch.017", "17"),
        ("patch.018", "18"),
        ("patch.019", "19"),
        ("patch.020", "20"),
        ("patch.021", "21"),
        ("patch.022", "22"),
        ("patch.023", "23"),
        ("patch.024", "24"),
        ("patch.025", "25"),
        ("patch.026", "26"),
        ("patch.027", "27"),
        ("patch.028", "28"),
        ("patch.029", "29"),
        ("patch.030", "30"),
        ("patch.031", "31"),
        ("patch.032", "32"),
        ("patch.033", "33"),
        ("patch.034", "34"),
        ("patch.035", "35"),
        ("patch.036", "36"),
        ("patch.037", "37"),
        ("patch.038", "38"),
        ("patch.039", "39"),
        ("patch.040", "40"),
        ("patch.041", "41"),
        ("patch.042", "42"),
        ("patch.043", "43"),
        ("patch.044", "44"),
        ("patch.045", "45"),
        ("patch.046", "46"),
        ("patch.047", "47"),
        ("patch.048", "48"),
        ("patch.049", "49"),
        ("patch.050", "50"),
    ],
)
def test_case_suffix_removal_differs_from_legacy_with_suffix_construction(output, suffix):
    expected = Path(output[:-len(suffix)] + "_study.h5")
    legacy = Path(output).with_name(Path(output).name + "_study").with_suffix(".h5")
    assert _aggregate_study_output_path(output, suffix) == expected
    assert legacy != expected


@pytest.mark.parametrize(
    ("parent", "name"),
    [
        ("results", "patch.0"),
        ("results", "patch.1"),
        ("results", "patch.2"),
        ("results", "patch.3"),
        ("results", "patch.4"),
        ("results", "patch.5"),
        ("results", "patch.6"),
        ("results", "patch.7"),
        ("results", "patch.8"),
        ("results", "patch.9"),
        ("results", "patch.10"),
        ("results", "patch.11"),
        ("results", "patch.12"),
        ("results", "patch.13"),
        ("results", "patch.14"),
        ("results", "patch.15"),
        ("results", "patch.16"),
        ("results", "patch.17"),
        ("results", "patch.18"),
        ("results", "patch.19"),
        ("results/v1.2", "patch.0"),
        ("results/v1.2", "patch.1"),
        ("results/v1.2", "patch.2"),
        ("results/v1.2", "patch.3"),
        ("results/v1.2", "patch.4"),
        ("results/v1.2", "patch.5"),
        ("results/v1.2", "patch.6"),
        ("results/v1.2", "patch.7"),
        ("results/v1.2", "patch.8"),
        ("results/v1.2", "patch.9"),
        ("results/v1.2", "patch.10"),
        ("results/v1.2", "patch.11"),
        ("results/v1.2", "patch.12"),
        ("results/v1.2", "patch.13"),
        ("results/v1.2", "patch.14"),
        ("results/v1.2", "patch.15"),
        ("results/v1.2", "patch.16"),
        ("results/v1.2", "patch.17"),
        ("results/v1.2", "patch.18"),
        ("results/v1.2", "patch.19"),
    ],
)
def test_aggregate_path_keeps_dotted_parent_and_appends_literal_suffix(parent, name):
    result = _aggregate_study_output_path(Path(parent) / name, "")
    assert result == Path(parent) / f"{name}_study.h5"
    assert result.parent == Path(parent)


@pytest.mark.parametrize(
    ("parent", "name", "suffix", "expected_name"),
    [
        ("results", "patch.01", "1", "patch.0_study.h5"),
        ("results", "patch.02", "2", "patch.0_study.h5"),
        ("results", "patch.03", "3", "patch.0_study.h5"),
        ("results", "patch.04", "4", "patch.0_study.h5"),
        ("results", "patch.05", "5", "patch.0_study.h5"),
        ("results", "patch.06", "6", "patch.0_study.h5"),
        ("results", "patch.07", "7", "patch.0_study.h5"),
        ("results", "patch.08", "8", "patch.0_study.h5"),
        ("results", "patch.09", "9", "patch.0_study.h5"),
        ("results", "patch.010", "10", "patch.0_study.h5"),
        ("results/v1.2", "patch.01", "1", "patch.0_study.h5"),
        ("results/v1.2", "patch.02", "2", "patch.0_study.h5"),
        ("results/v1.2", "patch.03", "3", "patch.0_study.h5"),
        ("results/v1.2", "patch.04", "4", "patch.0_study.h5"),
        ("results/v1.2", "patch.05", "5", "patch.0_study.h5"),
        ("results/v1.2", "patch.06", "6", "patch.0_study.h5"),
        ("results/v1.2", "patch.07", "7", "patch.0_study.h5"),
        ("results/v1.2", "patch.08", "8", "patch.0_study.h5"),
        ("results/v1.2", "patch.09", "9", "patch.0_study.h5"),
        ("results/v1.2", "patch.010", "10", "patch.0_study.h5"),
    ],
)
def test_aggregate_path_keeps_dotted_parent_and_strips_case_suffix(
    parent, name, suffix, expected_name
):
    result = _aggregate_study_output_path(Path(parent) / name, suffix)
    assert result == Path(parent) / expected_name
    assert result.parent == Path(parent)


def test_aggregate_path_for_many_dotted_prefixes_never_uses_stem_only_name():
    prefixes = [f"patch_v1.{index}" for index in range(100)]
    for prefix in prefixes:
        result = _aggregate_study_output_path(prefix, "")
        assert result.name == f"{prefix}_study.h5"
        assert result.name != "patch_v1_study.h5"
        assert result.stem == f"{prefix}_study"


def test_aggregate_path_for_many_extension_prefixes_never_uses_stem_only_name():
    extensions = [
        "out",
        "in",
        "csv",
        "json",
        "yaml",
        "yml",
        "txt",
        "log",
        "dat",
        "tar",
        "gz",
        "bz2",
        "xz",
        "zst",
        "7z",
        "zip",
        "rar",
        "h5",
        "hdf5",
        "study",
    ]
    for extension in extensions:
        prefix = f"run.{extension}"
        result = _aggregate_study_output_path(prefix, "")
        assert result.name == f"run.{extension}_study.h5"
        assert result.name != "run_study.h5"
        assert result.stem == f"run.{extension}_study"


def test_aggregate_path_for_many_decimal_prefixes_never_uses_stem_only_name():
    prefixes = [f"antenna_{index / 10:.1f}mm" for index in range(100)]
    for prefix in prefixes:
        result = _aggregate_study_output_path(prefix, "")
        assert result.name == f"{prefix}_study.h5"
        assert result.name != "antenna_0_study.h5"


def test_aggregate_path_for_many_version_prefixes_never_uses_stem_only_name():
    prefixes = [f"guide_v2.{index}" for index in range(100)]
    for prefix in prefixes:
        result = _aggregate_study_output_path(prefix, "")
        assert result.name == f"{prefix}_study.h5"
        assert result.name != "guide_v2_study.h5"


def test_aggregate_path_for_many_dotted_prefixes_has_no_duplicates():
    prefixes = [f"patch_v1.{index}" for index in range(100)]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))


def test_aggregate_path_for_many_extension_prefixes_has_no_duplicates():
    extensions = [f"ext{index}" for index in range(100)]
    prefixes = [f"run.{extension}" for extension in extensions]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))


def test_aggregate_path_for_many_decimal_prefixes_has_no_duplicates():
    prefixes = [f"antenna_{index / 10:.1f}mm" for index in range(100)]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))


def test_aggregate_path_for_many_version_prefixes_has_no_duplicates():
    prefixes = [f"guide_v2.{index}" for index in range(100)]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))


def test_aggregate_path_for_many_dotted_directories_has_no_duplicates():
    prefixes = [f"results/v1.{index}/patch" for index in range(100)]
    aggregates = [_aggregate_study_output_path(prefix, "") for prefix in prefixes]
    assert len(aggregates) == len(set(aggregates))


def test_aggregate_path_for_empty_string_prefix():
    assert _aggregate_study_output_path("", "") == Path("_study.h5")


def test_aggregate_path_for_current_directory_prefix():
    assert _aggregate_study_output_path(".", "") == Path("_study.h5")


def test_aggregate_path_for_empty_string_prefix_with_case_suffix():
    assert _aggregate_study_output_path("", "1") == Path("_study.h5")


def test_aggregate_path_for_current_directory_prefix_with_case_suffix():
    assert _aggregate_study_output_path(".", "1") == Path("_study.h5")


def test_aggregate_path_for_current_directory_with_dotted_child():
    assert _aggregate_study_output_path("./patch.v1.2", "") == Path(
        "patch.v1.2_study.h5"
    )


def test_aggregate_path_for_parent_directory_with_dotted_child():
    assert _aggregate_study_output_path("../patch.v1.2", "") == Path(
        "../patch.v1.2_study.h5"
    )
