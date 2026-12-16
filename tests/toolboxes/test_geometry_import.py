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

import csv
import sys

import h5py
import numpy as np
import pytest

from gprMax.toolboxes.GeometryImport import cli
from gprMax.toolboxes.GeometryImport.common import (
    build_tag_volume,
    unique_normalised_tags,
    write_geometry_hdf5,
    write_null_material_database,
)
from gprMax.toolboxes.GeometryImport.mesh import MeshRegion, MeshSource
from gprMax.toolboxes.GeometryImport.volume import (
    LabelVolume,
    _canonicalise_axis_aligned,
    _integer_labels,
    convert_label_volume,
    write_label_template,
)
from gprMax.toolboxes.STEPtoVoxel.voxeliser import make_grid_from_bbox


def test_component_tags_are_compact_and_independent_of_components():
    components = np.asarray([[[0, 1, 2, -1]]], dtype=np.int16)

    tags, names = build_tag_volume(components, ("eye", "eye", None))

    assert names == ("untagged", "eye")
    assert tags.dtype == np.uint8
    np.testing.assert_array_equal(tags.ravel(), [1, 1, 0, 0])


def test_tag_dtype_expands_only_when_required():
    components = np.arange(256, dtype=np.int16).reshape(1, 16, 16)
    tags, names = build_tag_volume(components, tuple(f"part_{index}" for index in range(256)))

    assert len(names) == 257
    assert tags.dtype == np.uint16


def test_external_names_are_normalised_without_accidental_merging():
    assert unique_normalised_tags(("left eye", "left-eye", "left eye")) == (
        "left_eye",
        "left-eye",
        "left_eye_2",
    )


def test_zero_padding_grid_still_encloses_fractional_lower_bound():
    lower = np.asarray((0.0006, -0.0014, 0.002))
    upper = np.asarray((0.0031, 0.0022, 0.0045))

    grid = make_grid_from_bbox(
        lower,
        upper,
        dx=0.001,
        dy=0.001,
        dz=0.001,
        pad=0,
    )

    assert np.all(grid.origin_world <= lower)
    assert np.all(grid.origin_world + grid.nxyz * grid.dxyz_world >= upper)


def test_grid_lattice_snap_is_stable_at_roundoff_scale():
    lower = np.asarray((0.001 - 1e-15, 0.0, 0.0))
    upper = np.asarray((0.002, 0.001, 0.001))

    grid = make_grid_from_bbox(lower, upper, dx=0.001, pad=0)

    assert grid.origin_world[0] == pytest.approx(0.001)


def test_grid_upper_bound_on_a_lattice_plane_adds_no_empty_cell():
    # (0.05 - 0.03) / 0.002 is 10.000000000000002 in floating point.
    grid = make_grid_from_bbox(np.full(3, 0.03), np.full(3, 0.05), dx=0.002, pad=1)

    np.testing.assert_array_equal(grid.nxyz, (12, 12, 12))
    np.testing.assert_allclose(grid.origin_world, 0.028)


def test_shared_writer_omits_tags_when_none_exist(tmp_path):
    path = tmp_path / "geometry.h5"
    write_geometry_hdf5(path, np.zeros((2, 1, 1), dtype=np.int16), (1e-3, 1e-3, 1e-3))

    with h5py.File(path) as geometry:
        assert "tag_data" not in geometry
        assert "tag_names" not in geometry
        assert "GeometryTagsSchemaVersion" not in geometry.attrs


@pytest.mark.parametrize(
    "data",
    (
        np.asarray([[[65535]]], dtype=np.uint32),
        np.asarray([[[1.5]]], dtype=float),
    ),
)
def test_shared_writer_rejects_indices_which_cannot_be_stored_safely(tmp_path, data):
    with pytest.raises(ValueError):
        write_geometry_hdf5(tmp_path / "geometry.h5", data, (1e-3, 1e-3, 1e-3))


@pytest.mark.parametrize(
    "spacing",
    ((0.0, 1e-3, 1e-3), (np.nan, 1e-3, 1e-3), (np.inf, 1e-3, 1e-3)),
)
def test_shared_writer_rejects_invalid_spacing(tmp_path, spacing):
    with pytest.raises(ValueError, match="three positive values"):
        write_geometry_hdf5(
            tmp_path / "geometry.h5",
            np.zeros((1, 1, 1), dtype=np.int16),
            spacing,
        )


def test_shared_writer_rejects_nonfinite_origin(tmp_path):
    target = tmp_path / "geometry.h5"
    with pytest.raises(ValueError, match="finite coordinates"):
        write_geometry_hdf5(
            target,
            np.zeros((1, 1, 1), dtype=np.int16),
            (1e-3, 1e-3, 1e-3),
            origin=(0.0, np.nan, 0.0),
        )
    assert not target.exists()


def test_shared_writer_preserves_destination_on_failure(tmp_path):
    target = tmp_path / "geometry.h5"
    sentinel = b"existing_geometry_file_content"
    target.write_bytes(sentinel)

    with pytest.raises(ValueError, match="finite coordinates"):
        write_geometry_hdf5(
            target,
            np.zeros((1, 1, 1), dtype=np.int16),
            (1e-3, 1e-3, 1e-3),
            origin=(0.0, np.nan, 0.0),
        )

    assert target.read_bytes() == sentinel


def test_shared_writer_preserves_destination_on_hdf5_write_failure(tmp_path, monkeypatch):
    target = tmp_path / "geometry.h5"
    sentinel = b"existing_geometry_file_content"
    target.write_bytes(sentinel)
    writes_started = []

    def failing_write_tags(h5, *args, **kwargs):
        assert "data" in h5
        assert "dx_dy_dz" in h5.attrs
        writes_started.append(h5.filename)
        h5.create_dataset("partial_tags", data=np.asarray([1, 2], dtype=np.int16))
        raise OSError("disk full")

    monkeypatch.setattr(
        "gprMax.toolboxes.GeometryImport.common.write_tag_datasets",
        failing_write_tags,
    )

    with pytest.raises(OSError, match="disk full"):
        write_geometry_hdf5(
            target,
            np.zeros((2, 2, 2), dtype=np.int16),
            (1e-3, 1e-3, 1e-3),
            origin=(0.0, 0.0, 0.0),
            material_keys=["pec"],
        )

    assert len(writes_started) == 1
    assert target.read_bytes() == sentinel
    assert [path.name for path in tmp_path.iterdir()] == ["geometry.h5"]


def test_write_null_material_database_preserves_destination_on_error(tmp_path, monkeypatch):
    target = tmp_path / "materials.json"
    sentinel = b"previous_database_content"
    target.write_bytes(sentinel)

    def failing_write_database(*args, **kwargs):
        raise OSError("injected write failure")

    monkeypatch.setattr("gprMax.toolboxes.GeometryImport.common.write_database", failing_write_database)

    # When target exists and is incompatible, it raises ValueError before write_database
    # Here test writing to a new target path that fails during write_database
    new_target = tmp_path / "new_materials.json"
    with pytest.raises(OSError, match="injected write failure"):
        write_null_material_database(
            new_target,
            "geom_materials",
            ["mat1"],
            source="test",
        )
    assert not new_target.exists()


def test_axis_permutation_and_flip_preserve_label_positions():
    data = np.arange(24).reshape(2, 3, 4)
    # Source axis 0 points to -y, source 1 to +x, source 2 to +z.
    vectors = np.asarray(((0, -2, 0), (3, 0, 0), (0, 0, 4)), dtype=float)

    result, spacing, origin = _canonicalise_axis_aligned(data, vectors, (10, 20, 30), unit_factor=1e-3)

    expected = np.flip(np.transpose(data, (1, 0, 2)), axis=1)
    np.testing.assert_array_equal(result, expected)
    assert spacing == (0.003, 0.002, 0.004)
    assert origin == pytest.approx((0.01, 0.018, 0.03))


def test_label_reader_uses_smallest_safe_integer_storage():
    assert _integer_labels(np.asarray([[[0.0, 255.0]]])).dtype == np.uint8
    assert _integer_labels(np.asarray([[[-1, 128]]])).dtype == np.int16


def test_label_reader_rejects_complex_values():
    with pytest.raises(ValueError, match="complex"):
        _integer_labels(np.asarray([[[1 + 0j]]]))


def test_label_template_keeps_background_available_but_excluded(tmp_path):
    volume = LabelVolume(
        np.asarray([[[0, 1]]]),
        (1e-3, 1e-3, 1e-3),
        (0, 0, 0),
        {1: "grey matter"},
        "synthetic",
    )
    path = write_label_template(volume, tmp_path / "labels.csv")

    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["label"] == "0"
    assert rows[0]["include"] == "n"
    assert rows[1]["geometry_tag"] == "grey_matter"


def test_label_conversion_writes_materials_and_semantic_tags(tmp_path, monkeypatch):
    volume = LabelVolume(
        np.asarray([[[0, 1, 2, 2]]]),
        (1e-3, 2e-3, 3e-3),
        (0.1, 0.2, 0.3),
        {1: "left eye", 2: "right eye"},
        "synthetic",
    )
    monkeypatch.setattr(
        "gprMax.toolboxes.GeometryImport.volume.load_label_volume",
        lambda source, unit="auto": volume,
    )
    assignments = tmp_path / "labels.csv"
    assignments.write_text(
        "label,name,include,material_name,geometry_tag\n"
        "0,background,n,,\n"
        "1,left eye,y,vitreous,left_eye\n"
        "2,right eye,y,vitreous,right_eye\n",
        encoding="utf-8",
    )

    result = convert_label_volume("unused.nii", assignments, tmp_path / "output")

    # The reusable HDF5 geometry does not depend on the optional PyVista/VTK
    # visualisation stack used to create ``geometry_preview.vti``.
    if result.preview_file is not None:
        assert result.preview_file.is_file()
    with h5py.File(result.geometry_file) as geometry:
        assert [value.decode() for value in geometry["material_keys"][:]] == ["material_000_vitreous"]
        assert [value.decode() for value in geometry["tag_names"][:]] == [
            "untagged",
            "left_eye",
            "right_eye",
        ]
        np.testing.assert_array_equal(geometry["data"][:].ravel(), [-1, 0, 0, 0])
        np.testing.assert_array_equal(geometry["tag_data"][:].ravel(), [0, 1, 2, 2])
        assert tuple(geometry.attrs["origin_xyz"]) == pytest.approx((0.0995, 0.199, 0.2985))


def test_prepare_volume_assignments_refuses_to_overwrite_without_flag(tmp_path, monkeypatch, capsys):
    volume = LabelVolume(
        np.asarray([[[0, 1]]]),
        (1e-3, 1e-3, 1e-3),
        (0, 0, 0),
        {1: "organ"},
        "synthetic",
    )
    monkeypatch.setattr(
        "gprMax.toolboxes.GeometryImport.cli.load_label_volume",
        lambda source, unit="auto": volume,
    )
    source = tmp_path / "source.nii"
    source.touch()
    assignments = tmp_path / "labels.csv"
    assignments.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["geometry_import", "volume", "prepare", str(source), str(assignments)],
    )

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert assignments.read_text(encoding="utf-8") == "existing"


def test_prepare_volume_assignments_overwrites_with_flag(tmp_path, monkeypatch):
    volume = LabelVolume(
        np.asarray([[[0, 1]]]),
        (1e-3, 1e-3, 1e-3),
        (0, 0, 0),
        {1: "organ"},
        "synthetic",
    )
    monkeypatch.setattr(
        "gprMax.toolboxes.GeometryImport.cli.load_label_volume",
        lambda source, unit="auto": volume,
    )
    source = tmp_path / "source.nii"
    source.touch()
    assignments = tmp_path / "labels.csv"
    assignments.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "geometry_import",
            "volume",
            "prepare",
            str(source),
            str(assignments),
            "--overwrite",
        ],
    )

    cli.main()

    assert assignments.read_text(encoding="utf-8").startswith("label,name,include,material_name,geometry_tag\n")


def test_prepare_mesh_assignments_refuses_to_overwrite_without_flag(tmp_path, monkeypatch, capsys):
    mesh_source = MeshSource(
        dataset=None,
        regions=(MeshRegion(source_value="1", name="surface", compact_id=0, cell_count=1),),
        kind="surface",
        source_region_array="regions",
    )
    monkeypatch.setattr(
        "gprMax.toolboxes.GeometryImport.cli.load_mesh_source",
        lambda source, unit, region_array=None: mesh_source,
    )
    source = tmp_path / "mesh.vtk"
    source.touch()
    assignments = tmp_path / "mesh_assignments.csv"
    assignments.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "geometry_import",
            "mesh",
            "prepare",
            str(source),
            "--unit",
            "m",
            str(assignments),
        ],
    )

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert assignments.read_text(encoding="utf-8") == "existing"


def test_prepare_mesh_assignments_overwrites_with_flag(tmp_path, monkeypatch):
    mesh_source = MeshSource(
        dataset=None,
        regions=(MeshRegion(source_value="1", name="surface", compact_id=0, cell_count=1),),
        kind="surface",
        source_region_array="regions",
    )
    monkeypatch.setattr(
        "gprMax.toolboxes.GeometryImport.cli.load_mesh_source",
        lambda source, unit, region_array=None: mesh_source,
    )
    source = tmp_path / "mesh.vtk"
    source.touch()
    assignments = tmp_path / "mesh_assignments.csv"
    assignments.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "geometry_import",
            "mesh",
            "prepare",
            str(source),
            "--unit",
            "m",
            str(assignments),
            "--overwrite",
        ],
    )

    cli.main()

    assert assignments.read_text(encoding="utf-8").startswith("region,include,priority,material_name,geometry_tag\n")


@pytest.mark.parametrize(
    ("subcommand", "extra_args"),
    [
        ("inspect", []),
        ("prepare", ["assignments.csv"]),
        ("convert", ["assignments.csv", "out_dir"]),
    ],
)
def test_volume_cli_missing_source_reports_clean_parser_error(
    tmp_path, capsys, subcommand, extra_args
):
    missing = tmp_path / "missing.nii"
    argv = ["volume", subcommand, str(missing)] + [str(tmp_path / arg) for arg in extra_args]

    with pytest.raises(SystemExit) as error:
        cli.main(argv)

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "missing.nii" in stderr
    assert "Traceback" not in stderr


@pytest.mark.parametrize(
    ("subcommand", "extra_args"),
    [
        ("inspect", []),
        ("prepare", ["assignments.csv"]),
        ("convert", ["assignments.csv", "out_dir"]),
    ],
)
def test_volume_cli_unsupported_extension_reports_clean_parser_error(
    tmp_path, capsys, subcommand, extra_args
):
    source = tmp_path / "volume.txt"
    source.touch()
    argv = ["volume", subcommand, str(source)] + [str(tmp_path / arg) for arg in extra_args]

    with pytest.raises(SystemExit) as error:
        cli.main(argv)

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "Supported label volumes" in stderr
    assert "Traceback" not in stderr


@pytest.mark.parametrize(
    ("subcommand", "extra_args"),
    [
        ("inspect", []),
        ("prepare", ["assignments.csv"]),
        ("convert", ["assignments.csv", "out_dir"]),
    ],
)
@pytest.mark.parametrize(
    ("exc_factory", "expected_msg"),
    [
        (lambda src: FileNotFoundError(src), "missing.vtp"),
        (
            lambda _src: ValueError("Cell-data region array 'bad' was not found"),
            "Cell-data region array",
        ),
        (
            lambda _src: RuntimeError("Gmsh and VTK-family mesh import requires PyVista/VTK"),
            "PyVista/VTK",
        ),
    ],
)
def test_mesh_cli_loader_errors_report_clean_parser_error(
    tmp_path, monkeypatch, capsys, subcommand, extra_args, exc_factory, expected_msg
):
    source = tmp_path / "missing.vtp"

    def failing_loader(*_args, **_kwargs):
        raise exc_factory(source)

    monkeypatch.setattr("gprMax.toolboxes.GeometryImport.cli.load_mesh_source", failing_loader)
    monkeypatch.setattr("gprMax.toolboxes.GeometryImport.mesh.load_mesh_source", failing_loader)

    argv = ["mesh", subcommand, str(source), "--unit", "m"] + [
        str(tmp_path / arg) for arg in extra_args
    ]
    if subcommand == "convert":
        argv += ["--voxel-size", "0.001"]

    with pytest.raises(SystemExit) as error:
        cli.main(argv)

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert expected_msg in stderr
    assert "Traceback" not in stderr


@pytest.mark.parametrize(
    ("invalid_flags", "expected_msg"),
    [
        (
            ["--voxel-size", "0.001", "0.002"],
            "voxel size requires one isotropic or three x-y-z values",
        ),
        (
            ["--voxel-size", "0.001", "0.002", "0.003", "0.004"],
            "voxel size requires one isotropic or three x-y-z values",
        ),
        (["--voxel-size", "-0.001"], "voxel_size must contain three positive values in metres"),
        (["--voxel-size", "0"], "voxel_size must contain three positive values in metres"),
        (
            ["--voxel-size", "nan", "0.001", "0.001"],
            "voxel_size must contain three positive values in metres",
        ),
        (["--voxel-size", "0.001", "--pad-cells", "-1"], "pad_cells must be non-negative"),
        (["--voxel-size", "0.001", "--supersample", "0"], "supersample must be at least one"),
    ],
)
def test_mesh_cli_convert_invalid_grid_options_report_clean_parser_error(
    tmp_path, capsys, invalid_flags, expected_msg
):
    argv = [
        "mesh",
        "convert",
        str(tmp_path / "mesh.vtp"),
        str(tmp_path / "assignments.csv"),
        str(tmp_path / "out_dir"),
        "--unit",
        "m",
    ] + invalid_flags

    with pytest.raises(SystemExit) as error:
        cli.main(argv)

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert expected_msg in stderr
    assert "Traceback" not in stderr


def test_volume_cli_convert_invalid_assignments_and_output_conflict(tmp_path, monkeypatch, capsys):
    volume = LabelVolume(
        np.asarray([[[0, 1]]]),
        (1e-3, 1e-3, 1e-3),
        (0, 0, 0),
        {1: "organ"},
        "synthetic",
    )
    monkeypatch.setattr(
        "gprMax.toolboxes.GeometryImport.volume.load_label_volume",
        lambda source, unit="auto": volume,
    )
    source = tmp_path / "source.nii"
    source.touch()
    missing_csv = tmp_path / "missing.csv"

    with pytest.raises(SystemExit) as error:
        cli.main(["volume", "convert", str(source), str(missing_csv), str(tmp_path / "out")])

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "missing.csv" in stderr
    assert "Traceback" not in stderr

    valid_csv = tmp_path / "labels.csv"
    valid_csv.write_text(
        "label,name,include,material_name,geometry_tag\n"
        "0,background,n,,\n"
        "1,organ,y,tissue,organ\n",
        encoding="utf-8",
    )
    output_file_blocker = tmp_path / "existing_file"
    output_file_blocker.write_text("not a directory", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        cli.main(["volume", "convert", str(source), str(valid_csv), str(output_file_blocker)])

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "existing_file" in stderr
    assert "Traceback" not in stderr


def test_volume_cli_inspect_and_convert_succeed_and_load_once(tmp_path, monkeypatch, capsys):
    volume = LabelVolume(
        np.asarray([[[0, 1]]]),
        (1e-3, 1e-3, 1e-3),
        (0.0, 0.0, 0.0),
        {1: "organ"},
        "synthetic",
    )
    load_calls = 0

    def fake_load(source, unit="auto"):
        nonlocal load_calls
        load_calls += 1
        return volume

    monkeypatch.setattr("gprMax.toolboxes.GeometryImport.cli.load_label_volume", fake_load)
    monkeypatch.setattr("gprMax.toolboxes.GeometryImport.volume.load_label_volume", fake_load)

    source = tmp_path / "source.nii"
    source.touch()

    cli.main(["volume", "inspect", str(source)])
    assert '"format": "synthetic"' in capsys.readouterr().out
    assert load_calls == 1

    assignments = tmp_path / "labels.csv"
    assignments.write_text(
        "label,name,include,material_name,geometry_tag\n"
        "0,background,n,,\n"
        "1,organ,y,tissue,organ\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "vol_out"
    cli.main(["volume", "convert", str(source), str(assignments), str(out_dir)])
    assert load_calls == 2
    assert (out_dir / "geometry.h5").is_file()


@pytest.mark.parametrize(
    ("voxel_args", "expected_voxel_size"),
    [
        (["0.002"], (0.002, 0.002, 0.002)),
        (["0.001", "0.002", "0.003"], (0.001, 0.002, 0.003)),
    ],
)
def test_mesh_cli_convert_accepts_isotropic_and_anisotropic_voxel_size(
    tmp_path, monkeypatch, capsys, voxel_args, expected_voxel_size
):
    recorded = {}

    def fake_convert_mesh(source_path, assignments_csv, output_dir, **kwargs):
        recorded["kwargs"] = kwargs
        return type("Result", (), {"geometry_file": tmp_path / "out" / "geometry.h5"})()

    monkeypatch.setattr("gprMax.toolboxes.GeometryImport.cli.convert_mesh", fake_convert_mesh)
    cli.main(
        [
            "mesh",
            "convert",
            str(tmp_path / "mesh.vtp"),
            str(tmp_path / "assignments.csv"),
            str(tmp_path / "out"),
            "--unit",
            "m",
            "--voxel-size",
            *voxel_args,
        ]
    )

    assert recorded["kwargs"]["voxel_size"] == expected_voxel_size
    assert "geometry.h5" in capsys.readouterr().out
