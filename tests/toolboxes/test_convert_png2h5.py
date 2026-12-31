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

import json
import os
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from PIL import Image

import gprMax
import gprMax.model as model_mod
from gprMax.toolboxes.Utilities.convert_png2h5 import Cursor, convert_png, main


def test_cursor_records_material_on_its_instance(monkeypatch):
    monkeypatch.setattr("gprMax.toolboxes.Utilities.convert_png2h5.plt.connect", lambda *args: None)
    materials = []
    image = np.array([[[0.1, 0.2, 0.3, 1.0]]])
    cursor = Cursor(image, materials)

    cursor(SimpleNamespace(dblclick=False, xdata=0, ydata=0))

    assert len(materials) == 1
    np.testing.assert_array_equal(materials[0], [25, 51, 76, 255])


def test_cursor_preserves_integer_rgb_values(monkeypatch):
    monkeypatch.setattr("gprMax.toolboxes.Utilities.convert_png2h5.plt.connect", lambda *args: None)
    materials = []
    image = np.array([[[10, 20, 30]]], dtype=np.uint8)
    cursor = Cursor(image, materials)

    cursor(SimpleNamespace(dblclick=False, xdata=0, ydata=0))

    np.testing.assert_array_equal(materials[0], [10, 20, 30])


def test_cursor_uses_displayed_pixel_boundaries(monkeypatch):
    monkeypatch.setattr("gprMax.toolboxes.Utilities.convert_png2h5.plt.connect", lambda *args: None)
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    materials = []
    cursor = Cursor(image, materials)

    for x, y in [(-0.6, 0), (0, 1.6), (0.6, 0.8)]:
        cursor(SimpleNamespace(dblclick=False, xdata=x, ydata=y))

    np.testing.assert_array_equal(materials, [image[1, 1]])


@pytest.mark.parametrize("rows, columns", [(2, 1), (1, 2)])
def test_cursor_just_inside_single_pixel_axis(monkeypatch, rows, columns):
    monkeypatch.setattr("gprMax.toolboxes.Utilities.convert_png2h5.plt.connect", lambda *args: None)
    image = np.arange(6, dtype=np.uint8).reshape(rows, columns, 3)
    materials = []
    cursor = Cursor(image, materials)

    x, y = (0.5, 1) if columns == 1 else (1, 0.5)
    cursor(SimpleNamespace(dblclick=False, xdata=x, ydata=y))
    assert not materials

    inside = np.nextafter(0.5, 0.0)
    x, y = (inside, 1) if columns == 1 else (1, inside)
    cursor(SimpleNamespace(dblclick=False, xdata=x, ydata=y))
    np.testing.assert_array_equal(materials, [image[-1, -1]])


def _png(filename):
    # Rows are stored top to bottom. The converter's established clockwise
    # rotation maps these to an (x, y) cell-centred geometry array.
    pixels = np.asarray(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            [[0, 0, 255], [255, 0, 0], [0, 255, 0]],
        ],
        dtype=np.uint8,
    )
    Image.fromarray(pixels).save(filename)


def _complete_database(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    for index, material in enumerate(document["materials"].values(), start=1):
        material["base"] = {
            "relative_permittivity": float(index + 2),
            "electric_conductivity_s_per_m": 0.0,
            "relative_permeability": 1.0,
            "magnetic_conductivity_s_per_m": 0.0,
        }
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def test_convert_png_writes_current_geometry_and_json_material_schema(tmp_path):
    image = tmp_path / "layers.png"
    _png(image)

    result = convert_png(
        image,
        (0.001, 0.002, 0.003),
        ([255, 0, 0], [0, 255, 0]),
        zcells=2,
    )

    assert result.geometry_file == tmp_path / "layers.h5"
    assert result.material_database_file == tmp_path / "layers_materials.json"
    assert result.material_database_id == "layers_materials"
    assert result.material_names == ("rgb_255_0_0", "rgb_0_255_0")
    assert result.shape == (3, 2, 2)
    with h5py.File(result.geometry_file, "r") as geometry:
        assert geometry.attrs["MaterialDatabase"] == "layers_materials"
        assert geometry.attrs["MaterialDatabaseSchemaVersion"] == 1
        assert geometry.attrs["dx_dy_dz"] == pytest.approx((0.001, 0.002, 0.003))
        assert tuple(geometry.attrs["shape_nxyz"]) == (3, 2, 2)
        assert [value.decode() for value in geometry["material_keys"][:]] == list(
            result.material_keys
        )
        expected_xy = np.asarray([[-1, 0], [0, 1], [1, -1]], dtype=np.int16)
        np.testing.assert_array_equal(geometry["data"][:, :, 0], expected_xy)
        np.testing.assert_array_equal(geometry["data"][:, :, 1], expected_xy)

    database = json.loads(result.material_database_file.read_text(encoding="utf-8"))
    assert database["schema"] == "gprMax-material-database"
    assert database["schema_version"] == 1
    assert database["database"]["id"] == "layers_materials"
    assert list(database["materials"]) == list(result.material_keys)
    red = database["materials"][result.material_keys[0]]
    assert red["base"]["relative_permittivity"] is None
    assert red["metadata"]["original_id"] == "rgb_255_0_0"
    assert red["metadata"]["selected_colour"] == [255, 0, 0]


def test_convert_png_preserves_edited_material_database(tmp_path):
    image = tmp_path / "layers.png"
    _png(image)
    result = convert_png(image, (0.001, 0.001, 0.001), ([255, 0, 0],), zcells=1)
    _complete_database(result.material_database_file)
    edited = result.material_database_file.read_text(encoding="utf-8")

    convert_png(image, (0.001, 0.001, 0.001), ([255, 0, 0],), zcells=1)

    assert result.material_database_file.read_text(encoding="utf-8") == edited


def test_convert_png_rejects_changed_mapping_before_replacing_geometry(tmp_path):
    image = tmp_path / "layers.png"
    _png(image)
    result = convert_png(image, (0.001, 0.001, 0.001), ([255, 0, 0],), zcells=1)
    original_geometry = result.geometry_file.read_bytes()

    with pytest.raises(ValueError, match="keys which do not match"):
        convert_png(
            image,
            (0.001, 0.001, 0.001),
            ([255, 0, 0], [0, 255, 0]),
            zcells=1,
        )

    assert result.geometry_file.read_bytes() == original_geometry


def _capture_built_grid(monkeypatch):
    captured = {}
    original_build = model_mod.Model.build

    def patched_build(self):
        original_build(self)
        captured["grid"] = self.G

    monkeypatch.setattr(model_mod.Model, "build", patched_build)
    return captured


@pytest.mark.integration
@pytest.mark.parametrize("averaging", ("n", "y"))
def test_png_geometry_pair_round_trips_through_geometry_objects_read(
    tmp_path, monkeypatch, averaging
):
    image = tmp_path / "layers.png"
    _png(image)
    result = convert_png(
        image,
        (0.001, 0.001, 0.001),
        ([255, 0, 0], [0, 255, 0]),
        zcells=2,
    )
    _complete_database(result.material_database_file)

    scene = gprMax.Scene()
    scene.add(gprMax.Title(name="PNG geometry import"))
    scene.add(gprMax.Discretisation(p1=(0.001, 0.001, 0.001)))
    scene.add(gprMax.Domain(p1=(0.005, 0.004, 0.003)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(time=1e-12))
    scene.add(
        gprMax.GeometryObjectsRead(
            p1=(0.001, 0.001, 0.0),
            geofile=str(result.geometry_file),
            material_database=result.material_database_id,
            averaging=averaging,
        )
    )
    captured = _capture_built_grid(monkeypatch)
    gprMax.run(
        scenes=[scene],
        n=1,
        geometry_only=True,
        outputfile=tmp_path / "png_geometry_import",
        hide_progress_bars=True,
    )

    grid = captured["grid"]
    names_by_id = {material.numID: material.ID for material in grid.materials}
    imported = np.vectorize(names_by_id.__getitem__)(grid.solid[1:4, 1:3, 0:2])
    database = result.material_database_id
    red = f"rgb_255_0_0{{{database}}}"
    green = f"rgb_0_255_0{{{database}}}"
    expected_xy = np.asarray(
        [["free_space", red], [red, green], [green, "free_space"]],
        dtype=object,
    )
    np.testing.assert_array_equal(imported[:, :, 0], expected_xy)
    np.testing.assert_array_equal(imported[:, :, 1], expected_xy)


def test_convert_png_normalizes_image_and_companion_names_safely(tmp_path):
    image = tmp_path / "layers.png"
    _png(image)
    original_image = image.read_bytes()

    from_image_name = convert_png(
        image,
        (0.001, 0.001, 0.001),
        ([255, 0, 0],),
        output_file=image,
    )
    assert from_image_name.geometry_file == tmp_path / "layers.h5"
    assert from_image_name.material_database_file == tmp_path / "layers_materials.json"
    assert from_image_name.geometry_file.is_file()
    assert from_image_name.material_database_file.is_file()
    assert image.read_bytes() == original_image

    from_db_name = convert_png(
        image,
        (0.001, 0.001, 0.001),
        ([255, 0, 0],),
        output_file=tmp_path / "layers_materials.json",
    )
    assert from_db_name.geometry_file == tmp_path / "layers_materials.h5"
    assert from_db_name.material_database_file == tmp_path / "layers_materials_materials.json"
    assert from_db_name.geometry_file.is_file()
    assert from_db_name.material_database_file.is_file()
    assert image.read_bytes() == original_image


def test_convert_png_rejects_final_path_symlink_and_hardlink_collisions(tmp_path):
    image = tmp_path / "layers.png"
    _png(image)
    original_image = image.read_bytes()

    symlink_h5 = tmp_path / "alias.h5"
    symlink_h5.symlink_to(image)
    with pytest.raises(ValueError, match="must not overwrite the input image"):
        convert_png(
            image,
            (0.001, 0.001, 0.001),
            ([255, 0, 0],),
            output_file=symlink_h5,
        )

    hardlink_h5 = tmp_path / "hard.h5"
    os.link(image, hardlink_h5)
    with pytest.raises(ValueError, match="must not overwrite the input image"):
        convert_png(
            image,
            (0.001, 0.001, 0.001),
            ([255, 0, 0],),
            output_file=hardlink_h5,
        )

    db_link = tmp_path / "dbtarget_materials.json"
    db_link.symlink_to(image)
    with pytest.raises(ValueError, match="must not overwrite the input image"):
        convert_png(
            image,
            (0.001, 0.001, 0.001),
            ([255, 0, 0],),
            output_file=tmp_path / "dbtarget.h5",
        )

    db_real = tmp_path / "same_materials.json"
    db_real.write_text("{}", encoding="utf-8")
    geom_link = tmp_path / "same.h5"
    geom_link.symlink_to(db_real)
    with pytest.raises(ValueError, match="must not overwrite the material database file"):
        convert_png(
            image,
            (0.001, 0.001, 0.001),
            ([255, 0, 0],),
            output_file=geom_link,
        )

    assert image.read_bytes() == original_image


def test_convert_png2h5_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0
    assert "dx dy dz" in capsys.readouterr().out


@pytest.mark.parametrize("bad_val", ["inf", "nan", "-inf"])
def test_convert_png2h5_cli_rejects_non_finite_spacing(tmp_path, bad_val):
    image = tmp_path / "layers.png"
    _png(image)

    with pytest.raises(SystemExit):
        main([str(image), bad_val, "0.001", "0.001"])


@pytest.mark.parametrize(
    ("output_name", "expected_file"),
    [
        ("survey.v2", "survey.v2.h5"),
        ("survey.v2.h5", "survey.v2.h5"),
        ("survey.v2.H5", "survey.v2.h5"),
        ("antenna_1.5GHz", "antenna_1.5GHz.h5"),
        ("model", "model.h5"),
    ],
)
def test_convert_png_preserves_dotted_output_filename(tmp_path, output_name, expected_file):
    image = tmp_path / "layers.png"
    _png(image)
    out = tmp_path / output_name

    result = convert_png(
        image,
        (0.001, 0.001, 0.001),
        ([255, 0, 0],),
        zcells=1,
        output_file=out,
    )

    assert result.geometry_file == tmp_path / expected_file
    assert result.geometry_file.is_file()
    assert result.material_database_file.is_file()
    assert result.material_database_file.name == f"{result.material_database_id}.json"
