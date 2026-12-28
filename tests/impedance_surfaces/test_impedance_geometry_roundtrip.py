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

"""Surface-impedance geometry survives #geometry_objects_write/read."""

import json
import logging

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.model import Model

DL = 1e-3
DOMAIN = 0.032
FIELDS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


@pytest.fixture(autouse=True)
def restore_package_logging():
    yield
    logger = logging.getLogger("gprMax")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True


def _scene(title, *, solve):
    scene = gprMax.Scene()
    scene.add(gprMax.Title(name=title))
    scene.add(gprMax.Domain(p1=(DOMAIN,) * 3))
    scene.add(gprMax.Discretisation(p1=(DL,) * 3))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(iterations=800))
    scene.add(gprMax.OMPThreads(1))
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
    if solve:
        scene.add(
            gprMax.HertzianDipole(
                polarisation="z", p1=(0.005, 0.016, 0.016), waveform_id="pulse"
            )
        )
        scene.add(gprMax.Rx(p1=(0.026, 0.016, 0.016)))
    return scene


def _add_surface_impedance(scene):
    scene.add(gprMax.SurfaceImpedance(id="wall", resistance=50.0))
    scene.add(
        gprMax.Box(p1=(0.012, 0.012, 0.012), p2=(0.020, 0.020, 0.020), material_id="wall")
    )


def _export(tmp_path):
    scene = _scene("sib-export", solve=False)
    _add_surface_impedance(scene)
    outfile = tmp_path / "sib_geometry"
    scene.add(
        gprMax.GeometryObjectsWrite(
            p1=(0.0, 0.0, 0.0), p2=(DOMAIN,) * 3, filename=str(outfile)
        )
    )
    gprMax.run(
        scenes=[scene],
        n=1,
        geometry_only=True,
        outputfile=tmp_path / "export_run",
        hide_progress_bars=True,
        cpu_precision="double",
    )
    return outfile.with_suffix(".h5"), tmp_path / "sib_geometry_materials.json"


def _capture_grid(monkeypatch):
    captured = {}
    original = Model.build

    def build(self):
        original(self)
        captured["grid"] = self.G

    monkeypatch.setattr(Model, "build", build)
    return captured


def _database_entries(database):
    document = json.loads(database.read_text(encoding="utf-8"))
    return document["materials"]


def _entry_with_original_id(entries, original_id):
    matches = [
        entry
        for entry in entries.values()
        if entry.get("metadata", {}).get("original_id") == original_id
    ]
    assert len(matches) == 1, original_id
    return matches[0]


def test_database_serialises_surface_impedance_and_private_roles(tmp_path):
    _, database = _export(tmp_path)
    entries = _database_entries(database)

    marker = _entry_with_original_id(entries, "__impedance_volume__wall")
    model = marker["metadata"]["surface_impedance_model"]
    assert model["ID"] == "wall"
    assert model["D"] == pytest.approx(50.0)
    assert np.asarray(model["A"]).size == 0

    hold = _entry_with_original_id(entries, "__impedance_surface_hold__")
    void = _entry_with_original_id(entries, "__impedance_volume_void__")
    assert hold["metadata"]["impedance_private_role"] == "surface-hold"
    assert void["metadata"]["impedance_private_role"] == "volume-void"


def test_read_restores_model_marker_and_private_materials(tmp_path, monkeypatch):
    geofile, database = _export(tmp_path)
    scene = _scene("sib-read", solve=False)
    scene.add(
        gprMax.GeometryObjectsRead(
            p1=(0.0, 0.0, 0.0),
            geofile=str(geofile),
            material_database=database.stem,
        )
    )

    captured = _capture_grid(monkeypatch)
    gprMax.run(
        scenes=[scene],
        n=1,
        geometry_only=True,
        outputfile=tmp_path / "read_run",
        hide_progress_bars=True,
        cpu_precision="double",
    )
    grid = captured["grid"]

    assert set(grid.surface_impedance_models) == {"wall"}
    assert grid.surface_impedance_models["wall"].D == pytest.approx(50.0)
    assert grid.impedance_surfaces is not None
    assert grid.impedance_surfaces.model_ids == ("wall",)

    marker_numid = next(
        numid for numid, model_id in grid.impedance_marker_models.items() if model_id == "wall"
    )
    marker = grid.materials[marker_numid]
    assert marker.surface_impedance_id == "wall"
    assert np.count_nonzero(grid.solid == marker_numid) == 8 * 8 * 8

    sentinels = {
        material.impedance_role: material.numID
        for material in grid.materials
        if hasattr(material, "impedance_role")
    }
    assert set(sentinels) == {"surface-hold", "volume-void"}
    assert np.count_nonzero(grid.ID == marker_numid) == 0


def test_read_scene_solves_identically_to_directly_built_model(tmp_path, monkeypatch):
    geofile, database = _export(tmp_path)
    captured = _capture_grid(monkeypatch)

    direct = _scene("sib-direct", solve=True)
    _add_surface_impedance(direct)
    gprMax.run(
        scenes=[direct],
        n=1,
        outputfile=tmp_path / "direct",
        hide_progress_bars=True,
        cpu_precision="double",
    )

    imported = _scene("sib-import", solve=True)
    imported.add(
        gprMax.GeometryObjectsRead(
            p1=(0.0, 0.0, 0.0),
            geofile=str(geofile),
            material_database=database.stem,
        )
    )
    gprMax.run(
        scenes=[imported],
        n=1,
        outputfile=tmp_path / "imported",
        hide_progress_bars=True,
        cpu_precision="double",
    )

    with h5py.File(tmp_path / "direct.h5") as output:
        reference = np.stack([output[f"rxs/rx1/{field}"][:] for field in FIELDS])
    with h5py.File(tmp_path / "imported.h5") as output:
        actual = np.stack([output[f"rxs/rx1/{field}"][:] for field in FIELDS])
    assert np.linalg.norm(reference) > 0
    np.testing.assert_array_equal(actual, reference)
    assert captured["grid"].impedance_surfaces is not None


def test_conflicting_model_with_same_id_is_rejected(tmp_path):
    geofile, database = _export(tmp_path)
    scene = _scene("sib-conflict", solve=False)
    scene.add(gprMax.SurfaceImpedance(id="wall", resistance=100.0))
    scene.add(
        gprMax.GeometryObjectsRead(
            p1=(0.0, 0.0, 0.0),
            geofile=str(geofile),
            material_database=database.stem,
        )
    )

    with pytest.raises(ValueError, match="conflicts with the model already defined"):
        gprMax.run(
            scenes=[scene],
            n=1,
            geometry_only=True,
            outputfile=tmp_path / "conflict",
            hide_progress_bars=True,
            cpu_precision="double",
        )


def _export_sheet(tmp_path, axis):
    scene = _scene("exported plate", solve=False)
    scene.add(gprMax.SurfaceImpedance(id="foil", resistance=25))
    low = np.full(3, 0.010)
    high = np.full(3, 0.020)
    low[axis] = high[axis] = 0.016
    scene.add(gprMax.Plate(p1=tuple(low), p2=tuple(high), material_id="foil"))
    path = tmp_path / "foil"
    scene.add(gprMax.GeometryObjectsWrite(p1=(0.012,) * 3, p2=(0.022,) * 3, filename=str(path)))
    gprMax.run(
        scenes=[scene], geometry_only=True, outputfile=tmp_path / "export",
        cpu_precision="double", hide_progress_bars=True, log_level=40,
    )
    return path.with_suffix(".h5")


@pytest.mark.parametrize("axis", range(3))
def test_cropped_sheet_faces_keep_orientation_and_placement(tmp_path, monkeypatch, axis):
    path = _export_sheet(tmp_path, axis)
    with h5py.File(path) as geometry:
        assert geometry.attrs["ContainsSurfaceImpedance"] == 1
        faces = geometry["impedance_sheets"][:]
        assert faces.shape == (64, 5)
        assert np.all(faces[:, 0] == axis)
        assert np.all(faces[:, 1 + axis] == 4)
        assert not np.any(geometry["data"][:] == faces[0, 4])
    captured = _capture_grid(monkeypatch)
    imported = _scene("imported plate", solve=True)
    imported.add(
        gprMax.GeometryObjectsRead(p1=(0.011,) * 3, geofile=str(path), material_database="foil_materials")
    )
    direct = _scene("direct plate", solve=True)
    direct.add(gprMax.SurfaceImpedance(id="foil", resistance=25))
    low = np.full(3, 0.011)
    high = np.full(3, 0.019)
    low[axis] = high[axis] = 0.015
    direct.add(gprMax.Plate(p1=tuple(low), p2=tuple(high), material_id="foil"))
    results = []
    for name, scene in (("direct", direct), ("imported", imported)):
        gprMax.run(
            scenes=[scene], outputfile=tmp_path / name, cpu_precision="double",
            hide_progress_bars=True, log_level=40,
        )
        grid = captured["grid"]
        assert grid.surface_impedance_models["foil"].D == 25
        assert len(grid.impedance_sheets) == 64
        split = grid.impedance_surfaces.split
        with h5py.File(tmp_path / f"{name}.h5") as output:
            fields = np.stack([output[f"rxs/rx1/{field}"][:] for field in FIELDS])
        assert np.any(fields)
        results.append((grid.impedance_sheets, split.extra_e, split.extra_h, fields))
    assert results[0][0] == results[1][0]
    for reference, actual in zip(results[0][1:], results[1][1:]):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("source,destination,layers", [("TM", "TE", 2), ("TE", "TM", 1)])
def test_imported_sheet_covers_all_invariant_layers(tmp_path, monkeypatch, source, destination, layers):
    def reduced(mode):
        scene = gprMax.Scene()
        scene.add(gprMax.DomainMode(mode=mode))
        scene.add(gprMax.Domain(p1=(DOMAIN, DOMAIN, np.inf)))
        scene.add(gprMax.Discretisation(p1=(DL,) * 3))
        scene.add(gprMax.PMLThickness(thickness=0))
        scene.add(gprMax.TimeWindow(iterations=8))
        scene.add(gprMax.OMPThreads(1))
        return scene

    path = tmp_path / "foil2d"
    scene = reduced(source)
    scene.add(gprMax.SurfaceImpedance(id="foil", resistance=25))
    scene.add(gprMax.Plate(p1=(0.016, 0.010, 0), p2=(0.016, 0.020, np.inf), material_id="foil"))
    scene.add(gprMax.GeometryObjectsWrite(p1=(0, 0, 0), p2=(DOMAIN, DOMAIN, np.inf), filename=str(path)))
    options = dict(geometry_only=True, cpu_precision="double", hide_progress_bars=True, log_level=40)
    gprMax.run(scenes=[scene], outputfile=tmp_path / "export2d", **options)
    imported = reduced(destination)
    imported.add(
        gprMax.GeometryObjectsRead(
            p1=(0, 0, 0), geofile=str(path.with_suffix(".h5")), material_database="foil2d_materials"
        )
    )
    captured = _capture_grid(monkeypatch)
    gprMax.run(scenes=[imported], outputfile=tmp_path / "import2d", **options)
    grid = captured["grid"]
    assert grid.impedance_sheets == {
        (0, 16, j, k): "foil" for j in range(10, 20) for k in range(layers)
    }
    assert grid.impedance_surfaces.split.extra_e.size > 0


@pytest.mark.parametrize(
    "column,invalid,message",
    [(0, 4, "face coordinate"), (2, 10, "face coordinate"), (4, -1, "material index")],
)
def test_read_rejects_invalid_sheet_face(tmp_path, column, invalid, message):
    path = _export_sheet(tmp_path, 0)
    with h5py.File(path, "r+") as file:
        file["impedance_sheets"][0, column] = invalid
    imported = _scene("invalid plate", solve=False)
    imported.add(
        gprMax.GeometryObjectsRead(p1=(0.011,) * 3, geofile=str(path), material_database="foil_materials")
    )
    with pytest.raises(ValueError, match=message):
        gprMax.run(scenes=[imported], outputfile=tmp_path / "invalid", geometry_only=True, log_level=40)


def test_sheet_import_clips_transverse_faces_at_destination(tmp_path, monkeypatch):
    path = _export_sheet(tmp_path, 0)
    scene = _scene("clipped plate", solve=False)
    # Drop two rows at the lower y wall and four at the upper z wall.
    scene.add(
        gprMax.GeometryObjectsRead(
            p1=(0.011, -0.002, 0.028), geofile=str(path), material_database="foil_materials"
        )
    )
    captured = _capture_grid(monkeypatch)
    gprMax.run(
        scenes=[scene], outputfile=tmp_path / "clip", geometry_only=True,
        cpu_precision="double", hide_progress_bars=True, log_level=40,
    )
    assert captured["grid"].impedance_sheets == {
        (0, 15, j, k): "foil" for j in range(6) for k in range(28, 32)
    }
