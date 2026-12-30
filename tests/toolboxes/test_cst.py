"""Portable CST history, signal database, field-map and pattern checks."""

import gzip
import json
import sqlite3
import struct
import zlib

import h5py
import numpy as np
import pytest

from gprMax.dgtd.volume_dft import DGTDVolumeDFT
from gprMax.toolboxes.cst import build_scene, publish, read_project
from gprMax.toolboxes.cst.archive import evaluate
from gprMax.toolboxes.cst.maps import Maps, far_maps, near_maps

HISTORY = """
ChangeSolverType "HF Time Domain"
Solver.FrequencyRange "0.8*f", "1.2*f"
With Background
 .Type "Normal"
End With
With Boundary
 .Xmin "expanded open"
 .Ymin "expanded open"
 .Zmin "expanded open"
 .Xmax "expanded open"
 .Ymax "expanded open"
 .Zmax "expanded open"
 .Xsymmetry "magnetic"
End With
With Solver
 .SetModeFreqFactor "0.5"
End With
With Material
 .Name "board"
 .Type "Normal"
 .Epsilon "4.4"
 .Kappa "0.001"
End With
With Brick
 .Name "block"
 .Component "patch"
 .Material "Vacuum"
 .Xrange "-width/2", "width/2"
 .Yrange "-4", "4"
 .Zrange "0", "1.6"
 .Create
End With
Solid.ChangeMaterial "patch:block", "board"
Solid.Rename "patch:block", "substrate"
Pick.PickFaceFromId "patch:substrate", "2"
With Extrude
 .Name "ground"
 .Component "patch"
 .Material "PEC"
 .Mode "Picks"
 .Height "0.1"
 .Create
End With
With Port
 .PortNumber "1"
 .Coordinates "Free"
 .Orientation "ymax"
 .NumberOfModes "1"
 .Xrange "-2", "2"
 .Yrange "4", "4"
 .Zrange "0", "2"
 .Create
End With
With Monitor
 .Name "pattern"
 .FieldType "Farfield"
 .Domain "Frequency"
 .Frequency "1.1*f"
 .Create
End With
"""


def _record(name, payload, method):
    raw = json.dumps(payload).encode("ascii")
    data = zlib.compress(raw)[2:-4] if method == 8 else raw
    header = struct.pack(
        "<2xHH5IHH", 0, method, 0, 0, zlib.crc32(raw), len(data), len(raw), len(name), 0
    )
    return b"DE\x03\x04" + header + name + data


def _project(tmp_path, commands=HISTORY):
    parameters = {"parameters": [{"name": "F", "value": 2.5}, {"name": "width", "value": 8}]}
    history = {
        "general": {"length": "mm", "frequency": {"unit": "GHz", "minimum": 1, "maximum": 4}},
        "history": [{"type": "vba", "code": commands.splitlines()}],
    }
    path = tmp_path / "source.cst"
    path.write_bytes(
        _record(b"Model/Parameters.json", parameters, 0)
        + _record(b"Model/3D/ModelHistory.json", history, 8)
        + b"DE\x01\x02"
    )
    return path


def test_history_to_scene(tmp_path):
    model = read_project(_project(tmp_path))
    assert model.band == (2e9, 3e9)
    assert model.mode_frequency == 2.5e9
    assert model.symmetry == dict(x="magnetic", y="none", z="none")
    assert model.materials["board"] == dict(er=4.4, mr=1, se=0.001, sm=0)
    assert model.solids["patch:substrate"].material == "board"
    np.testing.assert_allclose(model.solids["patch:ground"].lo, [-0.004, -0.004, -0.0001])
    assert model.ports[1].orientation == "ymax"
    np.testing.assert_allclose(model.ports[1].hi, [0.002, 0.004, 0.002])
    assert model.frequencies("farfield") == [2.75e9]
    assert not model.frequencies("efield", "hfield")
    from gprMax.dgtd.standalone import _objects

    def volumes():
        scene = build_scene(model, points=5, anchors=(2.1e9, 2.9e9))
        return [obj for obj in _objects(scene) if isinstance(obj, DGTDVolumeDFT)]

    assert volumes() == []
    model.monitors.update(e=("efield", 2.4e9), h=("hfield", 2.4e9), h2=("hfield", 2.5e9))
    assert volumes()[0].kwargs["frequencies"] == (2.4e9, 2.5e9)


def test_refuse_unknown_operations_and_corrupted_records(tmp_path):
    with pytest.raises(ValueError, match="Unsupported CST expression"):
        evaluate("__import__('os')", {})
    with pytest.raises(ValueError, match="Unsupported CST command"):
        read_project(_project(tmp_path, HISTORY + 'Solid.Subtract "foo", "bar"'))
    with pytest.raises(ValueError, match="Zero-thickness"):
        read_project(_project(tmp_path, HISTORY.replace('"1.6"', '"0"')))
    with pytest.raises(ValueError, match="usesubvolume"):
        read_project(
            _project(
                tmp_path, HISTORY.replace("With Monitor", 'With Monitor\n .UseSubvolume "True"')
            )
        )
    path = _project(tmp_path)
    path.write_bytes(path.read_bytes().replace(b'"value": 8', b'"value": 9'))
    with pytest.raises(ValueError, match="integrity"):
        read_project(path)


def _modes(path):
    with h5py.File(path, "w") as f:
        group = f.create_group("ports/1")
        group.attrs.update(normal_axis=1, CrossSectionFEMOrder=1)
        group["vertices"] = np.array([[0, 4, 0], [2, 4, 0], [0, 4, 2]]) * 1e-3
        group["triangles"] = [[0, 1, 2]]
        group["barycentric"] = np.eye(3)
        group["mode_indices"] = [1]
        group["frequencies"] = [2e9, 2.5e9, 3e9]
        data = np.arange(1, 4)[:, None, None, None] * np.array([1, 3, 5])
        for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            group[f"fields/{component}/values"] = data * (1 + 2j)


def _pixels(path, dtype):
    blob = path.read_bytes()
    start = blob.index(b"\x1f\x8b")
    assert len(blob) - start == struct.unpack("<I", blob[start - 4 : start])[0]
    return np.frombuffer(gzip.decompress(blob[start:]), dtype)


def test_publish_mode_grid_and_complex_signal(tmp_path):
    source = _project(tmp_path)
    initial = source.read_bytes()
    target = tmp_path / "copy.cst"
    modes, csv = tmp_path / "modes.h5", tmp_path / "curve.csv"
    _modes(modes)
    csv.write_text(
        "frequency_hz,source_port,source_mode,destination_port,destination_mode,"
        "S_real,S_imag,power_wave_valid,coefficient_valid\n"
        "3e9,1,1,1,1,0.5,0.25,1,1\n"
        "2e9,1,1,1,1,0.1,-0.3,1,1\n"
        "2.5e9,1,1,1,1,nan,nan,0,0\n"
    )
    with pytest.warns(UserWarning, match="invalid power-wave"):
        publish(source, target, modes=modes, scattering=[csv])
    assert source.read_bytes() == target.read_bytes() == initial
    result = tmp_path / "copy" / "Result"
    tree = (result / "Model.res").read_text()
    assert "size=i:25" in tree
    assert r"1D Results\gprMax\S1(1),1(1)" in tree
    assert r"2D/3D Results\gprMax\Modes\Port 1 Mode 1\2.5 GHz (reference)\Ex" in tree
    pixels = _pixels(result / "gprmax_000006.dat", "<c16").reshape(65, 65)
    assert pixels[0, -1] == 6 + 12j and pixels[-1, 0] == 10 + 20j
    assert pixels[16, 16] == 5 + 10j and pixels[-1, -1] == 0
    db = sqlite3.connect(result / "Storage.sdb")
    try:
        blob = db.execute("SELECT bData FROM SigData1").fetchone()[0]
    finally:
        db.close()
    assert struct.unpack("<3Q6d", blob) == (2, 8, 16, 2, 3, 0.1, -0.3, 0.5, 0.25)
    for existing in (target, source):
        with pytest.raises(FileExistsError):
            publish(source, existing, modes=modes)
    # A loose result folder without its .cst file can still hold valuable data.
    (tmp_path / "partial").mkdir()
    with pytest.raises(FileExistsError):
        publish(source, tmp_path / "partial.cst", modes=modes)


def test_requested_maps_and_full_sphere_order(tmp_path):
    model = read_project(_project(tmp_path))
    model.monitors["electric"] = ("efield", 2.5e9)
    maps = Maps(tmp_path)
    with h5py.File(tmp_path / "fields.h5", "w") as f:
        volume = f.create_group("volume_dft")
        volume["frequency_hz"] = [2.5e9]
        for axis in "xyz":
            volume[axis + "_m"] = [0, 0.001, 0.002]
        volume["valid"] = np.ones((3, 3, 3), bool)
        volume["E"] = np.ones((1, 3, 3, 3, 3), complex)
        volume["E"].attrs["units"] = "V s/m"
        near_maps(maps, model, f)
        assert len(maps.names) == 15
        assert not any(r"\H" in name for name in maps.names)
        group = f.create_group("ntff/box/frequency/radiation")
        group["frequencies"] = [2.75e9]
        pattern = group.create_group("far_field/pattern")
        pattern["theta"] = [0, 90, 180, 0, 90, 180]
        pattern["phi"] = [0, 0, 0, 180, 180, 180]
        pattern["radiated_power"] = [4.0]
        pattern["fields/Etheta"] = np.arange(6)[None, :] + 2j
        pattern["fields/Ephi"] = np.zeros((1, 6), complex)
        pattern["fields/directivity_dbi"] = np.arange(6)[None, :] - 3.0
        far_maps(maps, model, f)
    assert len(maps.names) == 18
    (path,) = tmp_path.glob("*.ffs")
    rows = np.loadtxt(path, skiprows=12)
    np.testing.assert_array_equal(rows[:, 0], np.repeat([0, 180, 360], 3))
    np.testing.assert_allclose(rows[:, 2], [0, 0.5, 1, 1.5, 2, 2.5, 0, 0.5, 1])
    np.testing.assert_allclose(rows[:, 3], 1.0)
