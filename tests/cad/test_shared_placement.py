"""Compare analytic coordinates, CLI output, FDTD field IDs and the DGTD mesh."""

import json
from importlib.util import find_spec
from pathlib import Path

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax import cad

pytest.importorskip("OCP")

LO = (0.005, 0.006, 0.007)
HI = (0.009, 0.008, 0.010)
MARKERS = {"port1": (0.007, 0.005, 0.008), "rx1": (0.004, 0.007, 0.012)}


@pytest.fixture
def step(tmp_path):
    a = cad.Assembly()
    a.add(cad.Box((0.002, 0.003, 0.004), (0.005, 0.007, 0.006)), name="feed")
    a.add_marker("port1", (0.002, 0.004, 0.007), (0.004, 0.006, 0.007))
    a.add_marker("rx1", (0.007, 0.008, 0.005))
    return a.write_step(tmp_path / "example.step")


@pytest.fixture
def placed(step):
    # R_x R_z (x,y,z) = (-y,-z,x), followed by a global translation.
    model = cad.read_step(step, {"feed": "pec", "port1": None, "rx1": None})
    return model.rotate(angles=(90, 0, 90), order="zxy").translate((0.012, 0.012, 0.005))


def test_cli_uses_same_lattice_and_markers(placed, step, capsys):
    from gprMax.cad.voxelization import load_markers
    from gprMax.cad.voxelization.cli import main

    assert main(["inspect", str(step)]) == 0
    output = capsys.readouterr().out
    assert "feed: solid; lower=(0.002, 0.003, 0.004) m; size=(0.003, 0.004, 0.002) m" in output
    assert "port1: curve" in output and "rx1: point" in output
    assert "np.float" not in output
    csv = step.with_suffix(".csv")
    assert main(["prepare", str(step), str(csv)]) == 0 and csv.exists()
    assert (
        main(
            [
                "voxelize",
                str(step),
                "--resolution",
                "0.001",
                "--rotate",
                "90",
                "0",
                "90",
                "--rotate-order",
                "zxy",
                "--translate",
                "0.012",
                "0.012",
                "0.005",
                "--pad-cells",
                "0",
            ]
        )
        == 0
    )
    path = step.parent / "example_voxels"
    result = placed.voxelize(0.001)
    np.testing.assert_allclose(placed["feed"].bounds, [LO, HI], atol=1e-12)
    assert result.data.shape == (4, 2, 3) and (result.data == 0).all()
    assert result.materials == ("pec",)
    with h5py.File(path / "geometry.h5") as f:
        np.testing.assert_allclose(f.attrs["origin_xyz"], LO, atol=1e-12)
        np.testing.assert_array_equal(f["data"], result.data)
    markers = load_markers(path / "markers.json")
    assert markers["port1"].geometry == "line" and markers["rx1"].geometry == "point"
    assert markers["port1"].length == pytest.approx(np.sqrt(8) * 0.001)
    for name, xyz in MARKERS.items():
        np.testing.assert_allclose(result.markers[name], xyz, atol=1e-12)
        np.testing.assert_allclose(markers[name].cad_position, xyz, atol=1e-12)
        np.testing.assert_allclose(markers[name].model_position(result.origin), xyz, atol=1e-12)


def _fdtd(directory, obj, origin=None):
    scene = g.Scene()
    size = (0.020,) * 3
    domain = g.Domain(size) if origin is None else g.Domain(origin, tuple(np.add(origin, size)))
    for item in (
        g.Discretisation(p1=(0.001,) * 3),
        domain,
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=2),
        obj,
    ):
        scene.add(item)
    scene.add(g.GeometryObjectsWrite(p1=domain.p1, p2=domain.p2, filename=str(directory)))
    g.run(scenes=[scene], n=1, geometry_only=True, outputfile=directory, hide_progress_bars=True, log_level=40)
    with h5py.File(directory.with_suffix(".h5")) as f:
        return {k: f[k][:] for k in ("data", "ID", "rigidE", "rigidH")}


@pytest.mark.parametrize("sheet", [False, True])
def test_direct_fdtd_matches_native_yee_edges(tmp_path, placed, step, sheet):
    step.rename(tmp_path / "moved.step")
    if sheet:
        model = placed["feed"].extremal_face("z-")
        native = g.Plate(p1=LO, p2=(*HI[:2], LO[2]), material_id="pec")
    else:
        model = placed
        native = g.Box(p1=LO, p2=HI, material_id="pec")
    actual = _fdtd(tmp_path / "cad", model)
    expected = _fdtd(tmp_path / "native", native)
    for key, array in expected.items():
        np.testing.assert_array_equal(actual[key], array, err_msg=key)


@pytest.mark.skipif(not find_spec("gmsh"), reason="Requires the dgtd extra")
def test_dgtd_builds_same_placed_brep_and_keeps_markers(tmp_path, placed, step):
    from gprMax.dgtd.operator import read_mesh

    domain = g.DGTDDomain((0, 0, 0), (0.020,) * 3)
    domain.add(placed, cache_dir=tmp_path)
    # Modifying the source after placement must not change what the mesh worker sees.
    step.rename(tmp_path / "moved.step")
    placed.add(cad.Box((0.1, 0.1, 0.1), (0.2, 0.2, 0.2)), name="later")
    domain.add(g.DGTDMesh(preset=None, geometry_order=1))
    mesh = read_mesh(domain.make_spec())
    report = json.loads(str(mesh["step_assembly"]))
    assert report["min_det_jac"] > 0
    parts = {row["name"]: row for row in report["parts"]}
    assert set(parts) == {"feed", "port1", "rx1"}
    np.testing.assert_allclose(parts["feed"]["bounds_m"], [LO, HI], atol=1e-12)
    for name, xyz in MARKERS.items():
        np.testing.assert_allclose(report["markers"][name]["position_m"], xyz, atol=1e-12)
    # Check actual mesh nodes as well as the diagnostic manifest.
    coords = np.asarray(mesh["vertices"])
    assert all(np.any(np.linalg.norm(coords - np.asarray(p), axis=1) < 1e-10) for p in (LO, HI))


@pytest.mark.parametrize("sheet", [False, True])
def test_translated_step_hits_the_same_yee_cells(tmp_path, placed, sheet):
    shift = (-0.0105, -0.01625, -0.011)
    original = placed["feed"].extremal_face("z-") if sheet else placed
    reference = _fdtd(tmp_path / "base", original)
    translated = _fdtd(tmp_path / "translated", original.translate(shift), origin=shift)
    for key, values in reference.items():
        np.testing.assert_array_equal(translated[key], values, err_msg=key)


@pytest.mark.skipif(not find_spec("gmsh"), reason="Requires the dgtd extra")
@pytest.mark.parametrize("mixed", [False, True])
def test_scene_can_pass_an_assembly_directly_to_dgtd(tmp_path, placed, mixed):
    shift = np.array([-0.0105, -0.01625, -0.011])
    scene = g.Scene()
    scene.add(g.DGTDDomain(tuple(shift), tuple(shift + 0.02), mesh=g.DGTDMesh(max_frequency=2e9, geometry_order=1)))
    scene.add(g.TimeWindow(iterations=2))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(placed.translate(shift))
    if mixed:
        scene.add(g.Box(p1=tuple(shift + 0.013), p2=tuple(shift + 0.015), material_id="pec"))
    path = tmp_path / "model"
    g.run(scenes=[scene], n=1, geometry_only=True, outputfile=path, hide_progress_bars=True, log_level=40)
    assert path.with_suffix(".dgtd.msh").stat().st_size
    if not mixed:
        report = json.loads(path.with_suffix(".dgtd.step.json").read_text())
        for name, point in MARKERS.items():
            np.testing.assert_allclose(report["markers"][name]["position_m"], shift + point, atol=1e-12)
    # A later solve of the same declaration should still see the original objects.
    assert len(scene.geometry_objects) == 1 + mixed
    assert scene.dgtd_domain.geometry is None


def test_hdf5_recovers_the_stored_world_position(tmp_path, placed):
    origin = (-0.0105, -0.01625, -0.011)
    directory = tmp_path / "source"
    expected = _fdtd(directory, placed.translate(origin), origin)
    cached = g.GeometryObjectsRead(geofile=directory.with_suffix(".h5"), material_database="source_materials")
    actual = _fdtd(tmp_path / "restored", cached, origin)
    for key, values in expected.items():
        np.testing.assert_array_equal(actual[key], values, err_msg=key)

    with h5py.File(directory.with_suffix(".h5"), "a") as f:
        del f.attrs["origin_xyz"]
    with pytest.raises(ValueError, match="origin_xyz"):
        _fdtd(tmp_path / "unknown", cached, origin)


def test_subgrid_cad_uses_parent_coordinates(tmp_path):
    def run(path, offset):
        def p(*indices):
            return tuple(offset + 0.001 * np.array(indices))

        scene = g.Scene()
        scene.add(g.Domain(tuple(offset), p(90, 90, 90)))
        scene.add(g.Discretisation((0.003,) * 3))
        scene.add(g.OMPThreads(n=1))
        scene.add(g.PMLThickness(thickness=0))
        scene.add(g.TimeWindow(iterations=12))
        fine = g.SubGridHSG(p1=p(30, 30, 30), p2=p(60, 60, 60), ratio=3, id="fine")
        fine.add(g.Waveform(wave_type="ricker", amp=1, freq=6e9, id="wave"))
        fine.add(cad.Box(p(39, 39, 39), p(42, 42, 42), material_id="pec"))
        fine.add(g.HertzianDipole(p1=p(45, 45, 45), polarisation="z", waveform_id="wave"))
        fine.add(g.Rx(p1=p(47, 45, 45)))
        scene.add(fine)
        g.run(
            scenes=[scene],
            n=1,
            subgrid=True,
            autotranslate=True,
            outputfile=path,
            hide_progress_bars=True,
            log_level=40,
        )
        with h5py.File(path.with_suffix(".h5")) as f:
            fine = f["subgrids/fine"]
            rx = fine["rxs/rx1"]
            np.testing.assert_allclose(rx.attrs["Position"], p(47, 45, 45), atol=1e-10)
            np.testing.assert_allclose(fine["srcs/src1"].attrs["Position"], p(45, 45, 45), atol=1e-10)
            np.testing.assert_allclose(
                fine.attrs["origin_xyz"] + rx.attrs["GridPosition"] * 0.001, p(47, 45, 45), atol=1e-10
            )
            return rx["Ez"][:]

    expected = run(tmp_path / "base", np.zeros(3))
    assert np.any(expected)
    np.testing.assert_array_equal(run(tmp_path / "shifted", np.array([-0.0425, -0.048, -0.055])), expected)


def test_tilted_patch_feed_matches_step_conversion(tmp_path):
    """A curved feed can straddle a cell centre after an in-plane rotation."""
    from gprMax.cad.voxelization import ConversionConfig, convert_step, load_markers

    directory = Path(__file__).resolve().parents[2] / "examples/cad/patch_antenna"
    step = directory / "PROBE_FED.stp"
    csv = directory / "materials.csv"
    spacing = 70e-6
    angle = 37
    config = ConversionConfig(voxel_size=(spacing,) * 3, rotate_deg=(0, 0, angle))
    stored = convert_step(step, csv, tmp_path, config)
    model = cad.read_step(step, csv).rotate("z", angle)
    direct = model.voxelize(spacing, origin=stored.origin, shape=stored.shape)
    markers = load_markers(stored.markers_file)
    np.testing.assert_allclose(direct.markers["port1"], markers["port1"].cad_position, atol=1e-12)
    mapping = json.loads(stored.manifest_file.read_text(encoding="utf-8"))
    # File indices follow the STEP traversal. The direct grid follows paint order.
    names = {row["material_id"]: row["material_name"] for row in mapping["included_components"]}
    indices = [direct.materials.index(names[i]) for i in range(len(names))]
    lookup = np.array([*indices, -1], dtype=np.int32)
    with h5py.File(stored.geometry_file) as f:
        for start in range(0, stored.shape[0], 32):
            slab = slice(start, start + 32)
            np.testing.assert_array_equal(direct.data[slab], lookup[f["data"][slab]])
