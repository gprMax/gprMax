"""CST discrete face port dimensions, polarity, fitted sheets and explicit volume conversion."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.standalone import _objects
from gprMax.toolboxes.cst import __main__ as cli
from gprMax.toolboxes.cst import build_scene, read_project
from gprMax.toolboxes.cst.project import Project, Solid
from gprMax.toolboxes.cst.terminals import Terminal, feed_report, volume_feeds
from tests.toolboxes.test_cst import _project

HISTORY = Path(__file__).resolve().parents[2] / "testing/other_codes/cst/dgtd/dipole_face.txt"
TAG = "cst_gap_1"


def _dipole(width=0.002, face_axis=0):
    port = Terminal((0, 0, -0.002), (0, 0, 0.002), 50, face_axis=face_axis, face_width=width)
    return Project({}, (2e9, 3e9), discrete={1: port})


@pytest.mark.parametrize("axis,side,normal", list(permutations(range(3))))
@pytest.mark.parametrize("reverse", [False, True])
def test_face_geometry_preserves_polarity_and_picked_width(axis, side, normal, reverse):
    start = (0.003, -0.005, 0.007)
    end = tuple(start + 0.004 * np.eye(3)[axis])
    if reverse:
        start, end = end, start
    port = Terminal(start, end, 50, face_axis=side, face_width=0.002)
    project = Project({}, (2e9, 3e9), discrete={1: port})
    feed = volume_feeds(project, face_thicknesses={1: 0.00025})[TAG]
    assert (feed.start, feed.end) == (start, end)
    assert (feed.axis, feed.face_axis) == (axis, side)
    assert (feed.width, feed.thickness) == (0.002, 0.00025)
    assert feed.radius is None and not feed.automatic
    lo, hi = feed.bounds
    np.testing.assert_allclose((hi - lo)[[axis, side, normal]], [0.004, 0.002, 0.00025])
    np.testing.assert_allclose(lo + hi, np.add(start, end))


@pytest.mark.parametrize("width", [0.001, 0.003])
def test_face_default_is_a_sheet(width):
    project = _dipole(width)
    info = feed_report(project)[TAG]
    assert info["shape"] == "sheet" and info["normal_axis"] == 1
    assert info["width"] == width and info["thickness"] is None
    assert info["nominal_area_m2"] is info["mesh_area_m2"] is None
    assert info["sheet_area_m2"] == pytest.approx(0.004 * width)
    lo, hi = volume_feeds(project)[TAG].bounds
    np.testing.assert_allclose(hi - lo, [width, 0, 0.004])


@pytest.mark.parametrize("key", ["feed_widths", "feed_radii"])
def test_face_width_and_radius_overrides_are_ambiguous(key):
    with pytest.raises(ValueError, match="face port"):
        volume_feeds(_dipole(), **{key: {1: 0.001}})


@pytest.mark.parametrize("value", [0, -0.001, np.inf, np.nan])
def test_invalid_face_thickness(value):
    with pytest.raises(ValueError, match="positive finite"):
        volume_feeds(_dipole(), face_thicknesses={1: value})


@pytest.mark.parametrize("number", [2, 3])
def test_thickness_requires_a_face_port(number):
    project = _dipole()
    project.discrete[2] = Terminal((0.01, 0, -0.002), (0.01, 0, 0.002), 50)
    with pytest.raises(ValueError, match="face port"):
        volume_feeds(project, face_thicknesses={number: 0.00025})


def test_picked_edge_must_be_perpendicular_to_the_terminal():
    with pytest.raises(ValueError, match="perpendicular"):
        volume_feeds(_dipole(face_axis=2))


def test_pec_contact_limits_requested_extrusion_and_picked_width():
    project = _dipole()
    # The nearer y edge is 0.1 mm from the face centre, allowing 0.2 mm in total.
    arm = Solid("arm", "PEC", (-0.001, -0.0001, 0.002), (0.001, 0.0003, 0.025))
    project.solids[arm.name] = arm
    info = feed_report(project)[TAG]
    assert info["width"] == 0.002 and info["thickness"] is None
    with pytest.raises(ValueError, match="thickness.*contact"):
        volume_feeds(project, face_thicknesses={1: 0.00025})
    project.discrete[1] = _dipole(0.0021).discrete[1]
    with pytest.raises(ValueError, match="width.*contact"):
        volume_feeds(project)


def test_adjacent_line_uses_rectangular_clearance_and_rejects_overlap():
    project = _dipole()
    project.loads = [Terminal((0, 0.0005, -0.002), (0, 0.0005, 0.002), 100)]
    # The face is 2 mm wide in x, but occupies only 0.2 mm in y.
    feeds = volume_feeds(project, face_thicknesses={1: 0.0002})
    shunt = feeds["cst_load_gap_1"]
    assert shunt.radius == pytest.approx(0.0001)
    assert shunt.start[1] - shunt.support > feeds[TAG].bounds[1][1]
    with pytest.raises(ValueError, match="overlaps"):
        volume_feeds(project, face_thicknesses={1: 0.0002}, load_widths={1: 0.0009})


@pytest.mark.parametrize("reverse", [False, True])
def test_dipole_face_scene(tmp_path, reverse):
    history = HISTORY.read_text()
    if reverse:
        history = history.replace('.InvertDirection "False"', '.InvertDirection "True"')
    model = read_project(_project(tmp_path, history))
    with pytest.warns(UserWarning, match="fitted zero-thickness sheets"):
        sheet = build_scene(model)
    spec = sheet.dgtd_domain.make_spec()
    half_sheet = np.array([0.88561382775, 0., 2]) * 1e-3
    np.testing.assert_allclose(spec.terminal_sheets[TAG], [-half_sheet, half_sheet])
    assert spec.terminal_sheets[TAG] in spec.solid_cad["planes"]
    assert TAG not in spec.materials and not spec.terminal_columns
    (line,) = (o for o in _objects(sheet) if isinstance(o, g.TransmissionLine))
    assert (line.gap, line.polarisation, line.resistance) == (TAG, "z", 50)
    (pulse,) = (o for o in _objects(sheet) if isinstance(o, g.Waveform))
    assert pulse.kwargs["amp"] == (-1 if reverse else 1)
    with pytest.warns(UserWarning, match="face ports.*thickness"):
        scene = build_scene(model, face_thicknesses={1: 0.00025})
    objects = list(_objects(scene))
    (line,) = (obj for obj in objects if isinstance(obj, g.TransmissionLine))
    assert (line.gap, line.polarisation, line.resistance) == (TAG, "z", 50)
    (pulse,) = (obj for obj in objects if isinstance(obj, g.Waveform))
    assert pulse.kwargs["amp"] == (-1 if reverse else 1)
    (box,) = (p for kind, p in scene.dgtd_domain.solids if kind == "Box" and p.get("tag") == TAG)
    assert box["material_id"] == "free_space"
    half = np.array([0.88561382775, 0.125, 2]) * 1e-3
    np.testing.assert_allclose(box["p1"], -half)
    np.testing.assert_allclose(box["p2"], half)


def test_cli_face_thickness_in_millimetres(tmp_path, capsys, monkeypatch):
    source = _project(tmp_path, HISTORY.read_text())
    cli.main([str(source), "--inspect"])
    sheet = json.loads(capsys.readouterr().out)["volume_feeds"][TAG]
    assert sheet["shape"] == "sheet" and sheet["thickness"] is None
    option = ["--face-thickness-mm", "1", "0.25"]
    cli.main([str(source), "--inspect", *option])
    report = json.loads(capsys.readouterr().out)["volume_feeds"][TAG]
    assert report["shape"] == "rectangle" and not report["automatic"]
    assert (report["axis"], report["face_axis"], report["normal_axis"]) == (2, 0, 1)
    assert report["width"] == pytest.approx(0.0017712276555)
    assert report["thickness"] == pytest.approx(0.00025)
    assert report["nominal_area_m2"] == pytest.approx(0.0017712276555 * 0.00025)

    received = {}

    def run(project, output, **options):
        received.update(options["face_thicknesses"])
        return output

    monkeypatch.setattr(cli, "run_project", run)
    cli.main([str(source), "--output", str(tmp_path / "solved.cst"), *option])
    assert received == {1: report["thickness"]}


def test_sheet_and_line_keep_distinct_support():
    project = _dipole()
    project.loads = [Terminal((0, 0.0005, -0.002), (0, 0.0005, 0.002), 100)]
    feeds = volume_feeds(project)
    assert feeds["cst_load_gap_1"].radius == pytest.approx(0.000125)
    with pytest.raises(ValueError, match="overlaps"):
        volume_feeds(project, load_widths={1: 0.0011})
    project.discrete[2] = project.discrete[1]
    with pytest.raises(ValueError, match="overlaps"):
        volume_feeds(project)
