"""CST discrete face port dimensions, polarity and fitted sheets."""

import json
from itertools import permutations

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.standalone import _objects
from gprMax.toolboxes.cst import __main__ as cli
from gprMax.toolboxes.cst import build_scene, read_project
from gprMax.toolboxes.cst.project import Project, Solid
from gprMax.toolboxes.cst.terminals import Terminal, feed_report, resolve_feeds
from tests.toolboxes.test_cst import FACE_HISTORY, _project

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
    feed = resolve_feeds(project)[TAG]
    assert (feed.start, feed.end) == (start, end)
    assert (feed.axis, feed.face_axis) == (axis, side)
    assert feed.width == 0.002
    assert feed.radius is None and feed.sheet
    lo, hi = feed.bounds
    np.testing.assert_allclose((hi - lo)[[axis, side, normal]], [0.004, 0.002, 0])
    np.testing.assert_allclose(lo + hi, np.add(start, end))


@pytest.mark.parametrize("width", [0.001, 0.003])
def test_face_default_is_a_sheet(width):
    project = _dipole(width)
    info = feed_report(project)[TAG]
    assert info["shape"] == "sheet" and info["normal_axis"] == 1
    assert info["width"] == width
    assert info["sheet_area_m2"] == pytest.approx(0.004 * width)
    lo, hi = resolve_feeds(project)[TAG].bounds
    np.testing.assert_allclose(hi - lo, [width, 0, 0.004])


def test_picked_edge_must_be_perpendicular_to_the_terminal():
    with pytest.raises(ValueError, match="perpendicular"):
        resolve_feeds(_dipole(face_axis=2))


def test_pec_contact_limits_picked_width():
    project = _dipole()
    # A narrow contact in y still supports the full sheet width in x.
    arm = Solid("arm", "PEC", (-0.001, -0.0001, 0.002), (0.001, 0.0003, 0.025))
    project.solids[arm.name] = arm
    assert feed_report(project)[TAG]["width"] == 0.002
    project.discrete[1] = _dipole(0.0021).discrete[1]
    with pytest.raises(ValueError, match="width.*contact"):
        resolve_feeds(project)


@pytest.mark.parametrize("reverse", [False, True])
def test_dipole_face_scene(tmp_path, reverse):
    history = FACE_HISTORY
    if reverse:
        history = history.replace('.InvertDirection "False"', '.InvertDirection "True"')
    model = read_project(_project(tmp_path, history))
    with pytest.warns(UserWarning, match="fitted zero-thickness sheets"):
        sheet = build_scene(model)
    spec = sheet.dgtd_domain.make_spec()
    half_sheet = np.array([0.75, 0.0, 2]) * 1e-3
    np.testing.assert_allclose(spec.terminal_sheets[TAG], [-half_sheet, half_sheet])
    assert {kind for kind, _ in spec.solid_cad["solids"]} == {"CADGeometry"}
    (plane,) = spec.solid_cad["planes"]
    np.testing.assert_allclose(np.asarray(plane) * spec.length_scale, spec.terminal_sheets[TAG])
    assert TAG not in spec.materials and not spec.terminal_columns
    (line,) = (o for o in _objects(sheet) if isinstance(o, g.TransmissionLine))
    assert (line.gap, line.polarisation, line.resistance) == (TAG, "z", 50)
    (pulse,) = (o for o in _objects(sheet) if isinstance(o, g.Waveform))
    assert pulse.kwargs["amp"] == (-1 if reverse else 1)


def test_cli_face_uses_picked_sheet(tmp_path, capsys):
    source = _project(tmp_path, FACE_HISTORY)
    cli.main([str(source), "--inspect"])
    sheet = json.loads(capsys.readouterr().out)["feeds"][TAG]
    assert sheet["shape"] == "sheet" and "thickness" not in sheet
    assert (sheet["axis"], sheet["face_axis"], sheet["normal_axis"]) == (2, 0, 1)
    assert sheet["width"] == pytest.approx(0.0015)


def test_sheet_and_line_keep_distinct_support():
    project = _dipole()
    project.loads = [Terminal((0, 0.0005, -0.002), (0, 0.0005, 0.002), 100)]
    feeds = resolve_feeds(project)
    assert feeds["cst_load_gap_1"].radius == pytest.approx(0.000125)
    project.discrete[2] = project.discrete[1]
    with pytest.raises(ValueError, match="overlaps"):
        resolve_feeds(project)
