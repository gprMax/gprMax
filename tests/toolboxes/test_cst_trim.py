"""Curve topology and coordinates measured with CST TrimCurves and Pick."""

import math

import pytest

from testing.other_codes.cst.geometry.cases import trimmed_pad
from tests.toolboxes._cst_models import curve, model

pytest.importorskip("OCP")


RECT = curve("Rectangle", ".Xrange -2,6\n.Yrange 1,7")
CUTTER = curve("Line", ".X1 1\n.Y1 -9\n.X2 1\n.Y2 12", "cutter")


def trim(first="", second="", name="cutter"):
    return f"""
With TrimCurves
 .Reset
 .Curve "sketch"
 .CurveItem1 "profile"
 .CurveItem2 "{name}"
 .DeleteEdges1 "{first}"
 .DeleteEdges2 "{second}"
 .Trim
End With
"""


def check_picks(profile, expected):
    code = profile
    for i, (item, kind, index, _) in enumerate(expected):
        code += f'Pick.NextPickToDatabase {i}\nPick.PickCurve{kind}pointFromId "sketch:{item}",{index}\n'
    params = model(code).parameters
    for i, (_, _, _, point) in enumerate(expected):
        assert [params[f"{axis}p({i})"] for axis in "xyz"] == pytest.approx((*point, 0), abs=2e-7)


def test_split_and_delete_retains_sparse_ids():
    code = RECT + CUTTER + trim("1", "1")
    check_picks(
        code,
        [
            ("profile", "Mid", 5, (3.5, 1)),
            ("profile", "Mid", 6, (-0.5, 7)),
            ("profile", "End", 1, (-2, 1)),
            ("profile", "End", 5, (1, 1)),
            ("cutter", "Mid", 2, (1, 9.5)),
            ("cutter", "Mid", 3, (1, 4)),
            ("cutter", "End", 4, (1, 1)),
        ],
    )
    for item in ("profile", "cutter"):
        with pytest.raises(ValueError, match="Unknown CST curve edge 1"):
            model(code + f'Pick.PickCurveMidpointFromId "sketch:{item}",1')


def test_repeated_trim_on_closed_profile():
    cut2 = curve("Line", ".X1 -7\n.Y1 4\n.X2 9\n.Y2 4", "cut2")
    code = RECT + CUTTER + trim() + cut2 + trim(name="cut2")
    check_picks(
        code,
        [
            ("profile", "Mid", 1, (-0.5, 1)),
            ("profile", "Mid", 2, (6, 2.5)),
            ("profile", "Mid", 7, (-2, 2.5)),
            ("profile", "Mid", 8, (6, 5.5)),
            ("profile", "End", 7, (-2, 4)),
            ("profile", "End", 8, (6, 4)),
        ],
    )


def test_circle_seam_is_not_an_extra_cut():
    circle = curve("Circle", '.Xcenter "0"\n.Ycenter "0"\n.Radius "5"')
    check_picks(
        circle + CUTTER + trim(),
        [
            ("profile", "Mid", 1, (-5, 0)),
            ("profile", "Mid", 2, (5, 0)),
            ("profile", "End", 1, (1, math.sqrt(24))),
            ("profile", "End", 2, (1, -math.sqrt(24))),
            ("cutter", "Mid", 3, (1, 0)),
        ],
    )


def test_spline_trim_uses_whole_spans_and_arclength_midpoints():
    spline = curve("Spline", ".Point -4,0\n.LineTo -1,1\n.LineTo 3,2\n.LineTo 4,-1")
    cutter = curve("Line", ".X1 0\n.Y1 -7\n.X2 0\n.Y2 8", "cutter")
    check_picks(
        spline + cutter + trim(),
        [
            ("profile", "Mid", 1, (-2.0077886558, 0.64332849142)),
            ("profile", "Mid", 2, (2.58972264705, 1.24661761799)),
            ("profile", "End", 3, (0, 1.23606797738)),
        ],
    )


def test_extrude_trimmed_cap_then_insert_in_tilted_frame():
    project = model(trimmed_pad())
    pad = project.solids["part:pad"]
    pin = project.solids["part:pin"]
    area = 25 * (math.pi - math.acos(0.2)) + math.sqrt(24) - math.pi
    assert pad.material == "A"
    assert pin.material == "PEC"
    assert pad.volume * 1e9 == pytest.approx(1.2 * area)
    assert pin.volume * 1e9 == pytest.approx(3 * math.pi)
    assert project.material_at((0.002 - 0.001 * math.sqrt(3), -0.004, 0.0004)) == "PEC"


@pytest.mark.parametrize(
    "command",
    [
        trim().replace(".Trim\n", ""),
        trim(name="profile"),
        trim(name="missing"),
    ],
)
def test_invalid_trim_is_reported(command):
    with pytest.raises(ValueError, match="TrimCurves requires"):
        model(RECT + CUTTER + command)
