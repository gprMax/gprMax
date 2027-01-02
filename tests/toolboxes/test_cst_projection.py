"""CST Projection along surface normals and embedded sketch boundaries."""

import math

import numpy as np
import pytest

from testing.other_codes.cst.geometry.cases import imprinted_pad
from tests.toolboxes._cst_models import body, box, curve, model

pytest.importorskip("OCP")


SLAB = box(lo=(-5, -4, -3), hi=(5, 4, 3))
ROD = body("Cylinder", '.Axis "z"\n.OuterRadius 5\n.Zrange -9,8')
RECT = curve("Rectangle", ".Xrange -2,3\n.Yrange -1,2")
CIRCLE = curve("Circle", ".Xcenter 0.25\n.Ycenter -0.5\n.Radius 1.2")
LINE = curve("Line", ".X1 -2\n.Y1 -1\n.X2 3\n.Y2 2")
LONG = curve("Line", ".X1 -8\n.Y1 -2\n.X2 8\n.Y2 4")
SPLINE = curve("Spline", ".Point -3,2\n.LineTo 2,-3\n.LineTo 3,1")
AXIAL = 'WCS.ActivateWCS "local"\nWCS.MoveWCS "global",7,0,0\nWCS.RotateWCS "v",90\n'


def project(*, embed=False, delete=False, other=""):
    return f"""
With Projection
 .Reset
 .Name "sketch:profile"
 {other}
 .TargetSolid "part:body"
 .EmbedInTarget "{embed}"
 .DeleteCurve "{delete}"
 .Project
End With
WCS.ActivateWCS "global"
"""


def flat(curve, z=6, angle=0):
    return (
        SLAB
        + f"""
WCS.ActivateWCS "local"
WCS.MoveWCS "global",0,0,{z}
WCS.RotateWCS "u",{angle}
"""
        + curve
    )


def pick(code, kind, i, *, item="profile"):
    command = f'Pick.NextPickToDatabase 0\nPick.PickCurve{kind}pointFromId "sketch:{item}",{i}\n'
    params = model(code + command).parameters
    return np.array([params[a + "p(0)"] for a in "xyz"])


@pytest.mark.parametrize("z,plane", [(6, 3), (-6, -3)])
@pytest.mark.parametrize("angle", [0, 20])
@pytest.mark.parametrize("profile,sign,area", [(RECT, -1, 15), (CIRCLE, 1, math.pi * 1.2**2)])
def test_normal_projection_and_following_extrusion(z, plane, angle, profile, sign, area):
    code = (
        flat(profile, z, angle)
        + project()
        + body("ExtrudeCurve", '.Curve "sketch:profile"\n.Thickness 0.5', "pad", "A")
    )
    obj = model(code).solids["part:pad"]
    assert obj.volume * 1e9 == pytest.approx(area * 0.5 * math.cos(math.radians(angle)))
    assert np.array([obj.lo[2], obj.hi[2]]) * 1000 == pytest.approx(sorted([plane, plane + sign * 0.5]))


def test_clip_projected_line_and_retain_ids_of_rectangle():
    code = flat(LONG) + project()
    assert pick(code, "End", 1) == pytest.approx([-5, -0.875, 3])
    assert pick(code, "End", 2) == pytest.approx([5, 2.875, 3])
    assert pick(code, "Mid", 1) == pytest.approx([0, 1, 3])
    code = flat(RECT) + project()
    assert pick(code, "End", 1) == pytest.approx([3, 2, 3])
    assert pick(code, "Mid", 1) == pytest.approx([3, 0.5, 3])
    assert pick(code, "Mid", 2) == pytest.approx([0.5, -1, 3])


def test_multiple_projected_items():
    tail = curve("Line", ".X1 3\n.Y1 2\n.X2 0\n.Y2 3", "tail")
    code = flat(LINE + tail) + project(other='.AddName "sketch:tail"')
    assert pick(code, "End", 1) == pytest.approx([-2, -1, 3])
    assert pick(code, "Mid", 1, item="tail") == pytest.approx([1.5, 2.5, 3])


def test_inclined_spline_midpoint_uses_the_source_length():
    code = flat(SPLINE, angle=20) + project()
    assert pick(code, "Mid", 1) == pytest.approx([0.08737619936, -0.41012980523, 3], abs=1.0e-8)


def test_imprint_retains_original_sketch_when_requested():
    code = flat(RECT) + project(embed=True)
    assert pick(code, "End", 1) == pytest.approx([-2, -1, 6])
    shape = model(code).solids["part:body"]
    assert shape.volume * 1e9 == pytest.approx(480)
    assert shape.material == "PEC"
    code = flat(RECT) + project(embed=True, delete=True)
    with pytest.raises(ValueError, match="sketch:profile"):
        pick(code, "End", 1)


def test_picked_imprint_in_tilted_coordinates():
    p = model(imprinted_pad())
    pad = p.solids["part:pad"]
    assert pad.material == "Cu"
    assert pad.volume * 1e9 == pytest.approx(11.25)
    assert pad.cad().area * 1e6 == pytest.approx(54.1866901)
    assert p.solids["part:base"].volume * 1e9 == pytest.approx(360)
    assert p.material_at((0, 0, 0.00325)) == "Cu"
    assert p.material_at((0, 0, 0.00275)) == "B"


def test_cylinder_projection_does_not_split_at_the_cad_seam():
    code = ROD + AXIAL + LINE + project()
    assert pick(code, "End", 1) == pytest.approx([4.94974747, -0.70710678, 2])
    assert pick(code, "End", 2) == pytest.approx([4.80761974, 1.37360564, -3])
    assert pick(code, "Mid", 1) == pytest.approx([4.98729367, 0.35623285, -0.49999436], abs=2.0e-5)


def test_projection_rejects_unmatched_target_and_unsafe_deletion():
    with pytest.raises(ValueError, match="DeleteCurve"):
        model(flat(LINE) + project(delete=True))
    outside = curve("Line", ".X1 -7\n.Y1 -7\n.X2 -6\n.Y2 -6")
    with pytest.raises(ValueError, match="project onto"):
        model(flat(outside) + project())


@pytest.mark.parametrize("height,reverse,area", [(6, False, 15), (6, True, 65), (-6, False, 65), (-6, True, 15)])
def test_imprint_face_ids_depend_on_direction_and_side(height, reverse, area):
    pts = [(-2, -1), (3, -1), (3, 2), (-2, 2)]
    if reverse:
        pts.reverse()
    sketch = curve(
        "Polygon", "\n".join((".LineTo" if i else ".Point") + f" {x},{y}" for i, (x, y) in enumerate([*pts, pts[0]]))
    )
    code = flat(sketch, height) + project(embed=True, delete=True)
    code += 'Pick.PickFaceFromId "part:body",7\n' + body("Extrude", '.Mode "Picks"\n.Height 1', "pad", "A")
    part = model(code).solids["part:pad"]
    assert part.volume * 1e9 == pytest.approx(area)
    assert part.centre[2] * 1000 == pytest.approx(math.copysign(3.5, height))


def test_ids_on_new_imprint_rim():
    code = (
        flat(RECT)
        + project(embed=True, delete=True)
        + """
Pick.NextPickToDatabase 1
Pick.PickEndpointFromId "part:body",9
Pick.NextPickToDatabase 2
Pick.PickMidpointFromId "part:body",13
Pick.NextPickToDatabase 3
Pick.PickEndpointFromId "part:body",12
"""
    )
    m = model(code)
    for i, point in enumerate([(3, -1, 3), (3, 0.5, 3), (-2, -1, 3)], 1):
        assert [m.parameters[f"{a}p({i})"] for a in "xyz"] == pytest.approx(point)


@pytest.mark.parametrize("height,expected", [(6, -2), (-6, 2)])
def test_imprinted_open_line_numbers_the_correct_half(height, expected):
    line = curve("Line", ".X1 -5\n.Y1 0\n.X2 5\n.Y2 0")
    code = flat(line, height) + project(embed=True, delete=True)
    code += 'Pick.PickFaceFromId "part:body",7\n' + body("Extrude", '.Mode "Picks"\n.Height 1', "pad", "A")
    part = model(code).solids["part:pad"]
    assert part.volume * 1e9 == pytest.approx(40)
    assert part.centre[1] * 1000 == pytest.approx(expected)


def wrapped_line(radius, height, rotation=0):
    code = body("Cylinder", f'.Axis "z"\n.OuterRadius {radius}\n.Zrange {-height / 2},{height / 2}')
    code += f"""
WCS.ActivateWCS "local"
WCS.RotateWCS "w",{rotation}
WCS.MoveWCS "local",{radius},0,0
WCS.RotateWCS "v",90
"""
    code += curve("Line", f".X1 -1\n.Y1 {-0.8 * radius}\n.X2 1\n.Y2 {1.2 * radius}")
    return (
        code
        + """
With Bending
 .Reset
 .Name "sketch:profile"
 .Solid "part:body"
 .Faces "2"
 .WrapDirection "v"
 .Wrap
End With
WCS.ActivateWCS "global"
"""
    )


@pytest.mark.parametrize(
    "radius,expected",
    [
        (2, (1.9659462, 0.36749904, 0.015317112)),
        (5, (4.9384417, 0.78217233, 0.042960737)),
        (8, (7.96519478, 0.74543414, 0.10669991)),
    ],
)
def test_curve_wrap_seam_at_even_and_odd_segment_counts(radius, expected):
    code = wrapped_line(radius, 16)
    assert pick(code, "End", 3) == pytest.approx(expected, abs=2e-5)


def test_wrapping_edge_numbering_from_another_azimuth():
    code = wrapped_line(5, 16, 45)
    assert pick(code, "End", 3) == pytest.approx([4.9384417, 0.78217233, 0.82815705], abs=1e-5)
    assert pick(code, "Mid", 1) == pytest.approx([2.39448593, 4.38935498, -0.08592136], abs=1e-4)


def test_wrap_on_a_long_cylinder():
    # The difference from CST's fitted curve is larger at this aspect ratio.
    value = pick(wrapped_line(12, 2000), "Mid", 1)
    assert np.linalg.norm(value - [11.84855976, -1.90042933, 0.358929484]) < 0.006
    assert np.linalg.norm(value[:2]) == pytest.approx(12, abs=2e-7)


def test_large_projected_polygon_can_use_coordinates_and_extrude():
    pts = [(3 * math.cos(i * math.pi / 6), 2 * math.sin(i * math.pi / 6)) for i in range(12)]
    sketch = curve(
        "Polygon", "\n".join((".LineTo" if i else ".Point") + f" {x},{y}" for i, (x, y) in enumerate([*pts, pts[0]]))
    )
    code = flat(sketch) + project()
    with pytest.raises(ValueError, match="Ambiguous IDs"):
        pick(code, "End", 1)
    code += """
Pick.NextPickToDatabase 0
Pick.PickCurveEndpointFromPoint "sketch:profile",3,0,3
"""
    code += body("ExtrudeCurve", '.Curve "sketch:profile"\n.Thickness 0.5', "pad", "A")
    result = model(code)
    assert [result.parameters[a + "p(0)"] for a in "xyz"] == pytest.approx([3, 0, 3])
    assert result.solids["part:pad"].volume * 1e9 == pytest.approx(9)


def test_projected_rectangle_on_cylinder_has_a_different_start():
    code = ROD + AXIAL + RECT + project()
    assert pick(code, "End", 1) == pytest.approx([4.80761974, 1.37360564, 2])
    assert pick(code, "Mid", 1) == pytest.approx([4.80761974, 1.37360564, -0.5])
