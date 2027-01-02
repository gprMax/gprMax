"""CST curves, sweeps and parametric modelling. Lengths in the history are mm."""

import numpy as np
import pytest

from gprMax.toolboxes.cst import build_scene
from testing.other_codes.cst.geometry.cases import (
    HEADER,
    PLANE_WAVE,
    slotted_board,
    twisted_plate,
)
from tests.toolboxes._cst_models import body, box, curve, model, transform

pytest.importorskip("OCP")


RECT = curve("Rectangle", '.XRange "0", "4"\n.YRange "0", "2"')
CIRCLE = curve("Circle", '.Xcenter "2"\n.Ycenter "1"\n.Radius "1"')
POLY = curve("Polygon", '.Point "0","0"\n.RLine "3","0"\n.LineTo "1","4"\n.LineTo "0","0"')


def extruded(profile, thickness=5, options=""):
    fields = f'.Curve "sketch:profile"\n.Thickness "{thickness}"\n{options}'
    return model('Curve.NewCurve "sketch"\n' + profile + body("ExtrudeCurve", fields)).solids["part:body"].cad()


def swept(profile, path, options='.ProjectProfileToPathAdvanced "True"'):
    fields = '.Curve "sketch:profile"\n.Path "sketch:path"\n' + options
    return model('Curve.NewCurve "sketch"\n' + profile + path + body("SweepCurve", fields)).solids["part:body"].cad()


def traced(profile, thickness, options="", width=2):
    fields = f'.Curve "sketch:profile"\n.Width "{width}"\n.Thickness "{thickness}"\n{options}'
    return model('Curve.NewCurve "sketch"\n' + profile + body("TraceFromCurve", fields)).solids["part:body"].cad()


@pytest.mark.parametrize("end,height,xrange", [("Start", 0, (0, 6)), ("End", -2, (1, 7))])
def test_trace_rounded_caps_and_signed_thickness(end, height, xrange):
    profile = curve("Line", '.X1 "1"\n.Y1 "2"\n.X2 "6"\n.Y2 "2"')
    result = traced(profile, height, f'.Round{end} "True"')
    lo, hi = xrange
    np.testing.assert_allclose(np.array(result.bounds) * 1000, [[lo, 1, height], [hi, 3, 0]], atol=1e-10)
    assert result.volume * 1e9 == pytest.approx(abs(height) * (10 + np.pi / 2))
    if not height:
        assert result.area * 1e6 == pytest.approx(10 + np.pi / 2)


@pytest.mark.parametrize("gap,area", [(0, 52 + np.pi), (1, 56), (2, 56)])
def test_trace_gap_types_and_closed_profile(gap, area):
    profile = curve("Rectangle", '.Xrange "-2","6"\n.Yrange "1","7"')
    result = traced(profile, 1, f'.GapType "{gap}"\n.RoundStart "True"')
    assert result.volume * 1e9 == pytest.approx(area)
    assert result.contains([[0, 0, 0.0005], [0, 0.004, 0.0005]]).tolist() == [True, False]


def test_trace_across_reversed_lines_and_circular_arc():
    first = curve("Line", '.X1 "0"\n.Y1 "0"\n.X2 "4"\n.Y2 "0"')
    second = curve("Line", '.X1 "4"\n.Y1 "4"\n.X2 "4"\n.Y2 "0"', "other")
    assert traced(first + second, 1, '.GapType "0"').volume * 1e9 == pytest.approx(15 + np.pi / 4)
    arc = curve("Arc", '.Orientation "Counterclockwise"\n.X1 "4"\n.Y1 "0"\n.X2 "0"\n.Y2 "4"')
    assert traced(arc, 1, '.RoundEnd "True"').volume * 1e9 == pytest.approx(4.5 * np.pi)
    circle = curve("Circle", '.Radius "4"')
    assert traced(circle, 1).volume * 1e9 == pytest.approx(16 * np.pi)


@pytest.mark.parametrize("orientation,lo", [((1, 0, -3, 1), -0.1), ((-3, 1, 1, 0), 0)])
def test_trace_uses_sense_of_the_first_connected_item(orientation, lo):
    first = curve("Line", '.X1 "1"\n.Y1 "0"\n.X2 "6"\n.Y2 "0"')
    before = curve(
        "Line", "\n".join(f".{field} {value}" for field, value in zip(("X1", "Y1", "X2", "Y2"), orientation)), "before"
    )
    result = traced(first + before, 0.1, '.RoundStart "True"')
    assert result.volume * 1e9 == pytest.approx(1.98170066)
    assert np.asarray(result.bounds)[:, 2] * 1e3 == pytest.approx((lo, lo + 0.1))


def test_trace_around_a_control_spline():
    spline = curve("Spline", ".Point 1,1\n.LineTo 4,1\n.LineTo 4,7\n.LineTo 1,7")
    trace = traced(spline, 1, '.RoundEnd "True"', width=0.3)
    assert trace.volume * 1e9 == pytest.approx(2.95714722907125, rel=2e-5)
    assert trace.area * 1e6 == pytest.approx(26.164242423697, rel=2e-5)


def copied_edges(edge_ids, vertices):
    picks = "".join(f'Pick.PickEdgeFromId "part:body",{i},{v}\n' for i, v in zip(edge_ids, vertices))
    return box() + picks + curve("EdgeCurve", "")


@pytest.mark.parametrize(
    "edges,starts,centroid",
    [
        ([1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 6.5]),
        ([6, 7, 8, 5], [6, 7, 8, 5], [1, 2, -0.5]),
        ([9, 6, 10, 4], [4, 7, 6, 1], [1, -0.5, 3]),
        ([4, 10, 6, 9], [1, 6, 7, 4], [1, 0.5, 3]),
        ([11, 7, 9, 3], [3, 8, 7, 4], [-0.5, 2, 3]),
        ([12, 8, 11, 2], [2, 5, 8, 3], [1, 4.5, 3]),
        ([10, 5, 12, 1], [1, 6, 5, 2], [2.5, 2, 3]),
    ],
)
def test_copy_edges_preserves_source_direction(edges, starts, centroid):
    code = copied_edges(edges, starts)
    code += body("ExtrudeCurve", '.Curve "sketch:profile"\n.Thickness "1"', name="cap")
    shapes = model(code).solids
    assert np.asarray(shapes["part:cap"].cad().centroid) * 1000 == pytest.approx(centroid)
    assert shapes["part:body"].volume * 1e9 == pytest.approx(48)


def test_copy_edges_inherits_sparse_edge_and_vertex_numbers():
    code = copied_edges([1, 2, 3, 4], [1, 2, 3, 4])
    code += """
Pick.NextPickToDatabase 1
Pick.PickCurveEndpointFromId "sketch:profile",9
Pick.NextPickToDatabase 2
Pick.PickCurveMidpointFromId "sketch:profile",3
"""
    p = model(code).parameters
    assert [p[a + "p(1)"] for a in "xyz"] == pytest.approx([0, 0, 6])
    assert [p[a + "p(2)"] for a in "xyz"] == pytest.approx([1, 4, 6])


def test_trace_in_a_rotated_local_plane():
    frame = """WCS.ActivateWCS "local"
WCS.MoveWCS "global","3","6","9"
WCS.RotateWCS "v","40"
WCS.RotateWCS "w","30"
"""
    profile = curve("Polygon", '.Point "-3","1"\n.LineTo "2","4"\n.LineTo "6","2"')
    trace = traced(frame + profile, -2, '.GapType "0"\n.RoundStart "True"')
    assert trace.volume * 1e9 == pytest.approx(44.2601116872752)
    assert trace.area * 1e6 == pytest.approx(95.5680067362124)


def corner(kind, first=1, second=2, vertex=2, name="corner", other="profile", end=None, radius=1):
    field = "Radius" if kind == "Blend" else "Width"
    return curve(
        kind + "Curve",
        f'''
.{field} "{radius}"
.CurveItem1 "profile"
.CurveItem2 "{other}"
.EdgeId1 "{first}"
.EdgeId2 "{second}"
.VertexId1 "{vertex}"
.VertexId2 "{end or vertex}"
''',
        name,
    )


@pytest.mark.parametrize("kind,area", [("Chamfer", 22.8291796067501), ("Blend", 22.9355410122667)])
def test_oblique_corner_uses_tangent_points(kind, area):
    profile = curve("Polygon", ".Point 0,0\n.LineTo 4,0\n.LineTo 6,4\n.LineTo 0,5\n.LineTo 0,0")
    result = extruded(profile + corner(kind), 1)
    assert result.volume * 1e9 == pytest.approx(area)
    assert not result.contains([[0.004, 0.00002, 0.0005]])[0]


def test_chamfers_and_blends_renumber_remaining_segments():
    profile = curve("Rectangle", '.Xrange "-2","6"\n.Yrange "1","7"')
    # After the first edit, original edges 3 and 4 have become edges 1 and 2.
    profile += corner("Blend") + corner("Chamfer", 1, 2, 2, name="chamfer")
    result = extruded(profile, 2)
    assert result.volume * 1e9 == pytest.approx(2 * (48 - 0.5 - 1 + np.pi / 4))
    assert result.contains([[0.0059, 0.0011, 0.001], [-0.0019, 0.0069, 0.001], [0, 0.005, 0.001]]).tolist() == [
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError, match="erase"):
        extruded(RECT + corner("Blend", radius=2))


def test_blend_between_two_items():
    first = curve("Line", '.X1 "0"\n.Y1 "0"\n.X2 "4"\n.Y2 "0"')
    second = curve("Line", '.X1 "4"\n.Y1 "0"\n.X2 "4"\n.Y2 "6"', "adj")
    closing = curve("Polygon", ".Point 4,6\n.LineTo 0,6\n.LineTo 0,0", "closing")
    result = extruded(first + second + closing + corner("Blend", second=1, other="adj", end=1), 1)
    assert result.volume * 1e9 == pytest.approx(23 + np.pi / 4)


def test_delete_segment_preserves_other_ids_and_accepts_new_path():
    profile = RECT + 'Curve.DeleteCurveItemSegment "sketch","profile",2\n'
    picks = """
    Pick.NextPickToDatabase 0
    Pick.PickCurveEndpointFromId "sketch:profile",2
    Pick.NextPickToDatabase 1
    Pick.PickCurveMidpointFromId "sketch:profile",3
    Pick.NextPickToDatabase 2
    Pick.PickCurveEndpointFromPoint "sketch:profile",0,2,0
    """
    parameters = model(profile + picks).parameters
    for i, point in enumerate(([4, 0, 0], [2, 2, 0], [0, 2, 0])):
        assert [parameters[f"{a}p({i})"] for a in "xyz"] == pytest.approx(point)
    with pytest.raises(ValueError, match="Unknown CST curve edge 2"):
        model(profile + 'Pick.PickCurveMidpointFromId "sketch:profile",2')
    replacement = curve("Polygon", ".Point 4,0\n.LineTo 5,1\n.LineTo 4,2", "new")
    assert extruded(profile + replacement, 3).volume * 1e9 == pytest.approx(27)


@pytest.mark.parametrize("law,area", [("0", 9), ("u*v/10", 9.1773506969), ("cos(u)*sin(v)", 10.9825005714)])
def test_analytical_face_in_local_coordinates(law, area):
    code = 'WCS.ActivateWCS "local"\nWCS.SetOrigin "3","6","9"\nWCS.RotateWCS "u","90"\n'
    code += body(
        "AnalyticalFace",
        f'''
.LawX "u"
.LawY "v"
.LawZ "{law}"
.ParameterRangeU "-1","2"
.ParameterRangeV "0","3"''',
    )
    geometry = model(code).solids["part:body"].cad()
    assert geometry.dimension == 2
    assert geometry.area * 1e6 == pytest.approx(area, rel=1e-7)
    assert geometry.volume == 0
    assert geometry.contains([[0.003, 0.006, 0.009]])[0]


@pytest.mark.parametrize(
    "profile,method,args,point",
    [
        (RECT, "Endpoint", "3", [4, 2, 0]),
        (RECT, "Midpoint", "4", [0, 1, 0]),
        (POLY, "Midpoint", "2", [2, 2, 0]),
        (CIRCLE, "Circlepoint", "1,1", [2, 2, 0]),
        (CIRCLE, "Circlepoint", "1,2", [1, 1, 0]),
        (CIRCLE, "Circlepoint", "1,3", [2, 0, 0]),
        (curve("Spline", ".Point 1,1\n.LineTo 4,1\n.LineTo 4,7\n.LineTo 1,7"), "Midpoint", "1", [4, 4, 0]),
    ],
)
def test_curve_picks_by_id(profile, method, args, point):
    code = 'Curve.NewCurve "sketch"\n' + profile
    code += f'Pick.NextPickToDatabase 1\nPick.PickCurve{method}FromId "sketch:profile",{args}'
    params = model(code).parameters
    assert [params[axis + "p(1)"] for axis in "xyz"] == pytest.approx(point)


def path(*points):
    return curve("Polygon3D", "\n".join(".Point " + ",".join(map(str, pt)) for pt in points), "path")


def test_multiple_materials_mirrored_slots_and_inserted_via():
    project = model(HEADER + slotted_board() + PLANE_WAVE, geometry_only=False)
    assert {s.name: s.material for s in project.solids.values()} == {
        "part:shield": "PEC",
        "part:patch": "Cu",
        "part:core": "B",
    }
    assert project.solids["part:patch"].volume * 1e9 == pytest.approx(95.4)
    assert project.solids["part:core"].volume * 1e9 == pytest.approx((24 * 18 - np.pi) * 1.6)
    assert project.solids["part:shield"].volume * 1e9 == pytest.approx(24 * 18 * 0.4 + 2.55 * np.pi)
    regions = project.resolved_solids()
    assert regions["part:core"].volume * 1e9 == pytest.approx(662.794690652295)
    assert regions["part:patch"].volume * 1e9 == pytest.approx(93.5150444078462)
    for x in (-4, 4):
        xy = 1e-3 * x * np.array([np.cos(np.deg2rad(12)), np.sin(np.deg2rad(12))])
        assert project.material_at((*xy, 0.00025)) == "Vacuum"
        assert project.material_at((*xy, -0.0001)) == "B"
    assert project.material_at((0, 0, -0.0001)) == "PEC"
    assert project.material_at((0, 0.002, -0.0001)) == "Cu"
    spec = build_scene(project).dgtd_domain.make_spec()
    assert [p["material_id"] for _, p in spec.solid_cad["solids"]][-3:] == ["B", "Cu", "pec"]


def test_reversed_open_segments_join_and_move_with_their_wcs():
    part = curve("Line", '.X1 "-1"\n.Y1 "0"\n.X2 "1"\n.Y2 "0"')
    arc = curve("Arc", '.Orientation "Clockwise"\n.X1 "-1"\n.Y1 "0"\n.X2 "1"\n.Y2 "0"', "arc")
    start = 'WCS.ActivateWCS "local"\nWCS.MoveWCS "global", "1", "3", "2"\nWCS.RotateWCS "u", "90"\n'
    geometry = extruded(start + part + arc + 'WCS.ActivateWCS "global"\n', 2)
    assert geometry.volume * 1e9 == pytest.approx(np.pi)
    assert geometry.centroid[0] == pytest.approx(0.001)
    assert geometry.centroid[2] == pytest.approx((2 + 4 / (3 * np.pi)) * 1e-3)


def test_periodic_ellipse_and_analytical_profile_measurement():
    ellipse = curve("Ellipse", '.Xradius "1"\n.Yradius "3"\n.Xcenter "2"\n.Ycenter "0"')
    sheet = extruded(ellipse, 4)
    assert sheet.volume * 1e9 == pytest.approx(12 * np.pi)
    assert sheet.area * 1e6 == pytest.approx(72.3091288037705)
    assert sheet.centroid == pytest.approx((0.002, 0, 0.002))
    profile = curve("AnalyticalCurve", '.LawX "2*cos(t)"\n.LawY "3*sin(t)"\n.LawZ "0"\n.ParameterRange "0","2*pi"')
    shape = extruded(profile, 5)
    assert shape.volume * 1e9 == pytest.approx(30 * np.pi, rel=2e-7)
    assert shape.area * 1e6 == pytest.approx(117.026309789532, rel=2e-7)


def test_spline_loop_and_curve_transform():
    spline = curve("Spline", '.Point "0","1"\n.Point "1","0"\n.Point "0","-1"\n.Point "-1","0"\n.Point "0","1"')
    shape = extruded(spline + transform('.Vector "5","0","0"', "Translate", "sketch:profile", "Curve"), 2)
    assert shape.volume * 1e9 == pytest.approx(10 / 3)
    assert shape.area * 1e6 == pytest.approx(12.515681916513)
    assert shape.contains([[0.005, 0, -0.001], [0, 0, -0.001]]).tolist() == [True, False]


@pytest.mark.parametrize("direction,angle,quarters", [("Clockwise", 90, 1), ("CounterClockwise", -90, 3)])
def test_signed_arc_sweep(direction, angle, quarters):
    arc = curve("Arc", f'.Orientation "{direction}"\n.X1 "5"\n.Y1 "0"\n.UseAngle "True"\n.Angle "{angle}"', "path")
    rotated = 'WCS.ActivateWCS "local"\nWCS.RotateWCS "u","90"\n'
    circle = curve("Circle", '.Xcenter "5"\n.Ycenter "0"\n.Radius "1"')
    geometry = swept(arc + rotated + circle, "")
    assert geometry.volume * 1e9 == pytest.approx(quarters * 2.5 * np.pi**2)
    assert geometry.bounds[0][1] == pytest.approx(-0.006)


@pytest.mark.parametrize("option,expected", [('Twistangle "45"', 62.83183748), ('Taperangle "3"', 84.00263149)])
def test_varying_arc_sweep(option, expected):
    arc = curve("Arc", '.Orientation "CounterClockwise"\n.X1 "5"\n.Y1 "0"\n.UseAngle "True"\n.Angle "90"', "path")
    rotated = 'WCS.ActivateWCS "local"\nWCS.RotateWCS "u","90"\n'
    rectangle = curve("Rectangle", '.Xrange "3","7"\n.Yrange "-1","1"')
    geometry = swept(arc + rotated + rectangle, "", '.ProjectProfileToPathAdvanced "True"\n.' + option)
    assert geometry.volume * 1e9 == pytest.approx(expected, rel=2e-6)


@pytest.mark.parametrize("sign", [1, -1])
def test_twist_direction_tracks_extrusion(sign):
    geometry = extruded(POLY, sign * 5, '.Twistangle "45"')
    assert geometry.volume * 1e9 == pytest.approx(30, rel=2e-6)
    # The top vertex of a scalene triangle locates the rotation centre unambiguously.
    assert geometry.contains([[0.00325, 0.0016, 0.005 * sign]])[0] == (sign > 0)


def test_tapered_circle_and_polygon():
    distance = 5 * np.tan(np.deg2rad(5))
    cone = extruded(CIRCLE, 5, '.Taperangle "5"')
    assert cone.volume * 1e9 == pytest.approx(5 * np.pi * (1 + distance + distance**2 / 3))
    shape = extruded(RECT, 5, '.Taperangle "5"')
    assert shape.volume * 1e9 == pytest.approx(54.399010569814)


@pytest.mark.parametrize(
    "height,taper,twist,volume,area",
    [
        (3, 10, 35, 418.588815738877, 531.017722161553),
        (3, -10, 35, 305.241762129882, 460.695055599156),
        (-1.5, 10, 35, 195.455558925047, 428.097839930672),
        (3, 0, 130, 362.794261521006, 744.350996513036),
    ],
)
def test_extrude_picked_face_with_two_holes(height, taper, twist, volume, area):
    code = twisted_plate().replace('.Height "3"', f'.Height "{height}"')
    code = code.replace('.Taper "10"', f'.Taper "{taper}"').replace('.Twist "35"', f'.Twist "{twist}"')
    project = model(code)
    assert {key: body.material for key, body in project.solids.items()} == {"part:plate": "A", "part:cap": "PEC"}
    cap = project.solids["part:cap"].cad()
    # CST Solid.GetVolume / GetArea. The twist rotates both holes around
    # the area centroid of the complete plate, including the cut-outs.
    assert cap.volume * 1e9 == pytest.approx(volume, rel=1e-5)
    assert cap.area * 1e6 == pytest.approx(area, rel=1e-5)
    pivot = np.array([(3 * np.pi * 1.5**2 - 30), np.pi * 1.5**2]) / (140 - 12 - np.pi * 1.5**2)
    angle = np.deg2rad(twist * np.sign(height) / 2)
    c, s = np.cos(angle), np.sin(angle)
    pts = np.array([[-3, -1], [2.5, 0], [0, 0], [-5, 4]])
    xy = (pts - pivot) @ [[c, s], [-s, c]] + pivot
    assert cap.contains(np.column_stack((xy, np.full(len(pts), 3 + height / 2))) * 1e-3).tolist() == [
        False,
        False,
        True,
        True,
    ]


@pytest.mark.parametrize("height", [-1.5, 3])
def test_tapered_annulus(height):
    tube = body("Cylinder", '.Axis "z"\n.OuterRadius "5"\n.InnerRadius "2"\n.Zrange "-2","3"')
    cap = (
        model(
            tube
            + 'Pick.PickFaceFromId "part:body","3"\n'
            + body("Extrude", f'.Mode "Picks"\n.Height "{height}"\n.Taper "10"', "cap")
        )
        .solids["part:cap"]
        .cad()
    )
    # Integrate pi*((5+d)^2 - (2-d)^2) along the height.
    delta = abs(height) * np.tan(np.deg2rad(10))
    assert cap.volume * 1e9 == pytest.approx(abs(height) * np.pi * (21 + 7 * delta))


@pytest.mark.parametrize("taper,twist,volume", [(10, 0, 162.505605529015), (-10, 35, 121.995526773244)])
def test_offset_ellipse_along_normals(taper, twist, volume):
    base = body("ECylinder", '.Axis "z"\n.Xradius "5"\n.Yradius "3"\n.Zrange "-2","3"')
    cap = (
        model(
            base
            + 'Pick.PickFaceFromId "part:body","2"\n'
            + body("Extrude", f'.Mode "Picks"\n.Height "3"\n.Taper "{taper}"\n.Twist "{twist}"', "cap")
        )
        .solids["part:cap"]
        .cad()
    )
    assert cap.volume * 1e9 == pytest.approx(volume, rel=1e-5)


def test_curved_taper_of_rounded_end():
    code = box(lo=(-5, -2, -1), hi=(4, 2, 3))
    code += body("Cylinder", '.Axis "z"\n.OuterRadius "2"\n.Xcenter "4"\n.Zrange "-2","3"', "endcap")
    code += 'Solid.Add "part:body","part:endcap"\nPick.PickFaceFromPoint "part:body","0","0","3"\n'
    cap = model(code + body("Extrude", '.Mode "Picks"\n.Height "3"\n.Taper "10"\n.Twist "35"', "cap"))
    assert cap.solids["part:cap"].cad().volume * 1e9 == pytest.approx(150.290677884331, rel=1e-5)


@pytest.mark.parametrize(
    "project,volume,area", [(True, 51.2249938994628, 92.8374908491942), (False, 48, 89.456662094386)]
)
def test_projected_and_oblique_sweeps(project, volume, area):
    section = swept(RECT, path((2, 1, 0), (4, 2, 6)), f'.ProjectProfileToPathAdvanced "{project}"')
    assert section.volume * 1e9 == pytest.approx(volume)
    assert section.area * 1e6 == pytest.approx(area)


def displaced_section(guide, h, project, x, taper, twist):
    sketch = "WCS.AlignWCSWithGlobalCoordinates\n" + f'WCS.MoveWCS "global","0","0","{h}"\n'
    sketch += curve("Rectangle", f'.XRange "{x - 1}","{x + 1}"\n.YRange "-.25",".75"')
    sketch += 'WCS.ActivateWCS "global"\n'
    if guide == "arch":
        path_curve = curve("AnalyticalCurve", '.LawX "4*t^2"\n.LawY "0"\n.LawZ "12*t"\n.ParameterRange "0","1"', "path")
    else:
        path_curve = path((0, 0, 0), (4 if guide == "tilted" else 0, 0, 12))
    options = f'.ProjectProfileToPathAdvanced "{project}"\n.TaperAngle "{taper}"\n.TwistAngle "{twist}"'
    return swept(sketch, path_curve, options)


@pytest.mark.parametrize(
    "guide,h,project,x,taper,twist,volume,area",
    [
        ("arch", 2, True, 0.5, 1, 30, 31.58949973, 88.67168763),
        ("arch", 2, False, 0.5, 1, 30, 31.35236149, 88.13830192),
        ("arch", -2, True, 0, 2, 0, 46.37940751, 107.59870233),
        ("straight", 2, True, 0.5, 1, 30, 29.43654825, 83.71423652),
        ("tilted", 2, False, 0, 2, 0, 37.82022002, 96.54847100),
        ("tilted", 2, True, 0.5, 1, 30, 31.44013612, 88.50733804),
        ("tilted", -2, False, 0, 1, 30, 33.02230733, 90.07189356),
    ],
)
def test_sweep_uses_original_station_for_taper_and_twist(guide, h, project, x, taper, twist, volume, area):
    section = displaced_section(guide, h, project, x, taper, twist)
    assert section.volume * 1e9 == pytest.approx(volume, rel=3e-5)
    assert section.area * 1e6 == pytest.approx(area, rel=3e-5)


@pytest.mark.parametrize(
    "guide,centres",
    [
        ("arch", [[0.41466, 0.19977, 0.0009], [4.12647, 0.43443, 11.91569]]),
        ("tilted", [[-0.11859, 0.26809, 0.03953], [3.73630, 0.10118, 12.08790]]),
    ],
)
def test_projected_sweep_end_centres_from_cst_step(guide, centres):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    from gprMax.cad import occ
    from gprMax.toolboxes.cst.topology import centre

    section = displaced_section(guide, 2, True, 0.5, 0, 45)
    caps = [centre(f) for f in occ.parts(section.shape(), "Face") if BRepAdaptor_Surface(f).GetType() == GeomAbs_Plane]
    assert len(caps) == 2
    np.testing.assert_allclose(sorted(caps, key=lambda point: point[2]), centres, atol=5e-5)


@pytest.mark.parametrize(
    "kind,fields,taper,twist,volume,area",
    [
        (
            "Polygon",
            '.Point "-1","-1"\n.LineTo "1.5","0"\n.LineTo "0","1"\n.LineTo "-1","-1"',
            2,
            0,
            40.91693754,
            111.65322491,
        ),
        ("Circle", '.Xcenter ".25"\n.YCenter "0"\n.Radius ".8"', 2, 0, 35.18471578, 80.99889599),
        ("Circle", '.Xcenter ".25"\n.YCenter "0"\n.Radius ".8"', 1, 30, 26.78847080, 70.52904958),
    ],
)
def test_taper_rates_vary_around_an_oblique_sketch(kind, fields, taper, twist, volume, area):
    options = f'.ProjectProfileToPathAdvanced "False"\n.TaperAngle "{taper}"\n.TwistAngle "{twist}"'
    section = swept(curve(kind, fields), path((0, 0, 0), (7, 4, 10)), options)
    assert section.volume * 1e9 == pytest.approx(volume, rel=2e-5)
    assert section.area * 1e6 == pytest.approx(area, rel=2e-5)


@pytest.mark.parametrize("taper,volume,area", [(0, 112, 184), (3, 191.19674984384, 244.24988904905)])
def test_mitred_sweeps(taper, volume, area):
    section = swept(RECT, path((2, 1, 0), (2, 1, 6), (10, 1, 6)), f'.Taperangle "{taper}"')
    assert section.volume * 1e9 == pytest.approx(volume)
    assert section.area * 1e6 == pytest.approx(area)


@pytest.mark.parametrize(
    "end,offset,twist,volume,area",
    [
        ((4, 0, 9), False, 45, 22.00042946, 70.24569935),
        ((4, 0, 9), True, -120, 21.77137974, 70.76807747),
        ((6, 0, 6), False, -120, 23.97385557, 77.19234899),
        ((6, 0, 6), True, 45, 26.22966534, 83.21969999),
    ],
)
def test_twist_accumulates_across_both_mitre_extensions(end, offset, twist, volume, area):
    fields = '.Xrange "-1.5",".5"\n.Yrange "-.25",".75"' if offset else '.Xrange "-1","1"\n.Yrange "-.5",".5"'
    section = swept(curve("Rectangle", fields), path((0, 0, 0), (0, 0, 6), end), f'.TwistAngle "{twist}"')
    assert section.volume * 1e9 == pytest.approx(volume, rel=3e-6)
    assert section.area * 1e6 == pytest.approx(area, rel=3e-6)


@pytest.mark.parametrize(
    "end,taper,volume,area",
    [
        ((4, 0, 9), 2, 34.51342459, 75.15868875),
        ((4, 0, 9), -1, 17.22619496, 51.81309918),
        ((6, 0, 6), 2, 39.30144605, 83.40128331),
        ((6, 0, 6), -1, 18.33505529, 55.44812083),
    ],
)
def test_tapered_circle_keeps_a_common_rim_at_the_bend(end, taper, volume, area):
    from gprMax.cad import occ

    circle = curve("Circle", '.Xcenter "0"\n.Ycenter "0"\n.Radius ".8"')
    section = swept(circle, path((0, 0, 0), (0, 0, 6), end), f'.TaperAngle "{taper}"')
    # CST uses fitted curved patches. The two analytic frusta should
    # meet with no internal face or gap at the bisector.
    assert len(list(occ.parts(section.shape(), "Solid"))) == 1
    assert len(list(occ.parts(section.shape(), "Face"))) == 4
    assert section.volume * 1e9 == pytest.approx(volume, rel=4e-5)
    assert section.area * 1e6 == pytest.approx(area, rel=4e-5)


def test_loft_across_wcs_and_wire_model():
    loft = 'Curve.NewCurve "sketch"\n' + RECT + 'WCS.ActivateWCS "local"\nWCS.MoveWCS "local","0","0","6"\n'
    loft += curve("Rectangle", '.Xrange "1","3"\n.Yrange "0.5","1.5"', "upper")
    loft += body(
        "LoftCurves", '.AddCurve "sketch:profile"\n.AddCurve "sketch:upper"\n.Solid "True"\n.MinimizeTwist "True"'
    )
    assert model(loft).solids["part:body"].volume * 1e9 == pytest.approx(28)
    wire = path((1, 2, 0), (1, 2, 4)) + body("Wire", '.Type "curvewire"\n.Curve "sketch:path"\n.Radius "0.1"')
    assert model(wire).wires["body"]["length"] == pytest.approx(0.004)
    with pytest.raises(ValueError, match="thin-wire"):
        model(HEADER + wire, geometry_only=False)


@pytest.mark.parametrize("ordinal,angle", [(0, 360), (8, 120)])
def test_rotated_profile(ordinal, angle):
    rotate = body(
        "Rotate",
        f"""
    .Mode "Pointlist"
    .Origin "1","2","3"
    .Rvector "1","0","0"
    .Zvector "0","0","1"
    .StartAngle "15"
    .Angle "{angle}"
    .NSteps "{ordinal}"
    .Point "2","-1"
    .LineTo "4","-1"
    .LineTo "4","1"
    .LineTo "2","1"
    .LineTo "2","-1" """,
    )
    volume = model(rotate).solids["part:body"].volume
    expected = 24 * np.pi if not ordinal else 12 * (2 * np.sin(np.pi / 4) + 0.5)
    assert volume * 1e9 == pytest.approx(expected)


def test_move_face_followed_by_transform_and_pick():
    code = (
        box()
        + """Pick.PickFaceFromId "part:body","1"
With LocalModification
 .Reset
 .Name "part:body"
 .MoveSelectedFaces "2","3","1"
End With
"""
    )
    code += transform('.Vector "0","0","3"', "Translate")
    code += 'Pick.PickFaceFromId "part:body","1"\n' + body("Extrude", '.Height "1"\n.Mode "Picks"', "cap")
    shape = model(code)
    assert shape.solids["part:body"].volume * 1e9 == pytest.approx(56)
    assert shape.solids["part:cap"].lo == pytest.approx((0, 0, 0.010))


@pytest.mark.parametrize("thickness,mid", [(6, (0, 2, 6)), (-6, (2, 2, -6))])
def test_polygon_extrusion_pick_order(thickness, mid):
    profile = curve(
        "Polygon",
        """
.Point "0","0"
.LineTo "2","0"
.LineTo "2","4"
.LineTo "0","4"
.LineTo "0","0"
""",
    )
    code = (
        profile
        + body("ExtrudeCurve", f'.Curve "sketch:profile"\n.Thickness "{thickness}"')
        + """
Pick.NextPickToDatabase "1"
Pick.PickMidpointFromId "part:body","1"
Pick.PickFaceFromId "part:body","5"
"""
        + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap")
    )
    p = model(code)
    assert [p.parameters[f"{a}p(1)"] for a in "xyz"] == pytest.approx(mid)
    cap = p.solids["part:cap"]
    assert cap.centre[2] == pytest.approx(np.sign(thickness) * 0.0065)


def test_extruded_circular_curve_uses_extrusion_ids():
    code = curve("Circle", '.Radius "2"') + body("ExtrudeCurve", '.Curve "sketch:profile"\n.Thickness "6"')
    code += """
Pick.NextPickToDatabase "1"
Pick.PickCenterpointFromId "part:body","2"
Pick.PickFaceFromId "part:body","1"
Solid.SelectedFaceRadius "3"
"""
    project = model(code)
    assert project.parameters["zp(1)"] == pytest.approx(6)
    assert project.solids["part:body"].volume * 1e9 == pytest.approx(54 * np.pi)


def test_twist_at_the_second_bend_only_uses_its_own_extensions():
    profile = curve("Rectangle", '.Xrange "-1.5",".5"\n.Yrange "-.25",".75"')
    guide = path((0, 0, 0), (0, 0, 6), (5, 0, 8), (5, 6, 10))
    cad = swept(profile, guide, '.TwistAngle "45"')
    assert cad.volume * 1e9 == pytest.approx(36.63352166, rel=3e-6)
    assert cad.area * 1e6 == pytest.approx(114.30124934, rel=3e-6)


@pytest.mark.parametrize(
    "profile,y,volume,area",
    [
        ("rectangle", "0", 35.16394336, 94.11237774),
        ("rectangle", "4*t^3", 40.06515189, 104.92414512),
        ("circle", "4*t^3", 38.25767733, 87.80503623),
    ],
)
def test_twist_and_taper_by_arc_length(profile, y, volume, area):
    if profile == "rectangle":
        section = curve("Rectangle", '.Xrange "-1","1"\n.Yrange "-.5",".5"')
    else:
        section = curve("Circle", '.Xcenter "0"\n.Ycenter "0"\n.Radius ".8"')
    x = 4 if y == "0" else 5
    guide = curve("AnalyticalCurve", f'.LawX "{x}*t^2"\n.LawY "{y}"\n.LawZ "12*t"\n.ParameterRange "0","1"', "path")
    cad = swept(section, guide, '.ProjectProfileToPathAdvanced "True"\n.TwistAngle "30"\n.TaperAngle "1"')
    assert cad.volume * 1e9 == pytest.approx(volume, rel=2e-5)
    assert cad.area * 1e6 == pytest.approx(area, rel=2e-5)


@pytest.mark.parametrize("kind,volume,area", [("spline", 34.49579531, 92.61621953), ("arc", 40.43307622, 105.72376362)])
def test_sweep_preserves_orientation_across_tangent_joins(kind, volume, area):
    from gprMax.cad import occ

    section = curve("Rectangle", '.Xrange "-1","1"\n.Yrange "-.5",".5"')
    guide = 'WCS.ActivateWCS "local"\nWCS.RotateWCS "v","-90"\n'
    if kind == "spline":
        guide += curve("Spline", '.Point "0","0"\n.LineTo "4","0"\n.LineTo "7","3"\n.LineTo "12","3"', "path")
    else:
        guide += curve("Line", '.X1 "0"\n.Y1 "0"\n.X2 "4"\n.Y2 "0"', "path")
        guide += curve(
            "Arc",
            '.Orientation "CounterClockwise"\n.Xcenter "4"\n.Ycenter "4"\n.X1 "4"\n.Y1 "0"\n.UseAngle "True"\n.Angle "90"',
            "bend",
        )
        guide += curve("Line", '.X1 "8"\n.Y1 "4"\n.X2 "8"\n.Y2 "8"', "out")
    cad = swept(section, guide + 'WCS.ActivateWCS "global"\n', '.TaperAngle "1"\n.TwistAngle "30"')
    assert len(list(occ.parts(cad.shape(), "Solid"))) == 1
    assert cad.volume * 1e9 == pytest.approx(volume, rel=4e-5)
    assert cad.area * 1e6 == pytest.approx(area, rel=4e-5)
