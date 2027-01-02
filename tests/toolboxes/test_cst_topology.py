"""Reference picks measured on CST 2024.5 solids after Boolean operations, in mm."""

import numpy as np
import pytest

from tests.toolboxes._cst_models import body, box, model, transform

pytest.importorskip("OCP")


STOCK = box(hi=(12, 16, 20))
NOTCH = box("tool", "Vacuum", (3, 3, 3), (15, 19, 23))
CUT = 'Solid.Subtract "part:body", "part:tool"\n'


def drill(x=6, lower=-1):
    return body(
        "Cylinder",
        f'''
.Axis "z"
.Xcenter "{x}"
.Ycenter "8"
.OuterRadius "2"
.Zrange "{lower}","21"
''',
        "tool",
        "Vacuum",
    )


def picked(code, *references):
    for i, (method, n) in enumerate(references, 1):
        code += f'Pick.NextPickToDatabase "{i}"\nPick.Pick{method}FromId "part:body","{n}"\n'
    m = model(code)
    return np.array([[m.parameters[f"{a}p({i})"] for a in "xyz"] for i in range(1, len(references) + 1)])


@pytest.mark.parametrize("indices", [(6,), (6, 1), (6, 4, 3, 1, 5, 2)])
def test_copied_faces_retain_parent_picks(indices):
    code = box("stock", hi=(12, 16, 20))
    code += "".join(f'Pick.PickFaceFromId "part:stock",{i}\n' for i in indices)
    code += 'Solid.CreateShapeFromFaces "body","part","Vacuum"\nSolid.Delete "part:stock"\n'
    points = picked(code, ("Centerpoint", 6), ("Midpoint", 12), ("Endpoint", 5))
    np.testing.assert_allclose(points, [(12, 8, 10), (12, 16, 10), (12, 16, 0)])


@pytest.mark.parametrize("reverse", [False, True])
def test_face_copy_from_multiple_parents_reserves_whole_id_ranges(reverse):
    code = box("left", hi=(12, 16, 20)) + box("right", lo=(50, 50, 50), hi=(62, 66, 70))
    picks = ['Pick.PickFaceFromId "part:left",3\n', 'Pick.PickFaceFromId "part:right",6\n']
    code += "".join(reversed(picks) if reverse else picks)
    code += 'Solid.CreateShapeFromFaces "body","part","PEC"\n'
    refs = (6, 12, 5) if reverse else (12, 24, 13)
    points = picked(code, ("Centerpoint", refs[0]), ("Midpoint", refs[1]), ("Endpoint", refs[2]))
    np.testing.assert_allclose(points, [(62, 58, 60), (62, 66, 60), (62, 66, 50)])


@pytest.mark.parametrize(
    "hi,side,change,expected",
    [
        ((0, 16, 20), "Inside", "", [(-0.25, 0, 0), (-0.125, 16, 20), (-0.25, 8, 10)]),
        ((12, 0, 20), "Centered", "", [(0, -0.125, 0), (12, 0, 20), (6, -0.125, 10)]),
        ((12, 16, 0), "Outside", "", [(12, 0, 0), (0, 16, 0.125), (6, 8, 0)]),
        (
            (12, 16, 0),
            "Outside",
            transform('.Origin "Free"\n.Center 0,0,0\n.PlaneNormal 1,0,0', "Mirror")
            + 'Solid.ReverseShape "part:body"\n',
            [(-12, 0, 0), (0, 16, -0.125), (-6, 8, 0)],
        ),
    ],
)
def test_thickened_brick_sheet_reference_frame(hi, side, change, expected):
    code = box(hi=hi) + change + f'Solid.ThickenSheetAdvanced "part:body","{side}",0.25,True\n'
    points = picked(code, ("Endpoint", 1), ("Midpoint", 12), ("Centerpoint", 3))
    np.testing.assert_allclose(points, expected, atol=1e-12)


@pytest.mark.parametrize(
    "side,start,end",
    [
        ("Outside", (12, 0, 0.25), (0, 0, 0.25)),
        ("Inside", (0, 0, -0.25), (12, 0, -0.25)),
        ("Centered", (0, 0, -0.125), (12, 0, -0.125)),
    ],
)
def test_extruding_a_wall_side_starts_at_the_cst_corner(side, start, end):
    code = box("plate", hi=(12, 16, 0))
    code += f'Solid.ThickenSheetAdvanced "part:plate","{side}",0.25,True\n'
    code += 'Pick.PickFaceFromId "part:plate",1\n' + body("Extrude", '.Mode "Picks"\n.Height "0.4"')
    np.testing.assert_allclose(picked(code, ("Endpoint", 4), ("Endpoint", 8)), [start, end], atol=1e-12)


@pytest.mark.parametrize("op", ["Subtract", "Insert"])
def test_pick_new_corner_and_extrude_a_notch(op):
    code = STOCK + NOTCH + CUT.replace("Subtract", op)
    points = picked(code, ("Endpoint", 21), ("Midpoint", 28), ("Endpoint", 19))
    np.testing.assert_allclose(points, [(3, 3, 20), (3, 3, 11.5), (12, 3, 3)])
    cap = model(code + 'Pick.PickFaceFromId "part:body", "12"\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap"))
    assert cap.solids["part:cap"].lo == pytest.approx((0.003, 0.003, 0.003))
    assert cap.solids["part:cap"].volume * 1e9 == pytest.approx(117)


def test_common_rigid_placement_preserves_reference_numbers():
    controls = '.Origin "Free"\n.Center "0","0","0"\n.Angle "0","0","90"'
    code = STOCK + NOTCH + transform(controls, "Rotate") + transform(controls, "Rotate", "part:tool") + CUT
    points = picked(code, ("Endpoint", 21), ("Midpoint", 28))
    np.testing.assert_allclose(points, [(-3, 3, 20), (-3, 3, 11.5)])


@pytest.mark.parametrize("lower,upper", [(3, 23), (20, 23), (-3, 23)])
def test_imprint_preserves_new_face_edge_and_vertex_ids(lower, upper):
    code = STOCK + box("stamp", "core", (3, 3, lower), (9, 13, upper))
    code += 'Solid.Imprint "part:body","part:stamp"\nSolid.Delete "part:stamp"\n'
    points = picked(code, ("Endpoint", 17), ("Midpoint", 26), ("Endpoint", 20))
    np.testing.assert_allclose(points, [(3, 3, 20), (9, 8, 20), (3, 13, 20)])
    cap = model(code + 'Pick.PickFaceFromId "part:body",13\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "tab"))
    assert cap.solids["part:tab"].volume * 1e9 == pytest.approx(60)


def test_edge_only_imprint_creates_two_pickable_vertices():
    code = STOCK + box("stamp", "core", (12, 16, 3), (15, 19, 17))
    code += 'Solid.Imprint "part:body","part:stamp"\n'
    points = picked(code, ("Endpoint", 17), ("Midpoint", 25), ("Endpoint", 18))
    np.testing.assert_allclose(points, [(12, 16, 17), (12, 16, 10), (12, 16, 3)])


@pytest.mark.parametrize("lower,x", [(-1, 4), (0, 8)])
def test_imprinted_disk_seams_and_extrusion(lower, x):
    code = STOCK + drill(lower=lower) + CUT.replace("Subtract", "Imprint")
    pts = picked(code, ("Endpoint", 11), ("Endpoint", 12), ("Midpoint", 15), ("Centerpoint", 11))
    np.testing.assert_allclose(pts, [(4, 8, 20), (x, 8, 0), (8, 8, 20), (6, 8, 0)], atol=1e-11)
    cap = model(code + 'Pick.PickFaceFromId "part:body",10\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap"))
    assert cap.solids["part:cap"].lo == pytest.approx((0.004, 0.006, 0.020))
    assert cap.solids["part:cap"].volume * 1e9 == pytest.approx(4 * np.pi)


def test_imprinting_a_band_on_a_cylinder():
    code = drill().replace('Name "tool"', 'Name "body"') + STOCK.replace('Name "body"', 'Name "tool"')
    code += CUT.replace("Subtract", "Imprint")
    pts = picked(code, ("Endpoint", 9), ("Midpoint", 15), ("Endpoint", 12), ("Centerpoint", 8), ("Centerpoint", 11))
    np.testing.assert_allclose(pts, [(8, 8, -1), (8, 8, 0), (4, 8, 20), (6, 8, 20.5), (6, 8, 10)], atol=1e-11)


def test_disk_on_sheet_reserves_the_collapsed_face_but_drops_vertex_aliases():
    code = box(hi=(12, 16, 0)) + drill() + CUT.replace("Subtract", "Imprint")
    pts = picked(code, ("Endpoint", 7), ("Midpoint", 7), ("Centerpoint", 6))
    np.testing.assert_allclose(pts, [(4, 8, 0), (8, 8, 0), (6, 8, 0)], atol=1e-11)


@pytest.mark.parametrize("z,corner", [(0, (9, 13, 0)), (20, (9, 3, 20))])
def test_rectangular_sheet_imprint(z, corner):
    code = STOCK + box("tool", "PEC", (3, 3, z), (9, 13, z)) + CUT.replace("Subtract", "Imprint")
    pts = picked(code, ("Endpoint", 13), ("Midpoint", 17), ("Centerpoint", 9), ("Endpoint", 5))
    np.testing.assert_allclose(pts, [corner, (9, 8, z), (6, 8, z), (12, 0, 20)], atol=1e-11)


@pytest.mark.parametrize(
    "op,vertex,corner,edge,midpoint",
    [
        ("Add", 9, (9, 0, 0), 9, (10.5, 0, 0)),
        ("Intersect", 11, (9, 0, 0), 11, (9, 6.5, 0)),
        ("Subtract", 11, (3, 3, 0), 12, (6, 13, 0)),
        ("Insert", 11, (3, 3, 0), 12, (6, 13, 0)),
        ("Imprint", 12, (3, 3, 0), 12, (6, 3, 0)),
    ],
)
def test_sheet_boolean_picks(op, vertex, corner, edge, midpoint):
    start = -3 if op in ("Add", "Intersect") else 3
    code = box(hi=(12, 16, 0)) + box("tool", "PEC", (start, start, 0), (9, 13, 0))
    code += CUT.replace("Subtract", op)
    pts = picked(code, ("Endpoint", vertex), ("Midpoint", edge))
    np.testing.assert_allclose(pts, [corner, midpoint], atol=1e-11)


@pytest.mark.parametrize("sheet", [False, True])
def test_extrude_imprint_across_sheet_and_solid(sheet):
    if sheet:
        code = box(hi=(12, 16, 0)) + box("tool", "PEC", (3, 3, -1), (9, 13, 2))
        area = 60
    else:
        code = STOCK + box("tool", "PEC", (0, 3, 20), (9, 13, 20))
        area = 90
    code += CUT.replace("Subtract", "Imprint")
    code += 'Solid.Delete "part:tool"\nPick.PickFaceFromId "part:body","9"\n'
    pad = model(code + body("Extrude", '.Mode "Picks"\n.Height ".25"', "pad")).solids["part:pad"]
    assert pad.volume * 1e9 == pytest.approx(area * 0.25)


def _reflect_pair():
    return "".join(
        transform('.Origin "Free"\n.Center 0,0,0\n.PlaneNormal 1,0,0', "Mirror", name)
        for name in ("part:body", "part:tool")
    )


@pytest.mark.parametrize("operation", ["Subtract", "Insert"])
def test_mirrored_sheet_cut_uses_reflected_contour_order(operation):
    code = box(hi=(12, 16, 0)) + box("tool", "PEC", (3, 3, 0), (9, 13, 0))
    code += _reflect_pair() + CUT.replace("Subtract", operation)
    pts = picked(code, ("Endpoint", 11), ("Midpoint", 12))
    np.testing.assert_allclose(pts, [(-3, 13, 0), (-6, 3, 0)], atol=1e-11)


def test_mirrored_solid_stamp_preserves_the_cut_rim_ids():
    code = STOCK + box("tool", "PEC", (3, 3, 3), (9, 13, 23))
    code += _reflect_pair() + CUT.replace("Subtract", "Imprint")
    pts = picked(code, ("Endpoint", 18), ("Midpoint", 28), ("Centerpoint", 13))
    np.testing.assert_allclose(pts, [(-3, 3, 20), (-9, 8, 20), (-6, 8, 20)], atol=1e-11)


@pytest.mark.parametrize(
    "normal,reflect_both,face,y",
    [("1,0,0", False, 3, 3), ("0,1,0", False, 9, 13), ("1,0,0", True, 3, 13)],
)
def test_reflected_sheet_touching_an_outer_edge(normal, reflect_both, face, y):
    code = STOCK + box("tool", "PEC", (0, 3, 20), (9, 13, 20))
    code += transform(f'.Origin "ShapeCenter"\n.PlaneNormal {normal}', "Mirror", "part:tool")
    if reflect_both:
        code += _reflect_pair()
    code += CUT.replace("Subtract", "Imprint") + 'Solid.Delete "part:tool"\n'
    np.testing.assert_allclose(picked(code, ("Endpoint", 16)), [(0, y, 20)], atol=1e-11)
    code += f'Pick.PickFaceFromId "part:body",{face}\n'
    pad = model(code + body("Extrude", '.Mode "Picks"\n.Height ".25"', "pad")).solids["part:pad"]
    assert pad.volume * 1e9 == pytest.approx(22.5)
    assert pad.centre[0] * 1000 == pytest.approx(-4.5 if reflect_both else 4.5)


@pytest.mark.parametrize("reflected", ["part:body", "part:tool"])
def test_mirroring_a_single_brick_about_its_centre_before_cut(reflected):
    # Reflecting either object in its own mid-plane leaves the dimensions
    # unchanged. The tool's edge numbering follows its own handedness.
    code = box(lo=(-2, -4, -1), hi=(13, 15, 20)) + box("tool", "Vacuum", (10, 2, 7), (14, 6, 11))
    code += transform('.Origin "ShapeCenter"\n.PlaneNormal 0,1,0', "Mirror", reflected) + CUT
    points = picked(code, ("Endpoint", 17), ("Midpoint", 27), ("Midpoint", 28), ("Endpoint", 20))
    edge28 = (11.5, 6, 7) if reflected == "part:tool" else (13, 4, 7)
    np.testing.assert_allclose(points, [(13, 6, 11), (13, 6, 9), edge28, (13, 2, 7)])
    cap = model(code + 'Pick.PickFaceFromId "part:body",14\n' + body("Extrude", '.Mode "Picks"\n.Height ".5"', "cap"))
    assert cap.solids["part:cap"].volume * 1e9 == pytest.approx(6)


@pytest.mark.parametrize("x,y,z", [(2, 2, 2), (1.2, 1.8, 2.5)])
def test_scale_stock_and_tool_then_pick_cut_and_extrude(x, y, z):
    controls = f'.Origin "Free"\n.Center "0","0","0"\n.ScaleFactor "{x}","{y}","{z}"'
    code = STOCK + NOTCH + transform(controls, "Scale") + transform(controls, "Scale", "part:tool") + CUT
    np.testing.assert_allclose(
        picked(code, ("Endpoint", 21), ("Midpoint", 28)),
        [(3 * x, 3 * y, 20 * z), (3 * x, 3 * y, 11.5 * z)],
    )
    cap = model(code + 'Pick.PickFaceFromId "part:body",12\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap"))
    assert cap.solids["part:cap"].volume * 1e9 == pytest.approx(117 * x * y)


def test_stretch_of_edited_brick_preserves_corner_numbers():
    code = (
        STOCK
        + """Pick.PickFaceFromId "part:body",1
With LocalModification
 .Reset
 .Name "part:body"
 .OffsetSelectedFaces "2"
End With
"""
    )
    extra = transform('.Origin "Free"\n.Center "0","0","0"\n.ScaleFactor "1.2","1.8","2.5"', "Scale")
    refs = [("Endpoint", i) for i in range(1, 9)]
    np.testing.assert_allclose(picked(code + extra, *refs), picked(code, *refs) * [1.2, 1.8, 2.5])


def test_pick_on_coplanar_union():
    code = STOCK + box("tool", "Vacuum", (-3, 0, 0), (9, 16, 20)) + CUT.replace("Subtract", "Add")
    points = picked(code, ("Midpoint", 25), ("Centerpoint", 14), ("Endpoint", 4))
    np.testing.assert_allclose(points, [(4.5, 16, 20), (4.5, 0, 10), (-3, 0, 20)], atol=1e-11)


def test_new_and_original_ends_of_a_blind_drill():
    points = picked(STOCK + drill(lower=17) + CUT, ("Endpoint", 1), ("Endpoint", 11), ("Midpoint", 1), ("Midpoint", 15))
    np.testing.assert_allclose(points, [(8, 8, 17), (4, 8, 20), (4, 8, 17), (8, 8, 20)])


def test_through_drill_and_two_independent_cuts():
    code = STOCK + drill(9) + CUT
    pts = picked(code, ("Endpoint", 11), ("Endpoint", 12), ("Midpoint", 15), ("Midpoint", 16))
    np.testing.assert_allclose(pts, [(7, 8, 0), (7, 8, 20), (11, 8, 0), (11, 8, 20)], atol=1e-11)
    pts = picked(code + drill(3) + CUT, ("Endpoint", 13), ("Endpoint", 16), ("Midpoint", 17), ("Midpoint", 20))
    np.testing.assert_allclose(pts, [(7, 8, 0), (1, 8, 20), (11, 8, 0), (5, 8, 20)], atol=1e-11)


def test_intersection_uses_cst_ids_on_both_new_ends():
    code = STOCK + box("tool", "Vacuum", (-3, 3, 3), (15, 13, 17)) + CUT.replace("Subtract", "Intersect")
    pts = picked(code, ("Endpoint", 1), ("Endpoint", 6), ("Centerpoint", 8), ("Centerpoint", 9))
    np.testing.assert_allclose(pts, [(0, 13, 17), (12, 3, 3), (0, 8, 10), (12, 8, 10)], atol=1e-11)


def _oblique_cut(tool, angles):
    controls = f'.Origin "Free"\n.Center "7","9","11"\n.Angle {angles}'
    return box(hi=(14, 18, 22)) + tool + transform(controls, "Rotate", "part:tool") + CUT


def test_oblique_slot_projects_tool_corners_onto_stock():
    code = _oblique_cut(box("tool", "Vacuum", (6, 8, -5), (9, 11, 27)), '"3","-7","0"')
    pts = picked(code, ("Endpoint", 17), ("Midpoint", 25), ("Centerpoint", 14))
    np.testing.assert_allclose(
        pts,
        [(7.6696068568, 10.4298315101, 22), (6.1583291595, 10.4249982112, 22), (9.0166480293, 9.5071348697, 11)],
        rtol=0,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "angles,start,middle",
    [
        ('"11","0","33"', (6.8346065302, 9.5565740754, 0), (7.1653934698, 8.4434259246, 22)),
        ('"-4","5","179"', (8.4177981336, 7.1993846155, 0), (5.5822018664, 10.8006153845, 22)),
    ],
)
def test_elliptical_rims_follow_drill_tilt_and_spin(angles, start, middle):
    tool = body(
        "Cylinder", '.Axis "z"\n.OuterRadius "1.5"\n.Xcenter "7"\n.Ycenter "9"\n.Zrange "-5","27"', "tool", "Vacuum"
    )
    pts = picked(_oblique_cut(tool, angles), ("Endpoint", 11), ("Midpoint", 16))
    np.testing.assert_allclose(pts, [start, middle], rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    "axis,rotation,expected",
    [
        ("x", "0,0,-7", (8, -2.9972961381, 0)),
        ("x", "0,0,7", (8, -1.0327431637, 0)),
        ("y", "-7,0,0", (0, 8, 1.0327431637)),
        ("y", "7,0,0", (0, 8, 2.9972961381)),
        ("z", "-7,0,0", (0, -2.9972961381, -8)),
        ("z", "7,0,0", (0, -1.0327431637, -8)),
    ],
)
def test_rim_equidistant_from_original_seam(axis, rotation, expected):
    code = box(lo=(-8,) * 3, hi=(8,) * 3)
    code += body("Cylinder", f'.Axis "{axis}"\n.OuterRadius "2"\n.{axis}range "-12","12"', "tool", "Vacuum")
    code += transform(f'.Origin "Free"\n.Center "0","0","0"\n.Angle {rotation}', "Rotate", "part:tool")
    np.testing.assert_allclose(picked(code + CUT, ("Endpoint", 11))[0], expected, rtol=0, atol=1e-8)


def test_split_keeps_the_correct_component_for_a_material_change():
    def piece(name, x):
        return box(name, "A", (x, 0, 0), (x + 2, 2, 2))

    code = piece("body", 5) + piece("tool", 0) + CUT.replace("Subtract", "Add")
    code += piece("tool", 9) + CUT.replace("Subtract", "Add")
    m = model(code + 'Solid.SplitShape "body","part"\nSolid.ChangeMaterial "part:body_1","PEC"')
    assert [s.centre[0] for s in m.solids.values()] == pytest.approx([0.006, 0.001, 0.010])
    assert m.material_at((0.001, 0.001, 0.001)) == "PEC"


def test_split_order_follows_saved_vertices_even_without_numeric_lineage():
    from gprMax.toolboxes.cst.saved_picks import Selection, split_order
    from gprMax.toolboxes.cst.topology import box as cad_box

    pieces = [cad_box(np.array([x, 0, 0]), np.array([x + 2, 2, 2])).shape for x in (0, 5, 9)]
    refs = {
        ("part:body", "Vertex", index): [Selection(np.array([[x, 2, 0]]), number=n)]
        for n, (index, x) in enumerate(((24, 5), (16, 0), (8, 9)), 1)
    }
    assert split_order(pieces, "part:body", refs) == [1, 0, 2]
    assert split_order(pieces, "part:other", refs) is None
    refs["part:body", "Vertex", 16][0].boundary[0, 0] = 5
    assert split_order(pieces, "part:body", refs) is None


def test_unknown_kernel_split_refuses_id_but_accepts_coordinates(monkeypatch):
    from gprMax.toolboxes.cst import brick_picks

    monkeypatch.setattr(brick_picks, "incidence", lambda *args: ("unrecognised", []))
    code = STOCK + NOTCH + CUT
    with pytest.raises(ValueError, match="Unresolved CST vertex ID"):
        picked(code, ("Endpoint", 21))
    m = model(
        code + 'Pick.PickFaceFromPoint "part:body","7","7","3"\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap")
    )
    assert m.solids["part:cap"].volume * 1e9 == pytest.approx(117)


def _saved_corner(tmp_path, *, step=1, name="part:body", z=3, version=3300):
    """A reduced Model.bwc with the four sides of the notch floor and two additional picks."""
    from tests.toolboxes.test_cst import _project, _record

    source = _project(
        tmp_path,
        STOCK
        + NOTCH
        + CUT
        + """
Pick.NextPickToDatabase "1"
Pick.PickEndpointFromId "part:body","89"
Pick.NextPickToDatabase "2"
Pick.PickMidpointFromId "part:body","97"
Pick.PickFaceFromId "part:body","76"
"""
        + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap"),
    )
    records = [
        "face $-1 -1 -1 $-1 $-1 $1 $-1 $-1 $2 forward single F F",
        "loop $-1 -1 -1 $-1 $-1 $3 $0 F unknown",
        f"plane-surface $-1 -1 -1 $-1 0 0 {z} 0 0 1 1 0 0 forward_v I I I I",
    ]
    for i, (x, y) in enumerate(((3, 3), (12, 3), (12, 16), (3, 16))):
        offset = len(records)
        following = 3 + 5 * ((i + 1) % 4)
        records.extend(
            [
                f"coedge $-1 -1 -1 $-1 ${following} $-1 $-1 ${offset + 1} forward $1 $-1",
                f"edge $-1 -1 -1 $-1 ${offset + 2} 0 ${following + 2} 1 ${offset} ${offset + 4} forward",
                f"vertex $-1 -1 -1 $-1 ${offset + 1} ${offset + 3}",
                f"point $-1 -1 -1 $-1 {x} {y} {z}",
                "straight-curve $-1 -1 -1 $-1 0 0 0 1 0 0 1 I I",
            ]
        )
    attr = "name_attrib-gen-attrib" if version >= 2900 else "named_attribute-st-attrib"
    for owner, n in ((5, 89), (4, 97), (0, 76)):
        records.append(f"{attr} $-1 -1 $-1 $-1 ${owner} @{len(name) + 1} n{name}")
        for label, value in (("backwd_id", n), ("backwd_blockNumber", step)):
            records.append(
                f"integer_attrib-name_attrib-gen-attrib $-1 -1 $-1 $-1 ${owner} @{len(label)} {label} {value}"
            )
    scale = "1 1e-6 1e-10\nT\n" if version >= 2900 else "1000 1e-6 1e-10\n"
    data = f"{version} 0 1 0\nTest\n{scale}" + "".join(record + " #\n" for record in records)
    if version == 3200:
        # Wrapping a logical record must not shift later vertex and edge IDs.
        data = data.replace("straight-curve $-1", "straight-curve\n $-1", 1)
    source.write_bytes(_record(b"Model/3D/Model.bwc", data.encode("ascii"), 8) + source.read_bytes())
    return source


@pytest.mark.parametrize("version", [2300, 2400, 2900, 3000, 3100, 3200, 3300, 3400, 3500])
def test_saved_picks_bind_only_to_the_rebuilt_topology(tmp_path, version):
    from gprMax.toolboxes.cst import read_geometry

    m = read_geometry(_saved_corner(tmp_path, version=version))
    assert m.parameters["xp(1)"] == pytest.approx(3)
    assert m.parameters["xp(2)"] == pytest.approx(7.5)
    assert m.solids["part:cap"].volume * 1e9 == pytest.approx(117)


@pytest.mark.parametrize("invalid", [dict(step=2), dict(name="part:other"), dict(z=4)])
def test_saved_pick_never_matches_a_different_body_step_or_geometry(tmp_path, invalid):
    from gprMax.toolboxes.cst import read_geometry

    with pytest.raises(ValueError, match="Unresolved CST vertex ID 89"):
        read_geometry(_saved_corner(tmp_path, **invalid))


def test_saved_half_circle_matches_two_quarters_without_changing_topology():
    from gprMax.cad import occ
    from gprMax.toolboxes.cst.saved_picks import Selection, _segment, recover
    from gprMax.toolboxes.cst.topology import Body, centre

    stock = box(lo=(-5, -2, -1), hi=(4, 2, 3))
    end = body("Cylinder", '.Axis "z"\n.OuterRadius "2"\n.Xcenter "4"\n.Zrange "-2","3"', "end")
    shape = model(stock + end + 'Solid.Add "part:body","part:end"\n').solids["part:body"].cad().shape()
    result = Body(shape)
    original = list(occ.parts(shape, "Edge"))
    a, b, c, d = (-5, -2, 3), (4, -2, 3), (4, 2, 3), (-5, 2, 3)

    def face(tip):
        curves = _segment(a, (-0.5, -2, 3), b) + _segment(b, (tip, 0, 3), c)
        curves += _segment(c, (-0.5, 2, 3), d) + _segment(d, (-5, 0, 3), a)
        return Selection(np.array(curves))

    recover(result, "Face", 10, [face(5.9)])
    assert not result.faces
    recover(result, "Face", 10, [face(6)])
    assert centre(result.find("Face", 10))[2] == pytest.approx(3)
    assert all(a.IsEqual(b) for a, b in zip(occ.parts(shape, "Edge"), original, strict=True))


def test_saved_profile_unifies_only_the_matching_coplanar_faces():
    from gprMax.cad import occ
    from gprMax.toolboxes.cst.saved_picks import Selection, _boundary, recover
    from gprMax.toolboxes.cst.topology import Body

    # A segmented bottom edge leaves three side faces after extrusion.
    points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (4, 0, 0), (4, 1, 0), (0, 1, 0)]
    shape = occ.extrude(occ.face(occ.polygon(points)), np.array([0, 0, 3]))
    source = Body(shape)
    original = list(occ.parts(shape, "Face"))
    assert len(original) == 8

    def side(width):
        face = occ.face(occ.polygon([(0, 0, 0), (width, 0, 0), (width, 0, 3), (0, 0, 3)]))
        return Selection(_boundary(face, "Face"))

    recover(source, "Face", 75, [side(3.9)])
    assert not source.profiles
    recover(source, "Face", 75, [side(4)])
    assert occ.properties(source.profile(75), 2)[0] == pytest.approx(12)
    assert 75 not in source.faces
    assert all(a.IsEqual(b) for a, b in zip(occ.parts(shape, "Face"), original, strict=True))


def test_disabled_history_caption_keeps_saved_selections_in_step(tmp_path):
    from gprMax.toolboxes.cst.archive import read_history
    from gprMax.toolboxes.cst.project import parse_project

    refs = {}
    params, history = read_history(_saved_corner(tmp_path, step=3), picks=refs)
    history["history"].insert(0, dict(type="vba", code=["''@ disabled operation", "'With Port", "'End With"]))
    result = parse_project(params, history, saved_picks=refs, geometry_only=True)
    assert result.solids["part:cap"].volume * 1e9 == pytest.approx(117)
