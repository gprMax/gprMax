"""Remeasurement of CST face edits in global and local working frames."""

import numpy as np
import pytest

from tests.toolboxes._cst_models import CYLINDER, body, box, model, transform

pytest.importorskip("OCP")

BLOCK = box(lo=(-2, -4, -1), hi=(3, 4, 6))
TILT = """WCS.ActivateWCS "local"
WCS.MoveWCS "global","3","4","5"
WCS.RotateWCS "w","30"
WCS.RotateWCS "u","45"
"""


def local(indices, settings, name="part:body"):
    picks = "".join(f'Pick.PickFaceFromId "{name}","{i}"\n' for i in indices)
    return (
        picks
        + f'''
With LocalModification
 .Reset
 .Name "{name}"
 {settings}
End With
'''
    )


@pytest.mark.parametrize(
    "index,axis,origin,distance,expected",
    [
        (1, "Z", 6, 9, [-1, 9]),
        (1, "W", -3, 2, [-1, 11]),
        (2, "W", -1, 4, [4, 6]),
        (1, "Z", 10, 1, [-3, -1]),
        (2, "Z", -5, 6, [6, 10]),
        (2, "Z", 5, -3, [-9, 6]),
    ],
)
def test_signed_plane_distance_and_inversion(index, axis, origin, distance, expected):
    settings = f'''
.SetReferencePoint "2","2","{origin}"
.SetPlaneDirection "{axis}"
.DefineConstraintSelectedFacePlaneDistance "{distance}"'''
    s = model(BLOCK + local([index], settings)).solids["part:body"]
    assert np.array([s.lo[2], s.hi[2]]) * 1000 == pytest.approx(expected)
    assert s.volume * 1e9 == pytest.approx(40 * (expected[1] - expected[0]))


@pytest.mark.parametrize(
    "axis,change",
    [
        ("X", 5.196152423),
        ("U", 5.196152423),
        ("Y", -1.060660172),
        ("V", -1.060660172),
        ("Z", 0.707106781),
        ("W", 0.707106781),
    ],
)
def test_tilted_plane_distance_and_detach(axis, change):
    fields = f'''
.SetReferencePoint "-1","2","3"
.SetPlaneDirection "{axis}"
.SetRepalceAttribute "True"
.DefineConstraintSelectedFacePlaneDistance "5"'''
    detach = local([], '.SetFaceID "6"\n.DeleteFacePlaneDistanceConstraint "0"')
    s = model(BLOCK + TILT + local([6], fields) + detach).solids["part:body"]
    assert s.hi[0] * 1000 == pytest.approx(3 + change)


@pytest.mark.parametrize(
    "index,picked,volume",
    [
        (1, False, 240),
        (3, False, 175),
        (4, False, 336),
        (1, True, 360),
        (3, True, 315),
        (4, True, 392),
    ],
)
def test_point_distance(index, picked, volume):
    cmd = BLOCK + ('Pick.PickPointFromCoordinates "1","0","3"\n' if picked else "")
    fields = f'.SetBasePoint "{picked}","2","4","0"\n.DefineConstraintSelectedFacePointDistance "5"'
    s = model(cmd + local([index], fields)).solids["part:body"]
    assert s.volume * 1e9 == pytest.approx(volume)


def test_missing_point_and_invalid_plane():
    with pytest.raises(ValueError, match="No CST point"):
        model(BLOCK + local([1], '.SetBasePoint "True","2","4","0"\n.DefineConstraintSelectedFacePointDistance "5"'))
    with pytest.raises(ValueError, match="principal direction"):
        model(
            BLOCK
            + local(
                [1],
                '.SetReferencePoint "0","0","6"\n.SetPlaneDirection "normal"\n.DefineConstraintSelectedFacePlaneDistance "5"',
            )
        )


def test_change_wall_and_both_caps_then_pick_again():
    cmd = body("Cylinder", CYLINDER) + local([1, 2, 3, 4], '.OffsetSelectedFaces ".25"')
    cmd += local([4], '.DefineConstraintSelectedFaceRadius "1.25"')
    cmd += transform('.Vector "0","0","2"', "Translate")
    cmd += 'Pick.PickFaceFromId "part:body",3\n' + body("Extrude", '.Height "1"\n.Mode "Picks"', "ring")
    scene = model(cmd)
    section = np.pi * (3.25**2 - 1.25**2)
    assert scene.solids["part:body"].volume * 1e9 == pytest.approx(section * 6.5)
    assert scene.solids["part:ring"].volume * 1e9 == pytest.approx(section)
    assert scene.solids["part:ring"].lo[2] * 1000 == pytest.approx(8.25)


def test_cone_cap_extends_sloped_wall():
    code = body("Cone", '.Axis "z"\n.Zrange "0","5"\n.BottomRadius "3"\n.TopRadius "2"')
    code += local([3], '.MoveSelectedFaces "2","3","1"')
    scene = model(code)
    assert scene.solids["part:body"].volume * 1e9 == pytest.approx(np.pi * 2 * (3**2 + 3 * 1.8 + 1.8**2))


def endpoint(code, index):
    command = (
        f'Pick.PickEndpointFromId "part:body","{index}"\nWCS.AlignWCSWithSelected "Point"\nAnchorpoint.Store "end"\n'
    )
    return np.array(model(code + command).anchor_points["end"].origin) * 1000


@pytest.mark.parametrize("steps,point", [(0, [3, 4, 6.4]), (1, [3, -4, -1]), (2, [3, -4, -1])])
def test_face_edit_vertex_numbering(steps, point):
    direct = 'Pick.PickFaceFromId "part:body",1\nSolid.OffsetSelectedFaces ".4"\n'
    edit = local([1], '.OffsetSelectedFaces ".4"')
    code = BLOCK + (edit * steps if steps else direct)
    assert endpoint(code, 2) == pytest.approx(point)
    if steps == 2:
        assert endpoint(code, 1) == pytest.approx([3, 4, -1])


@pytest.mark.parametrize(
    "reflections,first",
    [
        ("00", (3, 4, -1)),
        ("01", (-3, -4, -1)),
        ("10", (3, -4, 6.5)),
        ("11", (-3, 4, 6.5)),
        ("1000", (3, -4, 7)),
        ("010000", (3, 4, -1)),
        ("001001", (-3, 4, 7.5)),
    ],
)
def test_local_edit_vertex_numbers_remember_earlier_reflection(reflections, first):
    code = BLOCK
    reflected = "0"
    for current in reflections:
        if current != reflected:
            code += transform('.Origin "Free"\n.Center 0,0,0\n.PlaneNormal 1,0,0', "Mirror")
            reflected = current
        code += local([1], '.OffsetSelectedFaces ".25"')
    assert endpoint(code, 1) == pytest.approx(first)


@pytest.mark.parametrize(
    "index,base,amount,expected", [(1, (2, 2, 10), 7, 17), (1, (2, 2, 3), -1, 2), (2, (2, 2, -3), 4, -7)]
)
def test_point_distance_is_signed_along_normal(index, base, amount, expected):
    coords = ",".join(f'"{v}"' for v in base)
    s = model(
        BLOCK + local([index], f'.SetBasePoint "False",{coords}\n.DefineConstraintSelectedFacePointDistance "{amount}"')
    ).solids["part:body"]
    assert (s.hi if index == 1 else s.lo)[2] * 1000 == pytest.approx(expected)


@pytest.mark.parametrize(
    "wall,point1,point3",
    [
        (2, [1, 0, 0], [-2, 0.1, 6]),
        (4, [0, 0.1, 0], [3, 0, 6]),
    ],
)
def test_translate_walls_preserves_independent_bore_and_ends(wall, point1, point3):
    code = body("Cylinder", CYLINDER) + local([wall], '.MoveSelectedFaces "1",".1",".2"')
    s = model(code).solids["part:body"]
    assert s.volume * 1e9 == pytest.approx(np.pi * (3**2 - 1**2) * 6)
    assert endpoint(code, 1) == pytest.approx(point1)
    assert endpoint(code, 3) == pytest.approx(point3)


def test_translating_tapered_wall_keeps_fixed_cap_planes():
    code = body("Cone", '.Axis "z"\n.Zrange "-1","6"\n.BottomRadius "3"\n.TopRadius "1.5"')
    s = model(code + local([2], '.MoveSelectedFaces "1",".1",".2"')).solids["part:body"]
    assert s.volume * 1e9 == pytest.approx(119.73509, rel=1e-5)
    assert np.array(s.lo) * 1000 == pytest.approx([-2.042857143, -2.942857143, -1])
    assert np.array(s.hi) * 1000 == pytest.approx([4.042857143, 3.142857143, 6])


@pytest.mark.parametrize("command", ['Solid.BlendEdge ".8"', 'Solid.ChamferEdge ".8","45","False","1"'])
def test_first_fillet_and_chamfer_have_new_pick_numbers(command):
    code = BLOCK + 'Pick.PickEdgeFromId "part:body",1,1\n' + command + "\n"
    assert endpoint(code, 9) == pytest.approx([3, 4, 5.2])
    assert endpoint(code, 11) == pytest.approx([2.2, -4, 6])
    after = model(code + 'Pick.PickFaceFromId "part:body",9\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap"))
    assert after.solids["part:cap"].volume * 1e9 == pytest.approx(4.2 * 8)
    with pytest.raises(ValueError, match="face ID 1"):
        model(code + 'Pick.PickFaceFromId "part:body",1\nWCS.AlignWCSWithSelected "Face"')


@pytest.mark.parametrize(
    "method,consider,face,volume",
    [
        ("blend", False, 9, 287.3012475),
        ("blend", True, 9, 288.9012475),
        ("blend", False, 6, 291.3012475),
        ("blend", True, 6, 292.9012475),
        ("blend", True, 7, 281.80721),
        ("blend", False, 8, 287.61691),
        ("chamfer", True, 9, 285.59),
        ("chamfer", False, 9, 285.59),
        ("chamfer", False, 7, 279.20274),
    ],
)
def test_edit_after_edge_treatment(method, consider, face, volume):
    op = 'Solid.BlendEdge ".8"' if method == "blend" else 'Solid.ChamferEdge ".8","45","False","1"'
    code = BLOCK + 'Pick.PickEdgeFromId "part:body",1,1\n' + op + "\n"
    code += local([face], f'.SetConsiderBlends "{consider}"\n.OffsetSelectedFaces ".25"')
    assert model(code).solids["part:body"].volume * 1e9 == pytest.approx(volume, rel=1e-6)


def test_uniform_scaling_changes_the_radius_of_a_refitted_fillet():
    code = BLOCK + 'Pick.PickEdgeFromId "part:body",1,1\nSolid.BlendEdge ".8"\n'
    code += transform('.Origin "Free"\n.Center "0","0","0"\n.ScaleFactor "1.5","1.5","1.5"', "Scale")
    code += local([9], '.SetConsiderBlends "True"\n.OffsetSelectedFaces ".25"')
    result = model(code).solids["part:body"]
    assert result.volume * 1e9 == pytest.approx(7.5 * 12 * 10.75 - (1 - np.pi / 4) * 1.2**2 * 12)


@pytest.mark.parametrize(
    "kind,fields,radius_squared",
    [
        ("Cylinder", CYLINDER, 8),
        ("Cylinder", CYLINDER.replace('Radius "1"', 'Radius "0"'), 9),
        ("Cone", '.Axis "z"\n.Zrange "-1","6"\n.BottomRadius "3"\n.TopRadius "1.5"', 2.25),
    ],
)
@pytest.mark.parametrize("mirrored", [False, True])
def test_stretched_curved_surface_keeps_planar_cap_and_hole(kind, fields, radius_squared, mirrored):
    code = body(kind, fields)
    if mirrored:
        code += transform('.Origin "Free"\n.Center "0","0","0"\n.PlaneNormal "0","0","1"', "Mirror")
    code += transform('.Origin "Free"\n.Center "0","0","0"\n.ScaleFactor "2","3","1"', "Scale")
    code += 'Pick.PickFaceFromId "part:body",3\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap")
    cap = model(code).solids["part:cap"]
    assert cap.volume * 1e9 == pytest.approx(np.pi * 6 * radius_squared)
    assert cap.centre[2] * 1000 == pytest.approx(-6.5 if mirrored else 6.5)


@pytest.mark.parametrize(
    "mode,vertex,position,top",
    [
        ("solid", 14, [2.2, -4, 6], [2.2, 4, 6.28]),
        ("local", 12, [2.2, -4, 6], [-2, -4, 6.28]),
        ("refit", 1, [3, 4, 5.48], [-2, -4, 6.28]),
    ],
)
def test_follow_up_picks_after_moving_a_plane_adjacent_to_a_blend(mode, vertex, position, top):
    code = BLOCK + 'Pick.PickEdgeFromId "part:body",1,1\nSolid.BlendEdge ".8"\n'
    if mode == "solid":
        code += 'Pick.PickFaceFromId "part:body",9\nSolid.OffsetSelectedFaces ".28"\n'
    else:
        code += local([9], f'.SetConsiderBlends "{mode == "refit"}"\n.OffsetSelectedFaces ".28"')
    assert endpoint(code, vertex) == pytest.approx(position)
    assert endpoint(code, 10) == pytest.approx(top)
    if mode != "refit":
        index = 21 if mode == "solid" else 19
        code += (
            f'Pick.PickMidpointFromId "part:body",{index}\nWCS.AlignWCSWithSelected "Point"\nAnchorpoint.Store "step"'
        )
        assert np.array(model(code).anchor_points["step"].origin) * 1000 == pytest.approx([2.2, 4, 6.14])


@pytest.mark.parametrize(
    "before,after,corner,edge",
    [
        (True, False, [2, -4, -0.72], [-0.1, 4, 6]),
        (False, True, [2, -4, 6], [-3, -4, 2.24]),
        (True, True, [2, 4, 6], [-0.1, -4, 6]),
    ],
)
def test_mirror_order_changes_picks_after_a_local_edit(before, after, corner, edge):
    code = BLOCK
    if before:
        code += transform('.Origin "Free"\n.Center 0,0,0\n.PlaneNormal 1,0,0', "Mirror")
    code += 'Pick.PickEdgeFromId "part:body",1,1\nSolid.BlendEdge ".8"\n'
    if after:
        plane = "0,1,0" if before else "1,0,0"
        code += transform(f'.Origin "Free"\n.Center 0,0,0\n.PlaneNormal {plane}', "Mirror")
    code += local([2], '.SetConsiderBlends "False"\n.OffsetSelectedFaces "-.28"')
    assert endpoint(code, 8) == pytest.approx(corner)
    code += 'Pick.PickMidpointFromId "part:body",16\nWCS.AlignWCSWithSelected "Point"\nAnchorpoint.Store "edge"'
    assert np.array(model(code).anchor_points["edge"].origin) * 1000 == pytest.approx(edge)


@pytest.mark.parametrize("offset", [-0.28, 0.28])
def test_normal_offset_of_chamfer_renumbers_the_trimmed_edges(offset):
    code = BLOCK + 'Pick.PickEdgeFromId "part:body",1,1\nSolid.ChamferEdge ".8","45","False","1"\n'
    code += local([7], f'.OffsetSelectedFaces "{offset}"')
    assert endpoint(code, 10) == pytest.approx([2.2 + np.sqrt(2) * offset, -4, 6])
    assert endpoint(code, 1) == pytest.approx([3, 4, 5.2 + np.sqrt(2) * offset])


@pytest.mark.parametrize("face,switch", [(1, False), (1, True), (6, False), (6, True)])
@pytest.mark.parametrize("angle", [30, 51.25, 63])
def test_angled_chamfer_measures_depth_on_the_reference_face(face, switch, angle):
    code = BLOCK + 'Pick.PickEdgeFromId "part:body",1,1\n'
    code += f'Solid.ChamferEdge ".8","{angle}","{switch}","{face}"\n'
    dx, dz = 0.8, 0.8 * np.tan(np.radians(angle))
    if (face == 6) != switch:
        dx, dz = dz, dx
    assert endpoint(code, 11) == pytest.approx([3 - dx, -4, 6])
    assert endpoint(code, 9) == pytest.approx([3, 4, 6 - dz])
    assert model(code).solids["part:body"].volume * 1e9 == pytest.approx(280 - 4 * dx * dz)


def test_chamfer_the_top_rim_and_pick_its_reduced_face():
    picks = "".join(f'Pick.PickEdgeFromId "part:body",{i},{i}\n' for i in range(1, 5))
    code = BLOCK + picks + 'Solid.ChamferEdge ".8","30","False","1"\n'
    code += 'Pick.PickFaceFromPoint "part:body",0,0,6\n'
    cap = model(code + body("Extrude", '.Mode "Picks"\n.Height ".5"', "cap")).solids["part:cap"]
    assert cap.volume * 1e9 == pytest.approx((5 - 1.6) * (8 - 1.6) * 0.5)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("amount,expected", [(0.3, 280 - 4 * (0.8 - np.sqrt(2) * 0.3)**2), (1, 280)])
def test_inverted_face_removal_on_chamfer(mirror, amount, expected):
    from gprMax.cad import occ

    code = BLOCK + 'Pick.PickEdgeFromId "part:body",1,1\nSolid.ChamferEdge ".8","45","False","1"\n'
    if mirror:
        code += transform('.Origin "Free"\n.Center 0,0,0\n.PlaneNormal 1,1,1', "Mirror")
    code += local([7], f'.EnableInvertedFaceRemoval "True"\n.OffsetSelectedFaces "{amount}"')
    solid = model(code).solids["part:body"]
    assert solid.volume * 1e9 == pytest.approx(expected)
    assert len(list(occ.parts(solid.cad().shape(), "Face"))) == (6 if amount == 1 else 7)


@pytest.mark.parametrize("ids", [[1, 6], [6, 1]])
def test_inverted_face_removal_intersects_all_moved_planes_together(ids):
    code = BLOCK + 'Pick.PickEdgeFromId "part:body",1,1\nSolid.ChamferEdge ".8","45","False","1"\n'
    edit = local(ids, '.EnableInvertedFaceRemoval "True"\n.OffsetSelectedFaces "-.5"')
    for index, point in [(1, "0,0,6"), (6, "3,0,0")]:
        edit = edit.replace(f'Pick.PickFaceFromId "part:body","{index}"', f'Pick.PickFaceFromPoint "part:body",{point}')
    solid = model(code + edit).solids["part:body"]
    assert solid.volume * 1e9 == pytest.approx(4.5 * 8 * 6.5)
    assert np.array(solid.hi) * 1000 == pytest.approx([2.5, 4, 5.5])


def test_ordinary_offset_with_inversion_removal_keeps_later_picks():
    code = BLOCK + local([2], '.EnableInvertedFaceRemoval "True"\n.OffsetSelectedFaces "7.1"')
    code += local([1], '.EnableInvertedFaceRemoval "True"\n.OffsetSelectedFaces "1"')
    solid = model(code).solids["part:body"]
    assert np.array([solid.lo[2], solid.hi[2]]) * 1000 == pytest.approx([-8.1, 7])


@pytest.mark.parametrize("operation,z,amount", [("Add", 7, -2), ("Add", 7, -1), ("Subtract", 5, 2)])
@pytest.mark.parametrize("annular", [False, True])
def test_removal_stops_at_surrounding_plane(operation, z, amount, annular):
    from gprMax.cad import occ

    if annular:
        fields = CYLINDER.replace('"3"', '"1.5"').replace('"0", "6"', f'"{min(z, 6)}", "7"')
        code = BLOCK + body("Cylinder", fields, "step")
    else:
        code = BLOCK + box("step", lo=(-1, -2, min(z, 6)), hi=(1, 2, 7))
    code += f'Solid.{operation} "part:body","part:step"\n'
    code += f'Pick.PickFaceFromPoint "part:body",{1.2 if annular else 0},0,{z}\n'
    code += local([], f'.EnableInvertedFaceRemoval "True"\n.OffsetSelectedFaces "{amount}"')
    solid = model(code).solids["part:body"]
    assert solid.volume * 1e9 == pytest.approx(280)
    assert len(list(occ.parts(solid.cad().shape(), "Face"))) == 6


def test_removal_rejects_an_inside_out_solid():
    with pytest.raises(ValueError, match="leave no solid"):
        model(BLOCK + local([1], '.EnableInvertedFaceRemoval "True"\n.OffsetSelectedFaces "-8"'))
