"""Working axes measured with WCS.GetOrigin, GetUVector and GetNormal in CST 2024.5."""

import numpy as np
import pytest

from tests.toolboxes._cst_models import body, box, model, transform

pytest.importorskip("OCP")


def sample(code, mode, index, origin=(0, 0, 0), tilt=False):
    x, y, z = origin
    code += f'WCS.AlignWCSWithGlobalCoordinates\nWCS.MoveWCS "global","{x}","{y}","{z}"\n'
    if tilt:
        code += 'WCS.RotateWCS "v","20"\nWCS.RotateWCS "w","25"\n'
    if mode == "Face":
        code += f'Pick.PickFaceFromId "part:body","{index}"\n'
    else:
        code += f'Pick.PickEdgeFromId "part:body","{index}","0"\n'
    code += f'WCS.AlignWCSWithSelected "{mode}"\n'
    for i, point in enumerate(["0,0,0", "1,0,0", "0,0,1"]):
        code += f'Pick.NextPickToDatabase "{i}"\nPick.PickPointFromCoordinates {point}\n'
    params = model(code).parameters
    positions = np.array([[params[f"{a}p({i})"] for a in "xyz"] for i in range(3)])
    positions[1:] -= positions[0]
    return positions


CYL = body("Cylinder", '.Axis "z"\n.Xcenter "3"\n.Ycenter "4"\n.Zrange "1","7"\n.OuterRadius "3"')
TUBE = CYL.replace(".Create", '.InnerRadius "1"\n.Create')
RING = TUBE.replace('"1","7"', '"1","1"')
SPHERE = body("Sphere", '.CenterRadius "3"\n.Center "3","4","5"')
DOME = SPHERE.replace(".Create", '.TopRadius "2"\n.BottomRadius "1"\n.Create')
TORUS = body("Torus", '.Axis "z"\n.Xcenter "3"\n.Ycenter "4"\n.Zcenter "5"\n.OuterRadius "4"\n.InnerRadius "2"')
ELLIPSE = body("ECylinder", '.Axis "x"\n.Ycenter "4"\n.Zcenter "5"\n.Xrange "1","7"\n.Yradius "4"\n.Zradius "2"')
CONE = body("Cone", '.Axis "z"\n.Xcenter "3"\n.Ycenter "4"\n.Zrange "1","7"\n.BottomRadius "3"\n.TopRadius "2"')


@pytest.mark.parametrize(
    "shape,index,source,point,u,w",
    [
        (CYL, 2, (0, 0, 0), (1.2, 1.6, 1), (0.8, -0.6, 0), (-0.6, -0.8, 0)),
        (CYL, 2, (3, 4, 5), (3, 7, 5), (1, 0, 0), (0, 1, 0)),
        (TUBE, 4, (0, 0, 4), (2.4, 3.2, 4), (0.8, -0.6, 0), (0.6, 0.8, 0)),
        (CONE, 2, (3, 4, 4), (3, 4 + 90 / 37, 4 + 15 / 37), (1, 0, 0), np.array((0, 6, 1)) / np.sqrt(37)),
        (SPHERE, 1, (3, 4, 5), (6, 4, 5), (0, 0, -1), (1, 0, 0)),
        (DOME, 3, (3, 4, 9), (1, 4, 5 + np.sqrt(5)), (np.sqrt(5) / 3, 0, 2 / 3), (-2 / 3, 0, np.sqrt(5) / 3)),
        (TORUS, 1, (3, 4, 5), (5, 4, 5), (0, 0, 1), (-1, 0, 0)),
        (ELLIPSE, 1, (0, 0, 0), (1, 1.4410891897, 3.4627967388), (1, 0, 0), (0, -0.3842194287, -0.923241805)),
        (RING, 1, (0, 0, 0), (3, 4, 1), (1, 0, 0), (0, 0, -1)),
        (RING, 3, (0, 0, 0), (3, 4, 1), (1, 0, 0), (0, 0, 1)),
    ],
)
def test_curved_face_projection(shape, index, source, point, u, w):
    np.testing.assert_allclose(sample(shape, "Face", index, source), [point, u, w], atol=1e-7)


@pytest.mark.parametrize(
    "shape,index,point,u,w",
    [
        (CYL, 1, (0, 4, 1), (0, 1, 0), (0, 0, -1)),
        (CYL, 2, (0, 4, 7), (0, -1, 0), (0, 0, 1)),
        (TUBE, 1, (0, 4, 1), (0, -1, 0), (-1, 0, 0)),
        (TUBE, 2, (2, 4, 1), (0, -1, 0), (0, 0, -1)),
        (TUBE, 4, (2, 4, 7), (0, -1, 0), (1, 0, 0)),
        (RING, 1, (2, 4, 1), (0, 1, 0), (0, 0, 1)),
        (RING, 2, (0, 4, 1), (0, -1, 0), (0, 0, 1)),
        (DOME, 1, (3, 6, 5 + np.sqrt(5)), (1, 0, 0), (0, 2 / 3, np.sqrt(5) / 3)),
        (DOME, 2, (3, 3, 5 - np.sqrt(8)), (1, 0, 0), (0, -1 / 3, -np.sqrt(8) / 3)),
    ],
)
def test_adjacent_face_at_rim(shape, index, point, u, w):
    np.testing.assert_allclose(sample(shape, "EdgeCenter", index), [point, u, w], atol=1e-7)


def test_transformed_tube_and_non_global_previous_axes():
    moved = TUBE + transform('.Origin "Free"\n.Center "0","0","0"\n.Angle "0","0","90"', "Rotate")
    np.testing.assert_allclose(sample(moved, "EdgeCenter", 1), [(-4, 0, 1), (1, 0, 0), (0, -1, 0)], atol=1e-7)
    np.testing.assert_allclose(
        sample(CYL, "Face", 2, (7, 7, 5), True),
        [(5.4, 5.8, 5), (0.292273058, -0.389697411, -0.873334064), (0.8, 0.6, 0)],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        sample(CYL, "Edge", 1, (7, 7, 5), True),
        [(7, 7, 5), (0.6, -0.8, 0), (0.2236527756, 0.167739582, 0.960126486)],
        atol=1e-7,
    )
    with pytest.raises(ValueError, match="straight edge"):
        sample(CYL, "RotationEdge", 1)


ANCHOR = 'Anchorpoint.Define "pin","False","-2","4","3","0","1","0","0","0","1"\n'
LOCAL = """WCS.ActivateWCS "local"
WCS.MoveWCS "global","3","4","5"
WCS.RotateWCS "w","30"
WCS.RotateWCS "u","45"
"""


def test_store_reserved_port_anchor_in_waveguide_history():
    project = model('AnchorPoint.AllowOneTimePinNameUsage\nAnchorPoint.Store "Port Pins:port1"\n' + box())
    assert "Port Pins:port1" in project.anchor_points
    np.testing.assert_allclose(project.anchor_points["Port Pins:port1"].origin, [0, 0, 0])


def test_native_frame_matches_cst_local_move_and_anchor():
    from gprMax import CADGeometry

    project = model(LOCAL + 'WCS.MoveWCS "local",1,-2,4\nAnchorpoint.Store "fixture"\n' + box())
    saved = CADGeometry.WCS.from_frame(project.anchor_points["fixture"])
    frame = CADGeometry.WCS((0.003, 0.004, 0.005)).rotated("w", 30).rotated("u", 45).moved((0.001, -0.002, 0.004))
    np.testing.assert_allclose(frame.basis, saved.basis, atol=1e-14)
    np.testing.assert_allclose(frame.origin, saved.origin, atol=1e-14)
    placed = CADGeometry.box((0, 0, 0), (0.002, 0.004, 0.006), wcs=saved)
    source = project.solids["part:body"].cad()
    np.testing.assert_allclose(placed.bounds, source.bounds, rtol=0, atol=1e-12)
    assert placed.intersect(source).volume == pytest.approx(source.volume, abs=1e-17)


@pytest.mark.parametrize("case,native_case", [("slotted_board", "board"), ("trimmed_pad", "trimmed_pad")])
def test_native_cad_matches_cst_replay(case, native_case):
    from testing.other_codes.cst.geometry import cases, native_board

    native = getattr(native_board, native_case)()
    replay = model(getattr(cases, case)())
    assert native.keys() == replay.solids.keys()
    for key, shape in native.items():
        reference = replay.solids[key]
        assert shape.material_id == ("pec" if reference.material == "PEC" else reference.material)
        np.testing.assert_allclose(shape.bounds, reference.cad().bounds, rtol=0, atol=1e-12)
        assert shape.intersect(reference.cad()).volume == pytest.approx(reference.volume, abs=1e-17)


@pytest.mark.parametrize(
    "flag,global_mode,expected",
    [
        ("False", False, [-2, 4, 3]),
        ("True", False, [0.914395802, 3.61237244, 9.94974747]),
        ("True", True, [-2, 4, 3]),
    ],
)
def test_anchor_definition_uses_active_frame(flag, global_mode, expected):
    code = LOCAL + ('WCS.ActivateWCS "global"\n' if global_mode else "") + ANCHOR.replace("False", flag)
    location = np.array(model(code).anchor_points["pin"].origin) * 1000
    assert location == pytest.approx(expected, abs=1e-6)


def test_store_restore_anchor_after_folder_edits():
    cmd = (
        LOCAL
        + 'WCS.ActivateWCS "global"\n'
        + """
Anchorpoint.NewFolder "board"
Anchorpoint.Store "board:contact"
Anchorpoint.RenameFolder "board","pins"
Anchorpoint.Rename "pins:contact","bond"
Anchorpoint.DeleteFolder "pins"
WCS.AlignWCSWithGlobalCoordinates
Anchorpoint.Store "datum"
Anchorpoint.Delete "datum"
"""
    )
    frames = model(cmd).anchor_points
    assert list(frames) == ["bond"]
    assert frames["bond"].origin == pytest.approx((0.003, 0.004, 0.005))
    code = cmd + 'Anchorpoint.Restore "bond"\n' + ANCHOR + 'Anchorpoint.Restore "pin"\n' + box(hi=(2, 3, 4))
    item = model(code).solids["part:body"]
    assert item.lo == pytest.approx((-0.002, 0.004, 0.003))
    assert item.hi == pytest.approx((0.001, 0.008, 0.005))
    updated = model(code + 'Anchorpoint.UpdateToCurrentWCS "bond"').anchor_points
    assert updated["bond"] == updated["pin"]


@pytest.mark.parametrize("group,label", [("Anchorpoint", "pin"), ("Mixed", "anchorpoint$pin")])
@pytest.mark.parametrize(
    "op,fields,origin,u,w",
    [
        ("Translate", '.Vector "1","3","2"', [-1.487527987, 5.112372436, 6.535533906], [0, 0, 1], [0, 1, 0]),
        (
            "Rotate",
            '.Angle "10","0","90"',
            [5.720385388, 4.499239767, -1.517673732],
            [-0.236185739, -0.839693525, 0.489010308],
            [-0.952530487, 0.299558085, 0.054319647],
        ),
        (
            "Mirror",
            '.PlaneNormal "1","0","1"',
            [5.942028255, 3.268218615, 7.604755397],
            [-0.862372436, 0.079459311, 0.5],
            [0.13704704, 0.987372436, 0.079459311],
        ),
        (
            "Scale",
            '.ScaleFactor "1.5","2.1","2.9"',
            [-4.611862348, 2.19375127, 2.252691193],
            [0.024942675, 0.156807188, 0.98731422],
            [-0.186858773, 0.970946667, -0.149487019],
        ),
    ],
)
def test_transform_anchors_inside_tilted_wcs(group, label, op, fields, origin, u, w):
    cmd = ANCHOR + LOCAL + transform('.Origin "Free"\n.Center "2","1","-3"\n' + fields, op, label, group)
    scene = model(cmd)
    point = scene.anchor_points["pin"]
    assert np.array(point.origin) * 1000 == pytest.approx(origin, abs=1e-8)
    axes = np.array(point.basis)
    assert axes[:, 0] == pytest.approx(u, abs=1e-8)
    assert axes[:, 2] == pytest.approx(w, abs=1e-8)
    assert np.linalg.det(axes) == pytest.approx(1)
    assert not scene.solids


def test_restore_copied_anchor_preserves_units_and_orientation():
    cmd = ANCHOR + transform(
        '.Vector "1","0","0"\n.MultipleObjects "True"\n.Repetitions "2"', "Translate", "pin", "Anchorpoint"
    )
    cmd += 'Anchorpoint.Restore "pin_2"\n' + box(hi=(2, 3, 4))
    p = model(cmd, unit="cm")
    assert p.anchor_points["pin"].origin == pytest.approx((-0.02, 0.04, 0.03))
    assert p.solids["part:body"].lo == pytest.approx((0, 0.04, 0.03))
    with pytest.raises(ValueError, match="perpendicular"):
        model('Anchorpoint.Define "p","False",1,2,3,1,2,3,0,0,1')
    with pytest.raises(ValueError, match="Unknown CST anchor point"):
        model('Anchorpoint.Restore "missing"')


@pytest.mark.parametrize("length", [4, 12])
def test_union_preserves_edge_frame_for_local_mirror(length):
    code = box("tool", lo=(-2, 0, 0), hi=(2, length, 2))
    code += 'Pick.PickFaceFromId "part:tool", "3"\nWCS.AlignWCSWithSelected "Face"\n'
    code += box(lo=(-2, -1, 0), hi=(2, 1, 3))
    code += 'Solid.Add "part:body","part:tool"\n'
    # The long top face now has a higher ID than the end face. The
    # original edge still belongs to the end face for EdgeCenter.
    np.testing.assert_allclose(sample(code, "EdgeCenter", 2), [(0, length, 2), (1, 0, 0), (0, 1, 0)], atol=1e-9)
    code += 'Pick.PickEdgeFromId "part:body","2","2"\nWCS.AlignWCSWithSelected "EdgeCenter"\n'
    code += transform('.Origin "Free"\n.Center "0","0","0"\n.PlaneNormal "0","0","1"\n.MultipleObjects "True"', "Mirror")
    copy = model(code).solids["part:body_1"]
    np.testing.assert_allclose(np.array([copy.lo, copy.hi]) * 1000, [(-2, length, 0), (2, 2 * length + 3, 2)], atol=1e-9)
