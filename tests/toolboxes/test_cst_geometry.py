"""CST 2024.5 geometry replay. Reference dimensions and picks are in millimetres."""

import json

import numpy as np
import pytest

from gprMax.toolboxes.cst import build_scene, read_geometry, read_project
from gprMax.toolboxes.cst.__main__ import main
from tests.toolboxes._cst_models import (
    BASE,
    CYLINDER,
    EXTRUDE,
    HOLE,
    SOLVER,
    body,
    box,
    model,
    transform,
)
from tests.toolboxes.test_cst import _project

pytest.importorskip("OCP")


@pytest.mark.parametrize(
    "operation,volumes",
    [("Add", [64]), ("Subtract", [40]), ("Intersect", [8]), ("Insert", [40, 24]), ("Imprint", [48, 24])],
)
def test_ordered_boolean_volumes_and_materials(operation, volumes):
    m = model(BASE + f'With Solid\n .Version 9\n .{operation} "part:body", "part:tool"\nEnd With')
    assert list(m.solids) == ["part:body", "part:tool"][: len(volumes)]
    assert [s.material for s in m.solids.values()] == ["PEC", "core"][: len(volumes)]
    assert [s.volume * 1e9 for s in m.solids.values()] == pytest.approx(volumes)
    assert m.operations[f"solid.{operation.lower()}"] == 1
    if operation == "Imprint":
        from gprMax.cad import occ

        # The same two volumes result when the wrong operand is split.
        # These counts were measured on each named body in CST's STEP file.
        counts = [
            tuple(len(list(occ.parts(s.cad().shape(), kind))) for kind in ("Face", "Edge", "Vertex"))
            for s in m.solids.values()
        ]
        assert counts == [(7, 16, 12), (6, 12, 8)]
    if operation == "Insert":
        assert not m.overlaps
        assert m.material_at((0.0015, 0.002, 0.003)) == "core"


def test_solid_lineage_rename_copy_change_delete():
    code = (
        HOLE
        + """
Solid.ChangeComponent "part:body", "layer"
Solid.Rename "layer:body", "ring"
Solid.ChangeMaterial "layer:ring", "copper"
"""
        + transform(
            '''
 .Vector "10", "0", "0"
 .MultipleObjects "True"
 .Material "PEC"
 .Component "other"
 .Repetitions "2"''',
            "Translate",
            "layer:ring",
        )
        + """
Solid.Delete "other:ring"
Component.Rename "other", "kept"
"""
    )
    m = model(code)
    assert list(m.solids) == ["layer:ring", "kept:ring_1"]
    assert m.solids["layer:ring"].material == "copper"
    assert m.solids["kept:ring_1"].material == "PEC"
    assert m.material_at((0.021, 0.002, 0.003)) == "Vacuum"
    assert m.material_at((0.0201, 0.002, 0.003)) == "PEC"


def test_empty_or_disconnected_booleans():
    large = box() + box("cover", "PEC", (-1, -1, -1), (5, 5, 7))
    assert not model(large + 'Solid.Subtract "part:body","part:cover"').solids
    assert list(model(large + 'Solid.Insert "part:body","part:cover"').solids) == ["part:cover"]
    code = box() + box("gap", "Vacuum", (-1, -1, 2), (3, 5, 3))
    m = model(code + 'Solid.Subtract "part:body","part:gap"\nSolid.SplitShape "body","part"')
    assert [s.volume * 1e9 for s in m.solids.values()] == pytest.approx([16, 24])


def test_slice_uses_positive_w_side_for_original():
    m = model(
        box()
        + """
WCS.ActivateWCS "local"
WCS.MoveWCS "local", "0","0","2"
Solid.SliceShape "body","part"
"""
    )
    assert m.solids["part:body"].lo[2] == pytest.approx(0.002)
    assert m.solids["part:body_1"].hi[2] == pytest.approx(0.002)


def test_slice_keeps_disjoint_pieces_on_one_side_under_a_single_name():
    m = model(
        box()
        + box("slot", "Vacuum", (-1, 1, 2), (3, 3, 7))
        + """
Solid.Subtract "part:body","part:slot"
WCS.ActivateWCS "local"
WCS.MoveWCS "local", "0","0","3"
Solid.SliceShape "body","part"
Solid.Rename "part:body","part:tabs"
Solid.ChangeMaterial "part:tabs","Vacuum"
"""
    )
    assert set(m.solids) == {"part:tabs", "part:body_1"}
    tabs = m.solids["part:tabs"]
    assert tabs.volume * 1e9 == pytest.approx(12)
    assert tabs.material == "Vacuum"
    assert m.solids["part:body_1"].volume * 1e9 == pytest.approx(20)
    assert m.solids["part:body_1"].material == "PEC"


@pytest.mark.parametrize(
    "index,lo,hi",
    [
        (1, (1, 2, 6), (2, 4, 9)),
        (2, (1, 0, -3), (2, 2, 0)),
        (3, (1, -3, 3), (2, 0, 5)),
        (4, (-3, 2, 3), (0, 4, 4)),
        (5, (1, 4, 1), (2, 7, 3)),
        (6, (2, 2, 2), (5, 4, 3)),
    ],
)
def test_wcs_alignment_to_each_brick_face(index, lo, hi):
    m = model(
        box()
        + f'Pick.PickFaceFromId "part:body", "{index}"\nWCS.AlignWCSWithSelected "Face"\n'
        + box("placed", hi=(1, 2, 3))
    )
    placed = m.solids["part:placed"]
    np.testing.assert_allclose(np.array([placed.lo, placed.hi]) * 1e3, [lo, hi], atol=1e-10)


def test_wcs_persist_rotate_move_and_restore():
    code = (
        """
WCS.ActivateWCS "local"
WCS.MoveWCS "global", "10", "20", "30"
WCS.RotateWCS "u", "90"
WCS.MoveWCS "local", "1", "2", "3"
WCS.Store "mount"
WCS.ActivateWCS "global"
"""
        + box("global")
        + """
WCS.ActivateWCS "local"
"""
        + box("local")
        + """
WCS.MoveWCS "local", "0", "3", "0"
WCS.Restore "mount"
"""
        + box("restored")
    )
    m = model(code)
    assert m.solids["part:global"].lo == (0, 0, 0)
    for name in ("local", "restored"):
        solid = m.solids["part:" + name]
        np.testing.assert_allclose(np.array(solid.cad().bounds) * 1e3, [[11, 11, 32], [13, 17, 36]], atol=1e-10)


@pytest.mark.parametrize(
    "commands,u,w",
    [
        ("SetNormal 1,0,0", (0, 1, 0), (1, 0, 0)),
        ("SetUVector 1,2,3\nWCS.SetNormal 1,0,0", (0, 2, 3), (1, 0, 0)),
        ("SetNormal 1,2,3\nWCS.SetNormal -1,1,1", (2, 1, 1), (-1, 1, 1)),
        ("SetNormal 1,2,3\nWCS.SetUVector 0,0,1", (-3, -6, 5), (1, 2, 3)),
        ("SetUVector 0,0,1\nWCS.SetNormal 1,2,3", (-3, -6, 5), (1, 2, 3)),
    ],
)
def test_independent_wcs_axes(commands, u, w):
    # The reference u vector survives changes of normal, even if it was
    # parallel to the old normal. Check both effective axes against CST.
    code = 'WCS.ActivateWCS "local"\nWCS.' + commands + "\n" + box()
    solid = model(code + 'Solid.AttachActiveWCS "part:body"').solids["part:body"]
    frame = np.asarray(solid.frame.basis)
    np.testing.assert_allclose(frame[:, 0], np.asarray(u) / np.linalg.norm(u), atol=1e-14)
    np.testing.assert_allclose(frame[:, 2], np.asarray(w) / np.linalg.norm(w), atol=1e-14)


def test_edit_and_store_inactive_local_wcs():
    code = (
        """
WCS.ActivateWCS "global"
WCS.SetOrigin "3","2","1"
WCS.RotateWCS "u","90"
WCS.Store "mount"
"""
        + box("outside")
        + """
WCS.AlignWCSWithGlobalCoordinates
WCS.ActivateWCS "global"
WCS.Restore "mount"
"""
        + box("inside")
    )
    m = model(code)
    assert m.solids["part:outside"].lo == (0, 0, 0)
    np.testing.assert_allclose(
        np.array(m.solids["part:inside"].cad().bounds) * 1000, [[3, -4, 1], [5, 2, 5]], atol=1e-10
    )


def test_multi_axis_rotation_is_a_rotation_vector_and_copies_accumulate():
    m = model(
        box()
        + transform(
            '''
 .Origin "Free"
 .Center "1", "2", "3"
 .Angle "20", "40", "60"
 .MultipleObjects "True"
 .GroupObjects "False"
 .Repetitions "2"''',
            "Rotate",
        )
    )
    np.testing.assert_allclose(np.array(m.solids["part:body_1"].hi) * 1000, [4.673498805, 4, 6.715364087])
    np.testing.assert_allclose(np.array(m.solids["part:body_2"].hi) * 1000, [4.015129264, 5.323138887, 6])


def test_local_matrix_and_general_affine():
    setup = (
        box()
        + """
WCS.ActivateWCS "local"
WCS.MoveWCS "global", "3","6","9"
WCS.RotateWCS "v","40"
WCS.RotateWCS "w","30"
"""
    )
    m = model(
        setup
        + transform(
            '''
 .Matrix "1","0","0", "0.5","1","0", "0","0","1"
 .Vector "1","2","-3"''',
            "Matrix",
        )
    )
    s = m.solids["part:body"]
    np.testing.assert_allclose(np.asarray(s.lo) * 1000, [-4.3329169931, 0.3056321964, -1.2446542317], atol=2e-7)
    assert s.volume * 1e9 == pytest.approx(48)


def test_mirror_then_pick_extrude_respects_reversed_faces():
    code = box() + transform('.Origin "Free"\n.Center "5","0","0"\n.PlaneNormal "1","0","0"', "Mirror")
    m = model(code + 'Pick.PickFaceFromId "part:body","2"\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "plate"))
    s = m.solids["part:plate"]
    np.testing.assert_allclose(np.asarray(s.lo) * 1000, [8, 0, -1], atol=1e-11)
    assert s.volume * 1e9 == pytest.approx(8)


@pytest.mark.parametrize("plane,lower", [("1,0,0", 5), ("0,0,1", -6)])
def test_mirrored_sheet_keeps_the_cst_outside_for_extrude_and_thicken(plane, lower):
    plate = box(lo=(0, 0, 5), hi=(2, 4, 5))
    plate += transform(f'.Origin "Free"\n.Center 0,0,0\n.PlaneNormal {plane}', "Mirror")
    code = plate + 'Pick.PickFaceFromId "part:body",1\n' + body("Extrude", '.Mode "Picks"\n.Height "1"', "tab")
    assert model(code).solids["part:tab"].lo[2] == pytest.approx(lower / 1000)
    code = plate + 'Solid.ThickenSheetAdvanced "part:body","Outside",1,True'
    assert model(code).solids["part:body"].lo[2] == pytest.approx(lower / 1000)


def test_shear_preserves_face_for_a_perpendicular_extrusion():
    code = box() + transform('.Matrix "1","0","0","0.5","1","0","0","0","1"', "Matrix")
    m = model(code + 'Pick.PickFaceFromId "part:body",6\n' + body("Extrude", '.Mode "Picks"\n.Height "2"', "tab"))
    tab = m.solids["part:tab"]
    assert tab.volume * 1e9 == pytest.approx(48 * np.sqrt(1.25))
    assert np.array(tab.centre) * 1000 == pytest.approx(np.array([3, 2, 3]) + np.array([1, -0.5, 0]) / np.sqrt(1.25))


@pytest.mark.parametrize(
    "fields,volume",
    [("", 48), ('.Taper "5"', 69.10198000032), ('.Twist "35"', 48)],
)
def test_extruded_pointlist(fields, volume):
    solid = model(body("Extrude", EXTRUDE + fields)).solids["part:body"]
    assert solid.volume * 1e9 == pytest.approx(volume, rel=1e-6)


@pytest.mark.parametrize(
    "settings,lo,hi",
    [
        ("", [-29.9792458] * 3, [31.9792458, 33.9792458, 35.9792458]),
        ('Boundary.MinimumDistancePerWavelength "8"', [-29.9792458] * 3, [31.9792458, 33.9792458, 35.9792458]),
        ('Background.Epsilon "4"', [-14.9896229] * 3, [16.9896229, 18.9896229, 20.9896229]),
        ('Boundary.MinimumDistanceType "Absolute"\nBoundary.SetAbsoluteDistance "5"', [-5] * 3, [7, 9, 11]),
        (
            'Boundary.MinimumDistanceReferenceFrequencyType "User"\nBoundary.FrequencyForMinimumDistance 5',
            [-14.9896229] * 3,
            [16.9896229, 18.9896229, 20.9896229],
        ),
        (
            'Boundary.Xmin "electric"\nBoundary.Zmax "open"\nBackground.XminSpace 1\nBackground.YminSpace 40\n'
            "Background.ZmaxSpace 5",
            [-1, -40, -29.9792458],
            [31.9792458, 33.9792458, 11],
        ),
    ],
)
def test_fill_uses_current_domain_and_background_wavelength(settings, lo, hi):
    code = SOLVER + box() + settings + '\nSolid.FillUpSpaceAdvanced "fill","space","B"'
    project = model(code)
    fill = project.solids["space:fill"]
    assert fill.material == "B"
    np.testing.assert_allclose(np.array([fill.lo, fill.hi]) * 1000, [lo, hi])
    assert fill.volume * 1e9 == pytest.approx(np.prod(np.subtract(hi, lo)) - 48)
    assert project.material_at((0.001, 0.001, 0.001)) == "PEC"
    assert project.material_at((-0.0005, 0, 0)) == "B"
    assert not project.overlaps


@pytest.mark.parametrize("control,high", [("Simulation", 33.9792458), ("BoundingBox", 31.9792458)])
def test_fill_excludes_overlap_once_and_keeps_body_flags_separate(control, high):
    code = SOLVER + BASE + f'Solid.SetUseFor{control} "part:tool","False"\n'
    code += 'WCS.ActivateWCS "local"\nWCS.RotateWCS "u",64\nSolid.FillUpSpaceAdvanced "fill","space","B"'
    project = model(code)
    tool = project.solids["part:tool"]
    assert tool.active == (control == "BoundingBox")
    assert tool.use_for_bounds == (control == "Simulation")
    fill = project.solids["space:fill"]
    assert fill.hi[0] * 1000 == pytest.approx(high)
    assert fill.volume * 1e9 == pytest.approx(np.prod(np.subtract(fill.hi, fill.lo) * 1000) - 64)


@pytest.mark.parametrize(
    "u,v,normal",
    [
        ([1, 0, 0], [0, -1, 0], [0, 0, 1]),
        ([0, 1, 0], [1, 0, 0], [0, 0, 1]),
        ([0, 0, -1], [0, -1, 0], [1, 0, 0]),
        ([0.8, 0, -0.6], [0, 1, 0], [-0.6, 0, -0.8]),
        ([1, 0, 0], [0, 0.8, 0.6], [0, -0.6, 0.8]),
        ([0.6, 0.8, 0], [0, 0, 1], [0.8, -0.6, 0]),
        ([0.6, 0.8, 0], [-0.64, 0.48, 0.6], [-0.48, 0.36, -0.8]),
    ],
)
def test_signed_pointlist_plane_before_local_rotation(u, v, normal):
    fields = EXTRUDE.replace('"1", "0", "0"', ",".join(map(str, u))).replace('"0", "1", "0"', ",".join(map(str, v)))
    local = 'WCS.ActivateWCS "local"\nWCS.RotateWCS "v",90\n'
    solid = model(local + body("Extrude", fields)).solids["part:body"]
    x, y, z = np.array(u) + 2 * np.array(v) + 3 * np.array(normal)
    np.testing.assert_allclose(np.asarray(solid.centre) * 1000, [z, y, -x], atol=1e-9)


@pytest.mark.parametrize(
    "base,face,volume",
    [(HOLE, 7, 6), (body("Cylinder", CYLINDER), 3, 8 * np.pi), (body("Extrude", EXTRUDE), 5, 8)],
)
def test_picked_profiles_keep_holes(base, face, volume):
    code = base + f'Pick.PickFaceFromId "part:body","{face}"\n'
    m = model(code + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap"))
    s = m.solids["part:cap"]
    assert s.volume * 1e9 == pytest.approx(volume)
    assert s.lo[2] == pytest.approx(0.006)
    assert s.hi[2] == pytest.approx(0.007)


def test_pick_database_boolean_lineage_and_coordinates():
    m = model(
        box()
        + box("adjacent", lo=(0, 4, 0), hi=(2, 8, 6))
        + """
Solid.Add "part:body","part:adjacent"
Pick.NextPickToDatabase "1"
Pick.PickMidpointFromId "part:body","18"
Pick.NextPickToDatabase "2"
Pick.PickMidpointFromId "part:body","2"
Pick.PickFaceFromPoint "part:body","1","3","6"
"""
        + body("Extrude", '.Mode "Picks"\n.Height "Yp(2)-Yp(1)"', "cap")
    )
    assert m.parameters["yp(2)"] == 8
    assert m.solids["part:cap"].volume * 1e9 == pytest.approx(128)


@pytest.mark.parametrize(
    "operation,volume",
    [('Solid.BlendEdge "0.5"', 48 - (1 - np.pi / 4)), ('Solid.ChamferEdge "0.5","45","False","1"', 47.5)],
)
def test_edge_operations(operation, volume):
    m = model(box() + 'Pick.PickEdgeFromId "part:body","1","1"\n' + operation)
    assert m.solids["part:body"].volume * 1e9 == pytest.approx(volume)


@pytest.mark.parametrize(
    "side,closed,opened", [("Inside", 15.744, 14.592), ("Outside", 19.584, 17.472), ("Centered", 17.616, 16.008)]
)
def test_shell_and_thicken(side, closed, opened):
    op = f'Solid.ShellAdvanced "part:body", "{side}", "0.2", "True"'
    assert model(box() + op).solids["part:body"].volume * 1e9 == pytest.approx(closed)
    cut = model(box() + 'Pick.PickFaceFromId "part:body","1"\n' + op)
    assert cut.solids["part:body"].volume * 1e9 == pytest.approx(opened)
    slab = model(box(hi=(2, 4, 0)) + op.replace("ShellAdvanced", "ThickenSheetAdvanced"))
    assert slab.solids["part:body"].volume * 1e9 == pytest.approx(1.6)


@pytest.mark.parametrize(
    "kind,ids,volumes",
    [
        ("corner", (1, 3, 6), (55.640625, 52.390625, 54.00390625)),
        ("cylinder", (2,), (29.4524364673, 27.096180034, 28.274395505)),
        ("capped", (2, 3), (37.748153732, 33.035742876, 35.355264170)),
        ("blends", (4, 1, 5, 3, 6, 7, 9), (63.372305415, 59.337485309, 61.339279064)),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_thicken_curved_and_joined_faces_after_deleting_source(kind, ids, volumes, reverse):
    # CST 2024.5, millimetres. The blends meet along elliptic edges.
    if kind in ("cylinder", "capped"):
        source = body("Cylinder", CYLINDER.replace('.InnerRadius "1"', '.InnerRadius "0"'))
    else:
        source = box(hi=(12, 8, 6))
        if kind == "blends":
            source += "".join(f'Pick.PickEdgeFromId "part:body","{i}","{i}"\n' for i in (3, 4, 1))
            source += 'Solid.BlendEdge "1.5"\n'
    source += "".join(f'Pick.PickFaceFromId "part:body","{i}"\n' for i in ids)
    source += 'Solid.CreateShapeFromFaces "skin","part","Vacuum"\nSolid.Delete "part:body"\n'
    if reverse:
        source += 'Solid.ReverseShape "part:skin"\n'
        volumes = volumes[1], volumes[0], volumes[2]
    for side, expected in zip(("Outside", "Inside", "Centered"), volumes):
        project = model(source + f'Solid.ThickenSheetAdvanced "part:skin","{side}","0.25","True"')
        wall = project.solids["part:skin"]
        assert wall.material == "Vacuum"
        assert wall.volume * 1e9 == pytest.approx(expected, rel=2e-5)


@pytest.mark.parametrize(
    "source,faces,volume",
    [
        (box(hi=(12, 8, 6)), (6, 4, 3, 1, 5, 2), 576),
        (body("Cylinder", CYLINDER), (3, 1, 2, 4), 48 * np.pi),
        (body("Sphere", '.CenterRadius "3"\n.Center "0","0","0"'), (1,), 36 * np.pi),
    ],
)
def test_copy_complete_boundary_creates_volume(source, faces, volume):
    code = source + "".join(f'Pick.PickFaceFromId "part:body","{i}"\n' for i in faces)
    code += 'Solid.CreateShapeFromFaces "copy","part","Vacuum"\nSolid.Delete "part:body"\n'
    copy = model(code).solids["part:copy"]
    assert copy.dimension == 3
    assert copy.volume * 1e9 == pytest.approx(volume)
    assert copy.material == "Vacuum"


def test_copy_disjoint_faces_remains_one_named_sheet():
    code = box(hi=(6, 7, 8)) + box("other", lo=(12, 0, 0), hi=(18, 7, 8))
    code += """
Pick.PickFaceFromId "part:body",1
Pick.PickFaceFromId "part:other",1
Solid.CreateShapeFromFaces "caps","part","PEC"
"""
    sheet = model(code).solids["part:caps"]
    assert sheet.dimension == 2
    assert sheet.cad().area * 1e6 == pytest.approx(84)


@pytest.mark.parametrize("side,volume", [("Outside", 63.372305), ("Inside", 59.337485), ("Centered", 61.339279)])
def test_shell_intersecting_tangent_blends(side, volume):
    source = box(hi=(12, 8, 6))
    source += "".join(f'Pick.PickEdgeFromId "part:body","{i}","{i}"\n' for i in (3, 4, 1))
    source += 'Solid.BlendEdge "1.5"\nPick.PickFaceFromId "part:body",2\nPick.PickFaceFromId "part:body",8\n'
    part = model(source + f'Solid.ShellAdvanced "part:body","{side}","0.25","True"').solids["part:body"]
    assert part.volume * 1e9 == pytest.approx(volume, rel=2e-5)


def test_geometry_directory_continues_after_failed_projects(tmp_path, capsys):
    broken = tmp_path / "a.cst"
    broken.write_bytes(b"broken")
    nested = tmp_path / "other design"
    nested.mkdir()
    _project(nested, box("top")).rename(nested / "sample.CST")
    _project(tmp_path, HOLE).rename(tmp_path / "sample.cst")
    originals = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as status:
        main([str(tmp_path), "--geometry-only", "--resolved", "--probe", "0.001", "0.002", "0.003"])
    assert status.value.code == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["failures"] == 1
    reports = summary["projects"]
    assert "error" in reports["a.cst"]
    assert reports["other design/sample.CST"]["probes"][0]["solid"] == "part:top"
    assert reports["sample.cst"]["resolved"]["part:body"]["volume_m3"] == pytest.approx(36e-9)
    assert originals == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as invalid:
        main([str(tmp_path), "--geometry-only", "--export-step", "common.step"])
    assert invalid.value.code == 2


def test_probe_cli_and_solver_bridge(tmp_path, capsys):
    path = _project(tmp_path, SOLVER + HOLE)
    main([str(path), "--geometry-only", "--resolved", "--probe", "0.001", "0.002", "0.003"])
    output = capsys.readouterr().out
    assert "brep" not in output
    fields = json.loads(output)
    assert fields["probes"][0]["material"] == "Vacuum"
    assert fields["resolved"]["part:body"]["volume_m3"] == pytest.approx(36e-9)
    m = read_project(path)
    spec = build_scene(m).dgtd_domain.make_spec()
    assert spec.length_scale == 0.001
    assert spec.solid_cad["solids"][-1][0] == "CADGeometry"
    assert read_geometry(path).solids == m.solids


def test_history_context_and_refusal_of_invalid_references():
    with pytest.raises(ValueError, match="Test construction.*unknown|Test construction.*Unknown"):
        model(box() + 'Solid.Add "part:body", "missing"')
    with pytest.raises(ValueError, match="Unresolved CST face ID"):
        model(HOLE + 'Pick.PickFaceFromId "part:body","75"\nWCS.AlignWCSWithSelected "Face"')
    with pytest.raises(ValueError, match="solid.bad"):
        model(box() + 'Solid.Bad "part:body"')
    with pytest.raises(ValueError, match="Unsupported CST"):
        model('Shell "touch never"')


def test_multiple_picks_create_independent_solids():
    code = box() + 'Pick.PickFaceFromId "part:body","1"\nPick.PickFaceFromId "part:body","4"\n'
    m = model(code + body("Extrude", '.Mode "MultiplePicks"\n.Height "2"\n.NumberOfPickedFaces "2"', "many"))
    assert [s.volume * 1e9 for s in m.solids.values()] == pytest.approx([48, 16, 48])
    assert m.solids["part:many_1"].lo == pytest.approx((-0.002, 0, 0))


@pytest.mark.parametrize(
    "face,start,end",
    [
        (1, (2, 0, 9), (0, 0, 9)),
        (2, (2, 4, -3), (0, 4, -3)),
        (3, (0, -3, 6), (2, -3, 6)),
        (4, (-3, 4, 6), (-3, 0, 6)),
        (5, (2, 7, 6), (0, 7, 6)),
        (6, (5, 0, 6), (5, 4, 6)),
    ],
)
def test_picked_face_extrusion_renumbers_vertices_edges_and_caps(face, start, end):
    # CST Pick.GetVertexIdFromPoint and GetEdgeIdFromPoint on asymmetric
    # extrusions identify the first top edge by these two vertices.
    code = box() + f'Pick.PickFaceFromId "part:body","{face}"\n'
    code += body("Extrude", '.Mode "Picks"\n.Height "3"\n.ClearPickedFace "True"', "plate")
    code += """
Pick.NextPickToDatabase "1"
Pick.PickEndpointFromId "part:plate","1"
Pick.NextPickToDatabase "2"
Pick.PickEndpointFromId "part:plate","2"
Pick.NextPickToDatabase "3"
Pick.PickMidpointFromId "part:plate","1"
Pick.PickFaceFromId "part:plate","5"
""" + body("Extrude", '.Mode "Picks"\n.Height "1"', "cap")
    project = model(code)
    for i, expected in enumerate((start, end, np.mean([start, end], axis=0)), 1):
        assert [project.parameters[f"{a}p({i})"] for a in "xyz"] == pytest.approx(expected)
    plate, cap = (project.solids["part:" + key] for key in ("plate", "cap"))
    assert plate.volume == pytest.approx(3 * cap.volume, abs=1e-15)
    assert project.overlaps == []


@pytest.mark.parametrize("mode,lo,hi", [("EdgeCenter", [2, 1, 4], [5, 2, 6]), ("RotationEdge", [0, 0, 6], [2, 1, 9])])
def test_align_workplane_to_edge(mode, lo, hi):
    code = box() + 'Pick.PickEdgeFromId "part:body","1","1"\n'
    code += f'WCS.AlignWCSWithSelected "{mode}"\n' + box("marker", hi=(1, 2, 3))
    marker = model(code).solids["part:marker"]
    np.testing.assert_allclose(np.array([marker.lo, marker.hi]) * 1000, [lo, hi], atol=1e-10)


def test_modelling_edge_is_independent_of_face_port_edges():
    code = box() + 'Pick.PickEdgeFromId "part:body","1","1"\n' + box("marker")
    assert len(model(code).solids) == 2


def align(method, fields):
    return f'''
With Align
 .Reset
 .Name "part:body"
 {fields}
 .Align "Shapes","{method}"
End With
'''


@pytest.mark.parametrize(
    "face,lo,hi",
    [
        (1, [11, 12.5, 5], [13, 16.5, 11]),
        (2, [11, 12.5, -11], [13, 16.5, -5]),
        (5, [10, 18, -1], [14, 24, 1]),
        (6, [14, 12.5, -1], [20, 16.5, 1]),
    ],
)
def test_align_to_picked_face_after_rotation(face, lo, hi):
    code = box() + box("target", "Vacuum", (10, 11, -5), (14, 18, 5))
    code += transform('.Angle "27","53","-14"', "Rotate")
    code += f'Pick.PickFaceFromId "part:body",1\nPick.PickFaceFromId "part:target",{face}\n'
    code += align("Faces", '.SetKindOfPickFor "SourcePlane","Face"\n.SetKindOfPickFor "TargetPlane","Face"')
    s = model(code).solids["part:body"]
    np.testing.assert_allclose(np.array([s.lo, s.hi]) * 1000, [lo, hi], atol=1e-10)


def aligned_axes(target, face):
    """Read back two actual points on the moved object, as in the CST probes."""
    code = target + box()
    code += f'Pick.PickFaceFromId "part:body",1\nPick.PickFaceFromId "part:target",{face}\n'
    code += align("Faces", "")
    for i, vertex in enumerate((7, 6)):
        code += f'Pick.NextPickToDatabase {i}\nPick.PickEndpointFromId "part:body",{vertex}\n'
    params = model(code).parameters
    start, end = np.array([[params[f"{a}p({i})"] for a in "xyz"] for i in (0, 1)])
    return start, (end - start) / 2


@pytest.mark.parametrize("face,u", [(1, (0, 0, -1)), (3, (1, 0, 0)), (4, (1, 0, 0)), (6, (0, 0, 1))])
def test_align_to_a_thickened_sheet(face, u):
    target = box("target", hi=(12, 16, 0)) + 'Solid.ThickenSheetAdvanced "part:target","Outside",0.25,True\n'
    _, direction = aligned_axes(target, face)
    np.testing.assert_allclose(direction, u, atol=1e-12)


def test_align_to_nonrectangular_profile_uses_principal_axis():
    fields = """
    .Mode "Pointlist"
    .Origin 1,2,3
    .Uvector 1,0,0
    .Vvector 0,1,0
    .Height 5
    .Point 0,0
    .LineTo 4,0
    .LineTo 6,4
    .LineTo 0,5
    .LineTo 0,0
    """
    origin, u = aligned_axes(body("Extrude", fields, "target"), 5)
    assert origin == pytest.approx([2.0461199684, 6.1495306509, 14])
    assert u == pytest.approx([0.9752259478, 0.2212110998, 0])


def test_align_to_cut_face_accounts_for_hole_position():
    target = box("target") + box("hole", "Vacuum", (0.1, 0.5, -1), (0.7, 1, 8))
    target += 'Solid.Subtract "part:target","part:hole"\n'
    origin, u = aligned_axes(target, 7)
    assert origin == pytest.approx([-0.037360921, 4.0171615756, 12])
    assert u == pytest.approx([0.9995316197, 0.0306029624, 0])


@pytest.mark.parametrize(
    "fields,face,u",
    [
        ('.Axis "x"\n.Xrange 0,6\n.OuterRadius 3', 1, [0, 0, 1]),
        ('.Axis "x"\n.Xrange 0,6\n.OuterRadius 3\n.InnerRadius 1', 1, [0, 0, -1]),
        (CYLINDER, 3, [1, 0, 0]),
        (CYLINDER + ".Segments 6", 3, [0.5, np.sqrt(3) / 2, 0]),
        (CYLINDER + ".Segments 6", 4, [0, 0, 1]),
    ],
)
def test_align_to_circular_caps_and_side_facets(fields, face, u):
    _, axis = aligned_axes(body("Cylinder", fields, "target"), face)
    np.testing.assert_allclose(axis, u, atol=1e-10)


@pytest.mark.parametrize("segments", [0, 5, 6])
def test_elliptic_cylinder_caps_and_y_direction(segments):
    fields = f'.Axis "y"\n.Yrange 0,6\n.Xradius 2\n.Zradius 4\n.Segments {segments}'
    code = body("ECylinder", fields)
    code += 'Pick.NextPickToDatabase 0\nPick.PickEndpointFromId "part:body",1\n'
    code += 'Pick.PickFaceFromId "part:body",2\n'
    code += body("Extrude", '.Mode "Picks"\n.Height 3', "pad", "core")
    m = model(code)
    seam = [m.parameters[f"{a}p(0)"] for a in "xyz"]
    np.testing.assert_allclose(seam, [2, 0, 0] if segments else [0, 0, 4], atol=1e-10)
    pad = m.solids["part:pad"]
    assert pad.material == "core"
    assert pad.lo[1] == pytest.approx(-0.003)
    assert pad.hi[1] == pytest.approx(0)
    assert pad.volume == pytest.approx(0.5 * m.solids["part:body"].volume)


@pytest.mark.parametrize("flip,offset", [(False, [7, 1, 2]), (True, [-7, -1, 2])])
def test_align_moves_the_other_selected_object_rigidly(flip, offset):
    code = box() + box("target", "Vacuum", (10, 11, -5), (14, 18, 5)) + box("other", "Cu", (7, 0, 0), (9, 2, 2))
    code += 'Pick.PickFaceFromId "part:body",1\nPick.PickFaceFromId "part:target",1\n'
    code += align("Faces", f'.AddName "part:other"\n.SetOppositeFaceOrientation "{flip}"')
    m = model(code)
    a, b = (m.solids["part:" + k] for k in ("body", "other"))
    assert (np.asarray(b.centre) - a.centre) * 1000 == pytest.approx(offset)
    assert b.material == "Cu"


@pytest.mark.parametrize(
    "method,controls,picks",
    [
        ("RotateByDegree", '.SetNumericalValue "Angle","90"', ""),
        (
            "Rotate",
            '.SetKindOfPickFor "ZeroAngle","Point"\n.SetKindOfPickFor "FinalAngle","Point"',
            "Pick.PickPointFromCoordinates 13,14.5,5\nPick.PickPointFromCoordinates 12,16,5\n",
        ),
    ],
)
def test_align_about_target_centre(method, controls, picks):
    code = box() + box("target", "Vacuum", (10, 11, -5), (14, 18, 5))
    code += 'Pick.PickFaceFromId "part:target",1\n' + picks
    code += align(method, '.SetKindOfPickFor "TargetPlane","Face"\n' + controls)
    s = model(code).solids["part:body"]
    np.testing.assert_allclose(np.array([s.lo, s.hi]) * 1000, [[22.5, 2.5, 0], [26.5, 4.5, 6]], atol=1e-10)


def test_sphere_and_round_cap_quadrant_picks():
    code = body("Sphere", '.Center "3","4","5"\n.CenterRadius "2"', name="ball")
    code += body("Cylinder", '.Axis "z"\n.Xcenter "3"\n.Ycenter "4"\n.Zrange "0","6"\n.OuterRadius "2"')
    expected = [
        (1, 4, 5),
        (5, 4, 5),
        (3, 2, 5),
        (3, 6, 5),
        (3, 4, 3),
        (3, 4, 7),
        (3, 2, 0),
        (1, 4, 0),
        (3, 6, 0),
        (3, 6, 6),
        (1, 4, 6),
        (3, 2, 6),
    ]
    for i in range(12):
        code += f"Pick.NextPickToDatabase {i}\n"
        if i < 6:
            code += f'Pick.PickExtraSpherepointFromId "part:ball",1,{i}\n'
        else:
            code += f'Pick.PickExtraCirclepointFromId "part:body",{1 if i < 9 else 2},2,{i % 3}\n'
    params = model(code).parameters
    for i, point in enumerate(expected):
        assert [params[f"{axis}p({i})"] for axis in "xyz"] == pytest.approx(point)


@pytest.mark.parametrize(
    "extra",
    [
        'Pick.MoveEdge "0","1","0","2","False"',
        'Pick.MoveEdge "0","1","0","2","True"\nPick.DeleteEdge "0"',
        'Pick.MoveEdge "0","2","0","4","True"\nPick.MeanEdge "0,1"',
    ],
)
def test_derived_edges_leave_the_original_face(extra):
    code = box() + 'Pick.PickEdgeFromId "part:body","1","1"\n' + extra
    code += '\nWCS.AlignWCSWithSelected "EdgeCenter"\n' + box("marker", hi=(1, 2, 3))
    code += 'Solid.AttachActiveWCS "part:marker"'
    frame = model(code).solids["part:marker"].frame
    assert frame.origin == pytest.approx((0.003, 0.002, 0.008))
    expected = -1 if "MeanEdge" in extra else 1
    assert np.asarray(frame.basis)[:, 0] == pytest.approx((0, expected, 0))


def test_mean_uses_coordinate_bounds_when_edge_directions_are_mixed():
    code = (
        """
Pick.AddEdge "0","0","0","-2","0","1"
Pick.AddEdge "2","1","4","4","1","3"
Pick.MeanEdge "0,1"
WCS.AlignWCSWithSelected "RotationEdge"
"""
        + box()
        + 'Solid.AttachActiveWCS "part:body"'
    )
    frame = model(code).solids["part:body"].frame
    assert frame.origin == pytest.approx((0.002, 0.0005, 0.0025))
    assert np.asarray(frame.basis)[:, 0] == pytest.approx(np.array([-2, 0, -1]) / np.sqrt(5))


@pytest.mark.parametrize(
    "operation,volume,area,sheet",
    [
        ("Add", 48, 92, 4),
        ("Subtract", 48, 90, 2),
        ("Insert", 48, 90, 2),
        ("Intersect", 0, 2, 2),
        ("Imprint", 48, 88, 0),
    ],
)
def test_sheet_volume_boolean_preserves_free_faces(operation, volume, area, sheet):
    code = box() + box("sheet", "PEC", (1, 1, 3), (4, 3, 3)) + f'Solid.{operation} "part:body", "part:sheet"'
    project = model(code)
    geom = project.solids["part:body"].cad()
    assert geom.volume * 1e9 == pytest.approx(volume)
    assert geom.area * 1e6 == pytest.approx(area)
    assert geom.sheet_area * 1e6 == pytest.approx(sheet)
    assert geom.hybrid == bool(volume and sheet)
    assert ("part:sheet" in project.solids) == (operation in ("Insert", "Imprint"))
    assert sum(p.name == "part:body" for p in project.ordered_solids()) == 1 + int(geom.hybrid)


@pytest.mark.parametrize(
    "operation,area", [("Add", 12), ("Subtract", 4), ("Insert", 4), ("Intersect", 2), ("Imprint", 6)]
)
def test_coplanar_sheet_boolean(operation, area):
    code = box("wide", "PEC", (0, 0, 3), (2, 4, 3)) + box("sheet", "Cu", (1, 1, 3), (4, 3, 3))
    m = model(code + f'Solid.{operation} "part:sheet","part:wide"')
    sheet = m.solids["part:sheet"]
    assert sheet.material == "Cu" and sheet.dimension == 2
    assert sheet.cad().area * 1e6 == pytest.approx(area)


@pytest.mark.parametrize(
    "lo,hi,counts",
    [
        ((5, 1, 1), (5, 3, 3), (7, 16, 12)),  # Coplanar stamp on a wall.
        ((2, -2, -1), (2, 7, 9), (10, 20, 12)),  # Cuts all four sides.
        ((2, -2, 2), (2, 7, 6), (7, 15, 10)),  # Ends halfway down both sides.
        ((2, 0, -1), (2, 3, 6), (7, 15, 10)),
        ((2, -2, 1), (2, 7, 3), (6, 12, 8)),  # No face is divided.
        ((5, 5, 2), (8, 8, 3), (6, 14, 10)),  # Edge-to-edge contact.
        ((5, 5, 5), (9, 9, 9), (6, 12, 8)),  # One corner in common.
    ],
)
def test_imprint_keeps_only_face_divisions_and_shared_edges(lo, hi, counts):
    from gprMax.cad import occ

    code = box(hi=(5, 5, 5)) + box("tool", "Cu", lo, hi)
    result = model(code + 'Solid.Imprint "part:body","part:tool"')
    target = result.solids["part:body"]
    assert target.volume * 1e9 == pytest.approx(125)
    assert target.material == "PEC" and result.solids["part:tool"].material == "Cu"
    shape = target.cad().shape()
    assert tuple(len(list(occ.parts(shape, kind))) for kind in ("Face", "Edge", "Vertex")) == counts


@pytest.mark.parametrize(
    "lo,hi",
    [
        ((1, 1, 1), (3, 3, 3)),
        ((-1, -1, -1), (6, 6, 6)),
        ((13, 13, 13), (17, 17, 17)),
        ((2, 1, 1), (2, 3, 3)),
    ],
)
def test_imprint_rejects_disjoint_boundaries_even_with_common_volume(lo, hi):
    code = box(hi=(5, 5, 5)) + box("tool", "Cu", lo, hi)
    with pytest.raises(ValueError, match="contact between the two boundaries"):
        model(code + 'Solid.Imprint "part:body","part:tool"')


@pytest.mark.parametrize("ends,counts", [((-2, 7), (2, 7, 6)), ((2, 7), (1, 4, 4)), ((2, 3), (1, 4, 4))])
def test_imprint_discards_dangling_ends_on_a_sheet(ends, counts):
    from gprMax.cad import occ

    code = box(lo=(0, 0, 2), hi=(5, 5, 2)) + box("tool", "PEC", (2, ends[0], 0), (2, ends[1], 4))
    result = model(code + 'Solid.Imprint "part:body","part:tool"')
    shape = result.solids["part:body"].cad().shape()
    assert tuple(len(list(occ.parts(shape, kind))) for kind in ("Face", "Edge", "Vertex")) == counts


def test_imprint_sheet_strictly_inside_a_volume_requires_contact():
    code = box(lo=(0, 0, 2), hi=(5, 5, 2)) + box("tool", "PEC", (-2, -2, 1), (9, 9, 3))
    with pytest.raises(ValueError, match="contact between the two boundaries"):
        model(code + 'Solid.Imprint "part:body","part:tool"')


@pytest.mark.parametrize("wide", [box(), box("body", "PEC", (0, 0, 3), (2, 4, 3))])
def test_imprint_splits_only_the_first_sheet(wide):
    from gprMax.cad import occ

    code = wide + box("sheet", "Cu", (1, 1, 3), (4, 3, 3)) + 'Solid.Imprint "part:sheet","part:body"\n'
    m = model(code)
    shape = m.solids["part:sheet"].cad().shape()
    assert [len(list(occ.parts(shape, kind))) for kind in ("Face", "Edge", "Vertex")] == [2, 7, 6]
    assert sorted(occ.properties(f)[0] for f in occ.parts(shape, "Face")) == pytest.approx([2, 4])
    ext = body("Extrude", '.Mode "Picks"\n.Height ".5"', "tab")
    m = model(code + 'Pick.PickFaceFromPoint "part:sheet",1.5,2,3\n' + ext)
    assert m.solids["part:tab"].volume * 1e9 == pytest.approx(1)


@pytest.mark.parametrize(
    "face,command,radii",
    [
        (2, 'OffsetSelectedFaces "0.3"', (3.3, 1)),
        (4, 'OffsetSelectedFaces "0.3"', (3, 0.7)),
        (2, 'SelectedFaceRadius "2"', (2, 1)),
        (4, 'SelectedFaceRadius "2"', (3, 2)),
    ],
)
def test_offset_cylinder_radii(face, command, radii):
    code = body("Cylinder", CYLINDER) + f'Pick.PickFaceFromId "part:body","{face}"\nSolid.{command}'
    c = model(code).solids["part:body"]
    assert c.volume * 1e9 == pytest.approx(np.pi * (radii[0] ** 2 - radii[1] ** 2) * 6)


def test_new_sheet_from_adjacent_picked_faces():
    p = model(
        box()
        + """
Pick.PickFaceFromId "part:body","1"
Pick.PickFaceFromId "part:body","4"
Solid.CreateShapeFromFaces "skin","part","Cu"
"""
    )
    skin = p.solids["part:skin"]
    assert skin.material == "Cu"
    assert skin.cad().area * 1e6 == pytest.approx(32)


@pytest.mark.parametrize(
    "kind,fields,volume,lo,hi",
    [
        (
            "Sphere",
            '.CenterRadius "3"\n.Center "0","0","0"\n.Segments "7"',
            84.084199004,
            [-3, -2.7029066037, -2.92478373655],
            [3, 3, 2.92478373655],
        ),
        (
            "Torus",
            '.OuterRadius "5"\n.InnerRadius "2"\n.Segments "9"',
            59.181021818,
            [-1.29903810568, -4.924038765, -5],
            [1.29903810568, 4.924038765, 4.698463104],
        ),
        (
            "ECylinder",
            '.Xrange "0","5"\n.YRadius "4"\n.ZRadius "2"\n.Segments "7"',
            109.456407546,
            [0, -3.60387547161, -1.94985582436],
            [5, 4, 1.94985582436],
        ),
        ("ECylinder", '.Xrange "0","5"\n.YRadius "4"\n.ZRadius "2"', 40 * np.pi, [0, -4, -2], [5, 4, 2]),
    ],
)
def test_round_primitive_orientation(kind, fields, volume, lo, hi):
    part = model(body(kind, '.Axis "x"\n' + fields)).solids["part:body"]
    assert part.volume * 1e9 == pytest.approx(volume)
    np.testing.assert_allclose(np.array([part.lo, part.hi]) * 1000, [lo, hi], atol=1e-7)


def test_move_until_contact_and_offset():
    code = (
        box("target", lo=(7, 0, 0), hi=(9, 4, 6))
        + box()
        + transform(
            """
.Vector "1","0","0"
.Touch "True"
.AddNameToActiveTouchSet "part:body"
.AddNameToPassiveTouchSet "part:target"
.TouchOffset "0.5"
""",
            "Translate",
        )
    )
    m = model(code)
    assert m.solids["part:body"].lo == pytest.approx((0.0055, 0, 0))
    assert m.overlaps[0]["volume_m3"] == pytest.approx(12e-9)


@pytest.mark.parametrize("copy_material,count", [("PEC", 1), ("Cu", 2)])
def test_group_only_joins_copies_of_same_material(copy_material, count):
    code = box() + transform(
        f'''
.Vector "1","0","0"
.MultipleObjects "True"
.GroupObjects "True"
.Material "{copy_material}"
''',
        "Translate",
    )
    m = model(code)
    assert len(m.solids) == count
    assert m.solids["part:body"].volume * 1e9 == pytest.approx(72 if count == 1 else 48)
    assert m.solids["part:body"].material == "PEC"
    if count == 2:
        assert m.solids["part:body_1"].material == copy_material


@pytest.mark.parametrize("before", [True, False])
def test_copied_solid_inherits_current_simulation_flag(before):
    disable = 'Solid.SetUseForSimulation "part:body","False"\n'
    copy = transform('.Vector "10","0","0"\n.MultipleObjects "True"', "Translate")
    project = model(box() + (disable + copy if before else copy + disable))
    assert not project.solids["part:body"].active
    assert project.solids["part:body_1"].active is (not before)
    assert project.material_at((0.011, 0.002, 0.003)) == ("Vacuum" if before else "PEC")


def test_nested_extrusions_preserve_picked_side_and_cap_order():
    def extrude(source, number, key, height=3):
        return f'Pick.PickFaceFromId "part:{source}","{number}"\n' + body(
            "Extrude", f'.Mode "Picks"\n.Height "{height}"\n.ClearPickedFace "True"', key
        )

    code = box() + extrude("body", 1, "first") + extrude("first", 2, "side") + extrude("first", 5, "top")
    code += """
Pick.NextPickToDatabase "1"
Pick.PickEndpointFromId "part:side","1"
Pick.NextPickToDatabase "2"
Pick.PickEndpointFromId "part:top","2"
"""
    m = model(code)
    assert [m.parameters[f"{a}p(1)"] for a in "xyz"] == pytest.approx((-3, 0, 9))
    assert [m.parameters[f"{a}p(2)"] for a in "xyz"] == pytest.approx((0, 4, 12))


def test_remove_bore_extends_adjacent_faces():
    cutter = body("Cylinder", '.Axis "z"\n.Xcenter "1"\n.Ycenter "2"\n.OuterRadius "0.5"\n.Zrange "-2","8"', "cut")
    history = (
        box()
        + cutter
        + """
Solid.Subtract "part:body","part:cut"
Pick.PickFaceFromPoint "part:body","1.5","2","3"
Solid.RemoveSelectedFaces
"""
    )
    m = model(history)
    assert m.solids["part:body"].volume * 1e9 == pytest.approx(48)
    assert m.material_at((0.001, 0.002, 0.003)) == "PEC"
    with pytest.raises(ValueError, match="Cannot close"):
        model(box() + 'Pick.PickFaceFromId "part:body","1"\nSolid.RemoveSelectedFaces')


@pytest.mark.parametrize(
    "selector,moved",
    [
        ("part:body", (0, 4)),
        ("solid$part:body", (6, 4)),
        ("component$part", (6, 10)),
        ('solid$part:body"\n.AddName "solid$part:b', (6, 10)),
    ],
)
def test_mixed_global_names(selector, moved):
    p = model(
        box() + box("b", lo=(4, 0, 0), hi=(6, 4, 6)) + transform('.Vector "6","0","0"', "Translate", selector, "Mixed")
    )
    assert [s.lo[0] * 1000 for s in p.solids.values()] == pytest.approx(moved)


def test_attached_wcs_follows_a_copy_and_boolean():
    history = (
        box()
        + """
WCS.ActivateWCS "local"
WCS.MoveWCS "global","3","6","9"
WCS.RotateWCS "w","90"
Solid.AttachActiveWCS "part:body"
"""
        + transform('.Vector "2","0","0"\n.MultipleObjects "True"\n.Repetitions "2"', "Translate")
    )
    history += 'Solid.Add "part:body_1","part:body_2"'
    m = model(history)
    source, copy = m.solids.values()
    assert source.frame.origin == pytest.approx((0.003, 0.006, 0.009))
    assert copy.frame.origin == pytest.approx((0.003, 0.008, 0.009))
    assert np.asarray(copy.frame.basis)[:, 0] == pytest.approx((0, 1, 0))
    assert copy.volume * 1e9 == pytest.approx(72)


@pytest.mark.parametrize(
    "direction,bore,seam",
    [
        ("x", 0, (0, 0, -1)),
        ("y", 0, (1, 0, 0)),
        ("z", 0, (1, 0, 0)),
        ("x", 1, (0, 0, 1)),
        ("y", 1, (0, 0, 1)),
        ("z", 1, (1, 0, 0)),
    ],
)
def test_round_rim_pick_locations(direction, bore, seam):
    fields = f'''
.Axis "{direction}"
.Xcenter "3"
.Ycenter "4"
.Zcenter "5"
.{direction}range "0","6"
.InnerRadius "{bore}"
.OuterRadius "2"
'''
    index = 3 if bore else 2
    code = (
        body("Cylinder", fields)
        + f'''
Pick.NextPickToDatabase "1"
Pick.PickCirclecenterFromId "part:body","{index}"
Pick.NextPickToDatabase "2"
Pick.PickCirclepointFromId "part:body","{index}"
Pick.NextPickToDatabase "3"
Pick.PickMidpointFromId "part:body","{index}"
Pick.NextPickToDatabase "4"
Pick.PickEndpointFromId "part:body","{index}"
'''
    )
    m = model(code)
    centre = np.array((3, 4, 5))
    centre["xyz".index(direction)] = 6
    for pick, sign in enumerate((0, 1, -1, 1), 1):
        assert [m.parameters[f"{a}p({pick})"] for a in "xyz"] == pytest.approx(centre + sign * 2 * np.array(seam))


@pytest.mark.parametrize(
    "sides,kind,radii,first_face,first_bottom,second_vertex",
    [
        (5, "Cylinder", '.OuterRadius "3"', 7, 15, 10),
        (8, "Cylinder", '.OuterRadius "3"', 10, 24, 16),
        (6, "Cone", '.BottomRadius "3"\n.TopRadius "1"', 8, 15, 11),
        (5, "Cylinder", '.OuterRadius "3"\n.InnerRadius "1"', 11, 29, 18),
        (8, "Cylinder", '.OuterRadius "3"\n.InnerRadius "1"', 17, 47, 30),
    ],
)
def test_faceted_round_topology(sides, kind, radii, first_face, first_bottom, second_vertex):
    source = body(kind, f'.Axis "z"\n.Segments "{sides}"\n.Zrange "0","6"\n{radii}')
    m = model(
        source
        + f'''
Pick.NextPickToDatabase "1"
Pick.PickEndpointFromId "part:body","{second_vertex}"
Pick.NextPickToDatabase "2"
Pick.PickMidpointFromId "part:body","{first_bottom}"
Pick.NextPickToDatabase "3"
Pick.PickCenterpointFromId "part:body","{first_face}"
'''
    )
    points = np.array([[m.parameters[f"{a}p({i})"] for a in "xyz"] for i in (1, 2, 3)])
    angle = 2 * np.pi / sides
    second = 3 * np.array([np.cos(angle), np.sin(angle), 0])
    np.testing.assert_allclose(points[0], second, atol=1e-10)
    np.testing.assert_allclose(points[1], (np.array([3, 0, 0]) + second) / 2, atol=1e-10)
    assert np.arctan2(points[2, 1], points[2, 0]) == pytest.approx(angle / 2)


@pytest.mark.parametrize(
    "mode,lo,hi",
    [
        ("Edge", (-2, 0, 0), (0, 1, 3)),
        ("EdgeCenter", (-1, 4, 3), (1, 5, 6)),
        ("RotationEdge", (-1, 2, 3), (1, 3, 6)),
    ],
)
def test_explicit_edge_can_define_a_workplane(mode, lo, hi):
    code = 'Pick.AddEdge "1","2","3","1","6","3"\n' + f'WCS.AlignWCSWithSelected "{mode}"\n'
    part = model(code + box("marker", hi=(1, 2, 3))).solids["part:marker"]
    np.testing.assert_allclose(np.asarray([part.lo, part.hi]) * 1000, [lo, hi], atol=1e-10)


def test_component_copy_keeps_child_names_and_renamed_material():
    from tests.toolboxes._cst_models import dielectric

    code = dielectric("core", 3) + box(material="core") + box("pin", lo=(3, 0, 0), hi=(4, 1, 1))
    code += 'Material.Rename "core", "substrate"\n'
    code += transform(
        '.Vector "5","0","0"\n.MultipleObjects "True"\n.AutoDestination "True"\n.Repetitions "1.75"',
        "Translate", name="part",
    )
    project = model(code)
    assert set(project.solids) == {f"part{s}:{name}" for s in ("", "_1", "_2") for name in ("body", "pin")}
    assert project.solids["part_2:body"].material == "substrate"
    assert project.solids["part_2:pin"].lo[0] == pytest.approx(0.013)


@pytest.mark.parametrize(
    "command,volume",
    [('Solid.ChamferEdge "2","45","False","1"', 40), ('Solid.BlendEdge "2"', 48 - 4 * (4 - np.pi))],
)
def test_edge_treatment_consumes_whole_face(command, volume):
    code = box() + 'Pick.PickEdgeFromId "part:body", "1", "1"\n' + command
    assert model(code).solids["part:body"].volume * 1e9 == pytest.approx(volume)


def test_perforated_sheet_batch_keeps_holes():
    from gprMax.toolboxes.cst.project import parse_project

    base = box("sheet", hi=(66, 3, 0))
    tools = "".join(box(f"slot{i}", lo=(2*i+1, 1, 0), hi=(2*i+2, 2, 0)) for i in range(32))
    entries = [dict(type="vba", code=(base + tools).splitlines())]
    entries.extend(dict(type="vba", code=[f'Solid.Subtract "part:sheet", "part:slot{i}"']) for i in range(32))
    project = parse_project({}, dict(general=dict(length="mm"), history=entries), geometry_only=True)
    assert list(project.solids) == ["part:sheet"]
    assert project.operations["solid.subtract"] == 32
    assert project.solids["part:sheet"].cad().area * 1e6 == pytest.approx(66 * 3 - 32)


def test_mixed_selection_transforms_solids_and_ignores_solver_elements():
    mixed = transform(
        '.AddName "solid$part:body"\n.Vector "1","0","0"', "Translate", "lumpeditem$loads:R", "Mixed"
    )
    project = model(box() + box("temp").replace('.Component "part"', '.Component ""')
                    + 'Component.Delete "default"\n' + mixed)
    assert list(project.solids) == ["part:body"]
    assert project.solids["part:body"].lo == pytest.approx((0.001, 0, 0))


def test_saved_bounds_recover_only_a_unique_extruded_face():
    from gprMax.toolboxes.cst.project import parse_project

    code = box() + 'Pick.PickFaceFromId "part:body", "77"\n'
    code += body("Extrude", '.Mode "Picks"\n.Height "1"\n.KeepMaterials "False"', "cap")
    history = dict(general=dict(length="mm"), history=[dict(type="vba", code=code.splitlines())])
    saved = {"part:cap": ((0, 0, 6), (2, 4, 7))}
    project = parse_project({}, history, geometry_only=True, saved_bodies=saved)
    assert project.solids["part:cap"].volume * 1e9 == pytest.approx(8)
    with pytest.raises(ValueError, match="Unresolved CST face"):
        parse_project({}, history, geometry_only=True, saved_bodies={"part:cap": ((0, 0, 6), (2, 4, 8))})


def test_shelled_body_keeps_picks_on_the_original_rim():
    # IDs refer to the unchanged lower opening, not the new outer corners.
    code = box() + """
Pick.PickFaceFromId "part:body", "1"
Pick.PickFaceFromId "part:body", "2"
Solid.ShellAdvanced "part:body", "Outside", "0.1", "True"
Pick.PickEdgeFromId "part:body", "8", "8"
Pick.PickEndpointFromId "part:body", "8"
WCS.ActivateWCS "local"
WCS.AlignWCSWithSelected "Point"
"""
    project = model(code + box("check", hi=(0.1, 0.1, 0.1)))
    from gprMax.toolboxes.cst.coordinates import BRICK_VERTICES
    np.testing.assert_allclose(project.solids["part:check"].lo, BRICK_VERTICES[7] * np.array([2,4,6]) * .001)
