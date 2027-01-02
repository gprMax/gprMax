"""CST 2024.5 wire commands, measured solid areas and volumes."""

import numpy as np
import pytest

from gprMax.toolboxes.cst import read_geometry
from testing.other_codes.cst.geometry.cases import wire_link
from tests.toolboxes._cst_models import SOLVER, box, dielectric, model, transform
from tests.toolboxes.test_cst import _project

pytest.importorskip("OCP")


def bond(kind="Spline", end=0, position=0.5, alpha=60, beta=30, picked=False, **kwargs):
    return wire(
        f"""
 .Type "Bondwire"
 .BondWireType "{kind}"
 .Point1 "0","0","0","{picked}"
 .Point2 "10","0","{end}","{picked}"
 .Height "3"
 .RelativeCenterPosition "{position}"
 .Alpha "{alpha}"
 .Beta "{beta}"
    """,
        **kwargs,
    )


def wire(fields, cap="natural", solid=True):
    return f"""
With Wire
 .Reset
 .Name "link"
 {fields}
 .Radius "0.2"
 .SolidWireModel "{solid}"
 .Material "PEC"
 .Termination "{cap}"
 .Add
End With
"""


def convert(keep=False, material=""):
    extra = f'.Material "{material}"' if material else ""
    return f"""
With Wire
 .Reset
 .Name "link"
 .SolidName "part:link"
 {extra}
 .KeepWire "{keep}"
 .ConvertToSolidShape
End With
"""


def path(points, cap):
    fields = "\n".join(f'.Point "{x}","{y}","{z}"' for x, y, z in points)
    return f"""
Curve.NewCurve "sketch"
With Polygon3D
 .Reset
 .Name "edge"
 .Curve "sketch"
 {fields}
 .Create
End With
""" + wire('.Type "Curvewire"\n.Curve "sketch:edge"', cap=cap)


def check(solid, volume, area):
    assert solid.volume * 1e9 == pytest.approx(volume, rel=8e-6)
    assert solid.cad().area * 1e6 == pytest.approx(area, rel=5e-5)


@pytest.mark.parametrize(
    "options,volume,area",
    [
        (dict(), 1.51342983156, 15.3855995101),
        (dict(position=0.25), 1.54879913482, 15.7393471900),
        (dict(kind="JEDEC4"), 1.69645925661, 17.2159277417),
        (dict(kind="JEDEC5"), 1.57189283652, 15.9702596091),
        (dict(kind="JEDEC5", alpha=75, beta=45), 1.88341845259, 19.0855134219),
        (dict(kind="JEDEC4", cap="extended"), 1.68752184008, 17.2127320757),
        (dict(kind="JEDEC5", cap="extended", end=2), 1.66113048099, 16.9154851672),
        (dict(cap="extended", end=2), 1.52573907970, 15.5469974246),
    ],
)
def test_bond_converted_to_solid(options, volume, area):
    scene = model(bond(**options) + convert())
    assert not scene.wires
    check(scene.solids["part:link"], volume, area)


def test_bond_on_picked_points_and_local_frame():
    start = 'Pick.PickPointFromCoordinates "1","0","0"\nPick.PickPointFromCoordinates "9","-2","1"\n'
    fixture = model(start + bond(picked=True))
    check(fixture.solids["Wires:link"], 1.33474071014, 13.5986729588)
    assert np.array(fixture.wires["link"]["ends"]) * 1e3 == pytest.approx(np.array([[1, 0, 0], [9, -2, 1]]))
    local = 'WCS.ActivateWCS "local"\nWCS.MoveWCS "global","1","2","3"\nWCS.RotateWCS "u","90"\n'
    scene = model(local + bond(kind="JEDEC4", end=1))
    assert np.array(scene.wires["link"]["ends"]) * 1e3 == pytest.approx(np.array([[1, 2, 3], [11, 1, 3]]))
    assert scene.material_at((0.001, 0, 0.003)) == "PEC"
    assert scene.wires["link"]["length"] * 1000 == pytest.approx(3 + 1.25 + np.hypot(8.75, 2))


def test_wire_material_folder_conversion_and_delete():
    command = (
        bond()
        + convert(True, "A")
        + """
Wire.NewFolder "f"
With Wire
 .Reset
 .ChangeMaterial "link","B"
 .Rename "link","f:test"
End With
Wire.RenameFolder "f","signal"
"""
    )
    scene = model(command)
    assert scene.wires["signal:test"]["solid_name"] == "Wires/signal:test"
    assert scene.solids["Wires/signal:test"].material == "B"
    assert scene.solids["part:link"].material == "A"
    assert not model(command + 'Wire.DeleteFolder "signal"').wires
    assert not model(command + 'Wire.Delete "signal:test"').wires
    assert list(model(wire_link()).solids) == ["part:board", "part:left", "part:right", "part:link"]


def test_thin_wire_is_inspectable_only():
    command = SOLVER + box() + bond(solid=False)
    scene = model(command)
    assert scene.wires["link"]["radius"] == pytest.approx(0.0002)
    assert not scene.wires["link"]["solid"]
    assert "Wires:link" not in scene.solids
    with pytest.raises(ValueError, match="thin-wire"):
        model(command, geometry_only=False)
    with pytest.raises(ValueError, match="positive-radius"):
        model(command + convert())


def test_step_without_separate_wires(tmp_path):
    source = _project(tmp_path, box() + bond(kind="JEDEC4"))
    step, mapping = model(box()).write_step(tmp_path / "board.step")
    scene = read_geometry(source, step=step, step_materials=mapping)
    assert set(scene.solids) == {"part:body", "Wires:link"}
    assert scene.wires["link"]["solid"]
    check(scene.solids["Wires:link"], 1.69645925661, 17.2159277417)
    own, materials = scene.write_step(tmp_path / "combined.step")
    duplicate = read_geometry(source, step=own, step_materials=materials)
    assert set(duplicate.solids) == set(scene.solids)


@pytest.mark.parametrize("target,prefix", [("Wire", ""), ("Mixed", "wire$"), ("Mixed", "wireitem$")])
@pytest.mark.parametrize(
    "local,centre", [(False, [2.546623, 1.021478, 1.542510]), (True, [2.908371, 1.021478, 1.701558])]
)
def test_scale_about_swept_wire_bounds(target, prefix, local, centre):
    # Measured with a 0.2 mm conductor. The bend is not symmetric about its path bounds.
    points = [(-1, 0, 2), (4, 2, 3), (6, 0, 0)]
    start = 'WCS.ActivateWCS "local"\nWCS.MoveWCS "global","3","4","5"\nWCS.RotateWCS "v","31"\n' if local else ""
    code = (
        path(points, "natural")
        + start
        + transform('.Origin "ShapeCenter"\n.ScaleFactor "2","3","1"', "Scale", prefix + "link", target)
    )
    info = model(code).wires["link"]
    assert info["radius"] == pytest.approx(0.0004)
    assert np.array(info["ends"]) * 1000 == pytest.approx(2 * np.array(points[::2]) - centre, abs=1e-6)


@pytest.mark.parametrize(
    "op,field,start",
    [
        ("Translate", '.Vector "1","3","2"', [0, 3, 4]),
        ("Rotate", '.Angle "0","0","90"', [3, -2, 2]),
        ("Mirror", '.PlaneNormal "1","0","1"', [-3, 0, 0]),
        ("Scale", '.ScaleFactor "2","2","2"', [-4, -1, 7]),
    ],
)
def test_direct_wire_transform_before_pick_and_conversion(op, field, start):
    command = (
        path([(-1, 0, 2), (4, 2, 3)], "natural")
        + f"""
With Transform
 .Reset
 .Name "link"
 .Origin "Free"
 .Center "2","1","-3"
 {field}
 .{op}Wire
End With
"""
    )
    scene = model(command + convert(keep=True))
    assert np.array(scene.wires["link"]["ends"][0]) * 1000 == pytest.approx(start)
    assert scene.solids["part:link"].volume * 1e9 == pytest.approx(5.50630998 if op == "Scale" else 0.68828875)


def test_step_tracks_converted_wire_copies(tmp_path):
    move = transform(
        '.Vector "0","4","0"\n.MultipleObjects "True"\n.Repetitions "2"\n.Material "A"',
        "Translate",
        "wire$link",
        "Mixed",
    )
    code = dielectric("A", 3) + box() + bond("JEDEC4") + move + convert().replace("link", "link_1")
    source = _project(tmp_path, code)
    # CST's native STEP writer includes the converted copy, excluding the others.
    step, mapping = model(code + 'Wire.Delete "link"\nWire.Delete "link_2"').write_step(tmp_path / "parts.step")
    scene = read_geometry(source, step=step, step_materials=mapping)
    assert set(scene.solids) == {"part:body", "Wires:link", "part:link_1", "Wires:link_2"}
    assert scene.wires["link_2"]["material"] == "A"
    assert scene.wires["link"]["material"] == "PEC"
    assert scene.solids["part:link_1"].material == "A"
    assert scene.wires["link_2"]["ends"][0] == pytest.approx((0, 0.008, 0))


@pytest.mark.parametrize("solid", [True, False])
def test_disabled_wire_is_not_simulated(solid):
    code = SOLVER + box() + bond(solid=solid) + 'Wire.SetUseForSimulation "link","False"'
    scene = model(code, geometry_only=False)
    assert not scene.wires["link"]["active"]
    assert "Wires:link" not in scene.resolved_solids()


@pytest.mark.parametrize(
    "points,volume,area",
    [
        ([(0, 0, 0), (5, 0, 3), (10, 0, 1)], 1.41922857, 14.47314855),
        ([(0, 0, 3), (5, 0, 0), (10, 0, 1)], 0.03609704342, 0.92466825527),
        ([(0, 0, 0), (5, 0, 0), (10, 0, 0)], 1.29014736, 13.06902544),
        ([(0, 0, 0), (5, 0, 1)], 0.03609704342, 0.92466825527),
        ([(0, 0, 1), (5, 0, 0)], 0.63817504, 6.75202575),
        ([(0, 0, 0), (5, 0, 0.2)], 0.66233137711, 6.79086467),
        ([(0, 0, 0), (5, 0, 0.5)], 0.06224246024, 1.627921773),
        ([(0, 0, 3), (0, 0, 0)], 0.03351031221, 0.753982237),
        ([(0, 0, 0), (2, 0, 1), (0, 0, 3)], 0.66993354, 6.86688697),
        ([(0, 0, 3), (2, 1, 1), (0, 0, 0)], 0.71831364, 7.35068557),
        ([(0, 0, 0), (2, 0, 1), (2, 0, 2), (0, 0, 3), (0, 0, 5)], 0.01675516, 0.37699112),
        ([(0, 0, 0), (5, 0, 3), (7, 0, 3), (7, 0, 2)], 1.143240388, 11.59995627),
    ],
)
def test_one_end_clipped_in_working_plane(points, volume, area):
    start = 'WCS.ActivateWCS "local"\nWCS.RotateWCS "u","90"\n'
    scene = model(start + path(points, "extended"))
    assert scene.wires["link"]["type"] == "Curvewire"
    check(scene.solids["Wires:link"], volume, area)


@pytest.mark.parametrize(
    "cap,volume,area",
    [
        ("natural", 1.884958068, 19.10088333),
        ("rounded", 1.918468514, 19.35221082),
        ("extended", 1.918468514, 19.35221082),
    ],
)
def test_curve_wire_corner(cap, volume, area):
    scene = model(path([(0, 0, 0), (10, 0, 0), (10, 5, 0)], cap) + convert())
    check(scene.solids["part:link"], volume, area)


def test_wire_picks_start_at_zero_and_use_nearest_end():
    scene = model(
        path([(1, 2, 3), (3, 4, 5), (5, 6, 9)], "natural")
        + """
Pick.NextPickToDatabase "1"
Pick.PickWireEndpointFromId "link","0"
Pick.NextPickToDatabase "2"
Pick.PickWireEndpointFromId "link","1"
Pick.NextPickToDatabase "3"
Pick.PickWireEndpointFromPoint "link","12","11","10"
"""
    )
    assert [[scene.parameters[f"{a}p({i})"] for a in "xyz"] for i in (1, 2, 3)] == [[1, 2, 3], [5, 6, 9], [5, 6, 9]]
