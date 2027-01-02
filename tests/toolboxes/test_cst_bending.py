"""CST cylindrical FlexBend, Bend and layer stackup reference measurements."""

import math

import numpy as np
import pytest

from testing.other_codes.cst.geometry.cases import cylindrical_patch, flexible_board
from tests.toolboxes._cst_models import body, box, model

pytest.importorskip("OCP")


def flex(angle=90, *, radius=0, centered=False, limits=""):
    return f"""
With Bending
 .Reset
 .Shape "part:body"
 .Centralized "{centered}"
 .Angle "{angle}"
 .Radius "{radius}"
 {limits}
 .FlexBend
End With
"""


BASE = box(lo=(-4, -2, -1), hi=(12, 3, 0))


@pytest.mark.parametrize(
    "command,volume,area",
    [
        (flex(), 83.926992617, 211.42477796),
        (flex(-90), 76.0730169, 192.57522204),
        (flex(centered=True), 82.61799679, 208.28318531),
        (flex(-90, centered=True), 77.38200885, 195.71681469),
        (flex(0, radius=10), 83, 209.2),
        (flex(0, radius=10, centered=True), 84, 211.6),
        (flex(0, radius=10, limits='.ULength "6"'), 81.5, 205.6),
        (flex(0, radius=10, centered=True, limits='.ULength "6"\n.VLength "3"'), 81.5, 205.6),
        (flex(90, limits='.ULength "18"'), 82.61799627, 208.28318531),
        (flex(90, centered=True, limits='.ULength "18"'), 82.83615793, 208.80678408),
    ],
)
def test_angle_radius_and_limits(command, volume, area):
    obj = model(BASE + command).solids["part:body"]
    assert obj.volume * 1e9 == pytest.approx(volume)
    assert obj.cad().area * 1e6 == pytest.approx(area)


@pytest.mark.parametrize(
    "x,length,volume", [(4, 12, 80.57980678), (0, 12, 80.68255416), (-2, 12, 80.7853975), (6, 6, 80.57977683)]
)
def test_holes_across_tangent_boundaries(x, length, volume):
    tool = body("Cylinder", f'.Xcenter {x}\n.Zrange -2,2\n.OuterRadius 1\n.Axis "z"', "tool")
    code = BASE + tool + 'Solid.Subtract "part:body","part:tool"\n' + flex(limits=f".ULength {length}")
    obj = model(code).solids["part:body"]
    assert obj.volume * 1e9 == pytest.approx(volume)
    assert obj.dimension == 3


def test_drilled_sheet_conserves_area():
    sheet = box(lo=(-4, -2, 0), hi=(12, 3, 0))
    tool = body("Cylinder", '.Xcenter 4\n.Zrange -2,1\n.OuterRadius 1\n.Axis "z"', "tool")
    code = sheet + tool + 'Solid.Subtract "part:body","part:tool"\n' + flex()
    obj = model(code).solids["part:body"]
    assert obj.dimension == 2
    assert obj.cad().area * 1e6 == pytest.approx(80 - math.pi, abs=1.0e-7)


def test_multilayer_flex_in_tilted_wcs():
    project = model(flexible_board())
    base = project.solids["part:base"]
    foil = project.solids["part:foil"]
    assert base.material == "B"
    assert base.volume * 1e9 == pytest.approx(122)
    assert foil.material == "PEC"
    assert foil.volume * 1e9 == pytest.approx(16.1744791)
    # Map probes independently through the cylinder and two WCS rotations.
    u, w = map(math.radians, (20, -12))
    cx, sx, cz, sz = math.cos(u), math.sin(u), math.cos(w), math.sin(w)
    axes = np.array([[cz, -sz, 0], [cx * sz, cx * cz, -sx], [sx * sz, sx * cz, cx]])

    def probe(x, y, z):
        r = 12 - z
        return (np.array([3, -4, 2]) + axes @ [r * math.sin(x / 12), y, 12 - r * math.cos(x / 12)]) / 1000

    assert project.material_at(probe(4, 0, -0.5)) == "B"
    assert project.material_at(probe(4, 0, 0.125)) == "Vacuum"
    assert project.material_at(probe(4, 1, 0.125)) == "PEC"


@pytest.mark.parametrize("stretch,radius", [(True, 5), (False, 5.5)])
def test_layer_stackup_on_target(stretch, radius):
    code = cylindrical_patch().replace('.FlexBending "True"', f'.FlexBending "{stretch}"')
    project = model(code)
    rod = project.solids["part:rod"]
    film = project.solids["part:film"]
    trace = project.solids["part:trace"]
    assert (rod.material, film.material, trace.material) == ("A", "B", "Cu")
    assert rod.volume * 1e9 == pytest.approx(400 * math.pi)
    assert film.volume * 1e9 == pytest.approx(23.625)
    assert trace.volume * 1e9 == pytest.approx(20 * 0.25 * 5.625 / radius)
    assert project.material_at((0.005625, 0, 0.0005)) == "Cu"
    assert project.material_at((0.0053, 0, 0.0005)) == "B"
    assert project.material_at((0.0049, 0, 0.0005)) == "A"


@pytest.mark.parametrize("side", [1, -1])
def test_sheet_on_cylinder(side):
    target = body("Cylinder", '.Zrange -7,9\n.OuterRadius 5\n.Axis "z"', "rod", "A")
    sheet = box(lo=(side * 5, -4, -2), hi=(side * 5, 5, 3))
    code = (
        sheet
        + target
        + """
With Bending
 .Reset
 .Sheet "part:body"
 .Solid "part:rod"
 .Faces "2"
 .Bend
End With
"""
    )
    part = model(code).solids["part:body"]
    assert part.dimension == 2
    assert part.cad().area * 1e6 == pytest.approx(45)
    assert np.array([part.lo[1], part.hi[1]]) * 1000 == pytest.approx(5 * np.sin([-0.8, 1.0]))


@pytest.mark.parametrize(
    "command,reason",
    [
        (flex(90, radius=1), "either"),
        (flex(0, radius=-10), "positive"),
        (flex(320), "intersects itself"),
        (flex(0, radius=0.5), "full turn"),
        (flex(90, limits='.ULength "6"\n.VLength "2"'), "Partial CST bending"),
    ],
)
def test_unresolved_bends_raise(command, reason):
    with pytest.raises(ValueError, match=reason):
        model(BASE + command)


@pytest.mark.parametrize("direction,y", [("u", 0), ("v", 0), ("v", 1), ("v", -1)])
def test_wrap_projects_wcs_origin_onto_cylinder(direction, y):
    code = body("Cylinder", '.Zrange -7,9\n.OuterRadius 5\n.Axis "z"', "rod", "A")
    code += box(lo=(5, -4, -2), hi=(5, 5, 3))
    code += f"""
WCS.ActivateWCS "local"
WCS.MoveWCS "global",5,{y},0
WCS.RotateWCS "v",90
With Bending
 .Reset
 .Sheet "part:body"
 .Solid "part:rod"
 .Faces "2"
 .WrapDirection "{direction}"
 .Wrap
End With
"""
    part = model(code).solids["part:body"]
    # CST reports two-sided area and bounds expanded by its surface fit.
    area, low, high = {
        0: (90.02254553, -3.58768738, 4.20831342),
        1: (90.02548718, -3.597043, 4.20104016),
        -1: (90.02253041, -3.5792777, 4.21582528),
    }[y]
    assert part.cad().area * 2e6 == pytest.approx(area, abs=0.003)
    assert np.array([part.lo[1], part.hi[1]]) * 1000 == pytest.approx([low, high], abs=0.0015)


def test_whole_revolution_closes_on_cylindrical_target():
    code = body("Cylinder", '.Zrange -7,9\n.OuterRadius 5\n.Axis "z"', "rod", "A")
    code += box(lo=(5, -16, -3), hi=(5.1, 17, 2))
    code += """
With Bending
 .Reset
 .Sheet "part:body"
 .Solid "part:rod"
 .Faces "2"
 .Bend
End With
"""
    part = model(code).solids["part:body"]
    assert part.volume * 1e9 == pytest.approx(math.pi * 5 * (5.1**2 - 5**2))


def test_target_leaves_a_separate_layer_in_place():
    code = body("Cylinder", '.Zrange -7,9\n.OuterRadius 5\n.Axis "z"', "rod", "A")
    code += box(lo=(5, -4, -12), hi=(5.5, 5, -8))
    code += """
With Bending
 .Reset
 .Shape "part:body"
 .Solid "part:rod"
 .Faces "2"
 .Bend
End With
"""
    part = model(code).solids["part:body"]
    assert part.volume * 1e9 == pytest.approx(18)
    assert np.array(part.lo) * 1000 == pytest.approx([5, -4, -12])
