"""Independent owner and measure checks for the HF tetrahedral overlap rules."""

import numpy as np
import pytest

from gprMax.toolboxes.cst import build_scene
from testing.other_codes.cst.geometry.cases import four_way
from tests.toolboxes._cst_models import (
    CYLINDER,
    HOLE,
    SOLVER,
    body,
    box,
    curve,
    dielectric,
    model,
    transform,
)

pytest.importorskip("OCP")

MATERIALS = (
    dielectric("A", 2)
    + dielectric("B", 4)
    + """
With Material
 .Name "Cu"
 .Type "Lossy Metal"
 .Kappa "5.8e7"
 .Create
End With
With Material
 .Name "Metal"
 .Type "PEC"
 .Create
End With
With Material
 .Name "Zs"
 .Type "Lossy Metal"
 .SetTabulatedSurfaceImpedanceModel "Opaque"
 .AddTabulatedSurfaceImpedanceFittingValue "2","45","0","1"
 .AddTabulatedSurfaceImpedanceFittingValue "3","45","0","1"
 .Create
End With
With Material
 .Name "R"
 .Type "Ohmic Sheet"
 .OhmicSheetImpedance "25","0"
 .Create
End With
"""
)
CONDUCTIVITY = """
With MeshSettings
 .SetMeshType "All"
 .Set "PrioritizationScheme", "ElectricConductivity"
End With
"""


@pytest.mark.parametrize(
    "a,b,owner",
    [
        ("Cu", "A", "Cu"),
        ("Zs", "B", "Zs"),
        ("Metal", "Zs", "Metal"),
        ("PEC", "Cu", "PEC"),
        ("A", "B", "B"),
        ("B", "A", "A"),
        ("Vacuum", "A", "A"),
        ("A", "Vacuum", "Vacuum"),
    ],
)
@pytest.mark.parametrize("reverse", [True, False])
def test_default_hf_tetrahedral_priority(a, b, owner, reverse):
    parts = [box("first", a, (-8, -8, -8), (4, 8, 8)), box("second", b, (-4, -7, -7), (8, 7, 7))]
    if reverse:
        parts.reverse()
    m = model(SOLVER + MATERIALS + "".join(parts), geometry_only=False)
    assert m.material_at((0, 0, 0)) == owner
    assert m.material_at((-0.006, 0, 0)) == a
    assert m.material_at((0.006, 0, 0)) == b
    assert len(m.overlaps) == 1
    assert m.overlaps[0]["volume_m3"] == pytest.approx(1568e-9)
    assert m.overlaps[0]["material"] == owner
    assert sum(s.volume for s in m.resolved_solids().values()) == pytest.approx((3072 + 2352 - 1568) * 1e-9)
    assert [s.material for s in m.ordered_solids()][-1] == owner
    solids = build_scene(m).dgtd_domain.make_spec().solid_cad["solids"]
    expected = {"PEC": "pec", "Metal": "pec", "Vacuum": "free_space"}.get(owner, owner)
    assert solids[-1][1]["material_id"] == expected


@pytest.mark.parametrize("first,second", [("zz", "aa"), ("part2", "part10"), ("b", "a")])
def test_name_ties_do_not_depend_on_material_or_object_order(first, second):
    m = model(MATERIALS + box(first, "A") + box(second, "B"))
    assert m.material_at((0.001, 0.001, 0.001)) == "A"
    assert list(m.resolved_solids()) == ["part:" + first]


def test_conductivity_sort_is_distinct_from_defaulthf():
    code = dielectric("first", 2, 0.2) + dielectric("last", 4, 0.001)
    shapes = box("a", "first") + box("z", "last")
    point = (0.001,) * 3
    assert model(code + shapes).material_at(point) == "last"
    assert model(code + shapes + CONDUCTIVITY).material_at(point) == "first"
    equal = MATERIALS + box("a", "A") + box("b", "B")
    assert model(equal + CONDUCTIVITY).material_at(point) == "A"
    with pytest.raises(ValueError, match="priority scheme"):
        model(code + shapes + CONDUCTIVITY.replace("ElectricConductivity", "unrecognised"))


def test_three_way_partial_overlap_is_subtracted_only_once():
    m = model(
        MATERIALS
        + box("box", "A", hi=(10, 10, 10))
        + box("wall", "Cu", hi=(6, 10, 10))
        + box("pad", "PEC", (4, 0, 0), (7, 10, 10))
    )
    assert len(m.overlaps) == 3
    assert m.material_at((0.005, 0.005, 0.005)) == "PEC"
    assert m.material_at((0.003, 0.005, 0.005)) == "Cu"
    assert m.material_at((0.008, 0.005, 0.005)) == "A"
    regions = m.resolved_solids()
    assert {s.material: s.volume * 1e9 for s in regions.values()} == pytest.approx({"A": 300, "Cu": 400, "PEC": 300})
    assert m.solids["part:box"].volume == pytest.approx(1e-6)


def test_insert_repeated_arc_segments_has_no_spurious_common_volume():
    """Coincident full-period surfaces on the shaft can leave a false overlap at the seam."""
    code = body("Cylinder", '.Axis "z"\n.OuterRadius "5"\n.Zrange "0","12"', "shaft", "Vacuum")
    code += 'WCS.ActivateWCS "local"\nWCS.MoveWCS "global",0,0,3\n'
    code += curve("Polygon3D", ".Point 0,1.5,0\n.Point 0,5,0\n.Point 0,5,1\n.Point 0,1.5,1\n.Point 0,1.5,0")
    code += curve("Arc", '.Orientation "Clockwise"\n.X1 0\n.Y1 5\n.UseAngle "True"\n.Angle 45', "path")
    code += body("SweepCurve", '.Path "sketch:path"\n.Curve "sketch:profile"\n.ProjectProfileToPathAdvanced "True"')
    code += transform('.Origin "Free"\n.Center 0,0,0\n.PlaneNormal 1,0,0\n.MultipleObjects "True"', "Mirror")
    code += 'Solid.Add "part:body","part:body_1"\nWCS.ActivateWCS "global"\n'
    code += transform(
        '.Origin "Free"\n.Center 0,0,0\n.Angle 0,0,90\n.MultipleObjects "True"\n.GroupObjects "True"\n.Repetitions 3',
        "Rotate",
    )
    project = model(code + 'Solid.Insert "part:shaft","part:body"')
    assert not project.overlaps
    resolved = project.resolved_solids()
    assert sum(s.volume for s in resolved.values()) * 1e9 == pytest.approx(300 * np.pi)
    assert resolved["part:body"].volume * 1e9 == pytest.approx((25 - 1.5**2) * np.pi)
    assert project.material_at((0, 0, 0.0035)) == "Vacuum"
    assert project.material_at((0.003, 0, 0.0035)) == "PEC"


def test_a_slot_and_a_bore_are_empty_even_if_the_bounding_boxes_overlap():
    plug = box("plug", "A", (0.6, 1.1, 0), (1.4, 2.9, 6))
    m = model(MATERIALS + HOLE + plug)
    assert not m.overlaps
    assert m.material_at((0.001, 0.002, 0.001)) == "A"
    assert m.material_at((0.00055, 0.002, 0.001)) == "Vacuum"
    inner = body(
        "Cylinder", CYLINDER.replace('Radius "1"', 'Radius "0"').replace('Radius "3"', 'Radius "0.9"'), "plug", "A"
    )
    m = model(SOLVER + MATERIALS + inner + body("Cylinder", CYLINDER), geometry_only=False)
    assert not m.overlaps
    assert m.material_at((0, 0, 0.002)) == "A"
    solids = build_scene(m).dgtd_domain.make_spec().solid_cad["solids"]
    assert [k for k, _ in solids] == ["CADGeometry", "CADGeometry"]


@pytest.mark.parametrize("reverse", [False, True])
def test_batch_ownership_across_four_intersecting_volumes(reverse):
    m = model(four_way(reverse))
    points = 0.001 * np.array([[x + 0.5, 2, 1] for x in range(-1, 8)])
    assert m.owners_at(points).tolist() == [None, "part:base", "part:rib", "part:loss", *(["part:wall"] * 4), None]
    assert m.materials_at(points).tolist() == ["Vacuum", "A", "B", "Zs", *(["PEC"] * 4), "Vacuum"]
    assert m.materials_at(points[::-1]).tolist() == [m.material_at(p) for p in points[::-1]]
    assert {s.material: s.volume * 1e9 for s in m.resolved_solids().values()} == pytest.approx(
        dict(A=15, B=15, Zs=15, PEC=60)
    )


def test_batch_queries_on_curves_pockets_and_buried_sheets():
    cylinder = body("Cylinder", CYLINDER, "tube", "Cu")
    sheet = box("foil", "PEC", (-4, -4, 3), (4, 4, 3))
    m = model(MATERIALS + cylinder + sheet)
    points = 0.001 * np.array([[0, 0, 3], [2, 0, 3], [3, 0, 3], [3.5, 0, 3], [4.1, 0, 3], [2, 0, 2], [0, 0, 2]])
    assert m.materials_at(points).tolist() == ["PEC", "Cu", "PEC", "PEC", "Vacuum", "Cu", "Vacuum"]
    assert m.materials_at(points[:0]).size == 0
    for invalid in ([[0, 0]], [[1, 2, np.nan]], [0, 0, 0]):
        with pytest.raises(ValueError, match="xyz"):
            m.owners_at(invalid)


@pytest.mark.parametrize("a,b,owner", [("Cu", "PEC", "Cu"), ("PEC", "Cu", "Cu"), ("R", "PEC", "R")])
def test_coincident_sheets(a, b, owner):
    m = model(MATERIALS + box("first", a, (-8, -8, 0), (4, 8, 0)) + box("second", b, (-4, -7, 0), (8, 7, 0)))
    assert m.material_at((0, 0, 0)) == owner
    assert m.overlaps[0]["area_m2"] == pytest.approx(112e-6)
    assert sum(s.cad().area for s in m.resolved_solids().values()) == pytest.approx(248e-6)


@pytest.mark.parametrize("wall,sheet", [("PEC", "Cu"), ("Cu", "PEC")])
def test_sheet_on_surface_and_sheet_buried_inside_wall(wall, sheet):
    part = box("sheet", sheet, (-4, -7, 0), (8, 7, 0))
    for top, owner, area in ((8, wall, 56), (0, sheet, 168)):
        m = model(MATERIALS + box("first", wall, (-8, -8, -8), (4, 8, top)) + part)
        assert m.material_at((0, 0, 0)) == owner
        assert m.material_at((0.006, 0, 0)) == sheet
        assert m.resolved_solids()["part:sheet"].cad().area == pytest.approx(area * 1e-6)


def test_buried_sheet_uses_highest_volume_even_if_boxes_start_in_reverse_order():
    code = box("plate", "R", (-6, -3, 0), (6, 3, 0))
    code += box("shield", "PEC", (-5, -4, -2), (2, 4, 2))
    code += box("trace", "Cu", (-2, -4, -2), (5, 4, 2))
    m = model(MATERIALS + code)
    assert sum(bool(pair.get("buried")) for pair in m.overlaps) == 2
    assert m.material_at((0, 0, 0)) == "PEC"
    assert m.material_at((0.004, 0, 0)) == "Cu"
    assert m.material_at((0.0055, 0, 0)) == "R"
    assert m.resolved_solids()["part:plate"].cad().area == pytest.approx(12e-6)


def test_analytic_contact_with_sheet_and_vacuum_background():
    m = model(MATERIALS + box("substrate", "A") + box("plate", "PEC", (0, 0, 6), (2, 4, 6)))
    assert m.material_at((0.001, 0.001, 0.006)) == "PEC"
    assert m.material_at((0.001, 0.001, 0.005)) == "A"
    assert m.material_at((0.001, 0.001, 0.007)) == "Vacuum"
    with pytest.raises(ValueError, match="finite xyz"):
        m.material_at((0, np.nan, 0))


def test_combined_mesh_properties_can_disable_a_solid():
    command = """Solid.SetSolidLocalMeshProperties "part:wall","PBA","True","3","True","True","0","0","0","0","0","0","False","1","False","1","False","False","True","False"
"""
    code = SOLVER + MATERIALS + box("wall") + box("core", "B") + command
    m = model(code, geometry_only=False)
    assert not m.solids["part:wall"].active and not m.overlaps
    assert list(m.resolved_solids()) == ["part:core"]
    assert m.material_at((0.001, 0.002, 0.003)) == "B"
    spec = build_scene(m).dgtd_domain.make_spec()
    assert [params["material_id"] for _, params in spec.solid_cad["solids"]] == ["B"]
    enabled = model(code + 'Solid.SetUseForSimulation "part:wall", "True"')
    assert enabled.material_at((0.001, 0.002, 0.003)) == "PEC"
    assert enabled.overlaps[0]["volume_m3"] == pytest.approx(48e-9)


def test_individual_automesh_priority_does_not_overrule_hf_ownership():
    m = model(MATERIALS + box("first", "A") + box("second", "B") + 'Solid.SetPriority "part:first","3"')
    assert m.material_at((0.001, 0.002, 0.003)) == "B"


def test_nonvacuum_background_probe_and_solver_limits():
    source = (
        SOLVER
        + box()
        + """
With Background
 .Type "Normal"
 .Epsilon "er"
End With
"""
    )
    project = model(source, params={"er": 2}, geometry_only=False)
    assert project.material_at((0.001, 0.002, 0.003)) == "PEC"
    assert project.material_at((0.03, 0, 0)) == "Background"
    with pytest.raises(ValueError, match="vacuum background"):
        build_scene(project)
    assert model(source, params={"er": 1}).material_at((0.03, 0, 0)) == "Vacuum"


def test_warn_when_volume_uses_ohmic_sheet():
    m = model(SOLVER + MATERIALS + box("foil", "R"), geometry_only=False)
    with pytest.warns(UserWarning, match="Ohmic Sheet.*part:foil"):
        build_scene(m)
