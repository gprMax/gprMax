"""CST 2024 Rotate measurements, including section placement from STEP."""

import numpy as np
import pytest

from tests.toolboxes._cst_models import body, box, model

pytest.importorskip("OCP")


def rotate(angle, height, ratio, steps=0, *, profile="", delete=False):
    return body(
        "Rotate",
        f"""
        .Mode "{"Pointlist" if profile else "Picks"}"
        .Angle "{angle}"
        .Height "{height}"
        .RadiusRatio "{ratio}"
        .NSteps "{steps}"
        .UseAdvancedSegmentedRotation "True"
        .ClearPickedFace "True"
        .DeleteBaseFaceSolid "{delete}"
        {profile}""",
    )


def check(code, volume, area):
    cad = model(code).solids["part:body"].cad()
    assert cad.volume * 1e9 == pytest.approx(volume, rel=2e-6)
    assert cad.area * 1e6 == pytest.approx(area, rel=2e-6)
    return cad


AXIS = 'Pick.AddEdge "0","0","-3","0","0","6"\n'
PICK = 'Pick.PickFaceFromPoint "part:stock","5","0","1"\n'
BASE = box("stock", lo=(4, -3, -1), hi=(6, 0, 2))


@pytest.mark.parametrize(
    "args,volume,area",
    [
        ((120, 4, 1.4), 70.64456891, 134.48905944),
        ((-120, 4, 1.4), 77.96006752, 146.26296795),
        ((180, -6, 0.7), 84.32586836, 157.08899204),
        ((90, 3, 1), 47.12388980, 92.77900325),
        ((120, 3, 1.4, 8), 65.89606232, 129.46086529),
        ((-120, 3, 1.4, 8), 72.18467349, 139.05478569),
        # No extra seam caps on a closed faceted rotation.
        ((360, 0, 1, 6), 155.88457268, 283.92304845),
    ],
)
def test_picked_rotation(args, volume, area):
    check(BASE + PICK + AXIS + rotate(*args, delete=True), volume, area)


def test_axis_projected_to_profile_and_parent_controls_start():
    from gprMax.cad import occ
    from gprMax.toolboxes.cst.topology import centre, normal

    base = box("stock", lo=(4, 0.25, -1), hi=(6, 1.25, 2))
    pick = 'Pick.PickFaceFromPoint "part:stock","5","1.25","1"\n'
    cad = check(base + AXIS + pick + rotate(120, 4, 1.4), 72.54605960, 137.70756978)
    ends = [face for face in occ.parts(cad.shape(), "Face") if abs(occ.properties(face)[0] - 6) < 1e-5]
    assert len(ends) == 2
    start, end = sorted(ends, key=lambda face: centre(face)[2])
    np.testing.assert_allclose(centre(start), [4.880372, 0.763494, 0.309519], atol=2e-6)
    np.testing.assert_allclose(centre(end), [-2.822715, 7.559628, 4.312359], atol=2e-6)
    np.testing.assert_allclose(normal(end), [-0.886227, -0.455012, -0.086978], atol=2e-6)


HOLES = (
    box("stock", lo=(3, -1, -2), hi=(7, 0, 2))
    + body("Cylinder", '.Axis "y"\n.Yrange "-2","1"\n.Xcenter "4.5"\n.Zcenter "0.5"\n.OuterRadius ".7"', "hole")
    + 'Solid.Subtract "part:stock","part:hole"\n'
    + box("slot", lo=(5.75, -2, -1), hi=(6.5, 1, 1))
    + 'Solid.Subtract "part:stock","part:slot"\n'
    + 'Pick.PickFaceFromPoint "part:stock","3.5","0","1.25"\n'
    + AXIS
)


def test_one_path_for_off_centre_holes():
    check(HOLES + rotate(120, 4, 1.4), 154.65329465, 361.25935809)
    with pytest.raises(ValueError, match="segmented rotation"):
        model(HOLES + rotate(120, 4, 1.4, 8))


def test_two_turn_spiral():
    profile = """
        .Origin "0","0","0"
        .Rvector "1","0","0"
        .Zvector "0","0","1"
        .Point "3","-2"
        .LineTo "7","-2"
        .LineTo "7","2"
        .LineTo "3","2"
        .LineTo "3","-2"
    """
    check(rotate(720, 20, 1.8, profile=profile), 1375.12965269, 1443.29399155)


@pytest.mark.parametrize(
    "angle,n,segmented,vol,area",
    [
        (120, 0, False, 65.34269372, 153.71885604),
        (120, 8, False, 61.38351365, 146.25863364),
        (120, 8, True, 66.21353168, 143.51410045),
        (-120, 8, True, 44.52691193, 121.49429029),
    ],
)
def test_asymmetric_profile(angle, n, segmented, vol, area):
    profile = f"""
        .Origin "2","3","1"
        .Rvector "1","0","0"
        .Zvector "0","0","1"
        .StartAngle "35"
        .SegmentedProfile "{segmented}"
        .Point "3","-1"
        .LineTo "7","-1"
        .LineTo "3","2"
        .LineTo "3","-1"
    """
    check(rotate(angle, 3, 1 if angle < 0 else 1.4, n, profile=profile), vol, area)


def test_helix_ends_before_it_intersects_the_base_plane():
    base = box("stock", lo=(4, -2, -1), hi=(6, 0, 2))
    check(base + PICK + AXIS + rotate(4, 3, 1.5), 0.90774333, 38.72889472)


def test_coil_membership_at_both_turns_and_near_a_curved_wall():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED

    from gprMax.cad import occ
    from testing.other_codes.cst.geometry.cases import spiral_coil

    coil = model(spiral_coil()).solids["part:coil"].cad()
    # CST wall triangle centroids inside the conductor. The nearest face
    # is between 31 and 44 micrometres away, measured along its normal.
    centres = (
        np.array(
            [
                [-0.69322441, 5.69858530, 0.51587915],
                [7.870549, 1.07256454, 5.77232781],
                [6.64988410, 0.61857395, 3.08483971],
                [7.89322538, -0.43544852, 5.68134995],
            ]
        )
        * 1e-3
    )
    assert coil.contains(centres).all()
    assert all(coil.contains([p])[0] for p in centres)
    assert not coil.contains(centres, surface=True).any()
    # Exercise both signs at the requested tolerance, and points that
    # would be ambiguous on a triangular approximation of this ribbon.
    for face in occ.parts(coil.shape(), "Face"):
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_BSplineSurface:
            continue
        u = 0.5 * (surface.FirstUParameter() + surface.LastUParameter())
        v = 0.5 * (surface.FirstVParameter() + surface.LastVParameter())
        foot, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        surface.D1(u, v, foot, du, dv)
        n = occ.unit(du.Crossed(dv).Coord())
        if face.Orientation() == TopAbs_REVERSED:
            n = -n
        points = np.array(foot.Coord()) * 1e-3 + np.outer([-5e-8, 0, 6e-11, 5e-8], n)
        assert coil.contains(points).tolist() == [True, True, True, False]
        assert coil.contains(points, surface=True).tolist() == [False, True, True, False]


@pytest.mark.parametrize("reverse", [False, True])
def test_tessellated_section_uses_average_vertex(reverse):
    points = [(2, 1), (7, 1), (7, 4), (4, 6), (2, 1)]
    if reverse:
        points.reverse()
    profile = '.SegmentedProfile "True"\n' + "\n".join(
        (".LineTo" if i else ".Point") + f' "{x}","{y}"' for i, (x, y) in enumerate(points)
    )
    check(rotate(120, 3, 1.4, 8, profile=profile), 194.06530616, 230.77048395)
