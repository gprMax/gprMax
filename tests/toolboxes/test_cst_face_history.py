"""CST tetrahedral discrete face ports use the picked sheet, with SI dimensions."""


import pytest

from gprMax.toolboxes.cst.project import parse_project, source_channels
from tests.toolboxes.test_cst import FACE_HISTORY


def _parse(*entries):
    return parse_project(
        {"width": 4.0},
        {
            "general": {
                "length": "mm",
                "frequency": {"unit": "GHz", "minimum": 2, "maximum": 3},
            },
            "history": [{"type": "vba", "code": entry.splitlines()} for entry in entries],
        },
    )


@pytest.fixture
def dipole():
    return FACE_HISTORY


def test_saved_face_history(dipole):
    project = _parse(dipole)
    assert source_channels(project) == [(1, 1)]
    assert project.sweep_points == 5
    port = project.discrete[1]
    assert port.p1 == (0, 0, -0.002)
    assert port.p2 == (0, 0, 0.002)
    assert port.resistance == 50
    assert port.face_axis == 0
    assert port.face_width == pytest.approx(0.0015)


def test_refined_cst_mesh_keeps_sheet_dimensions(dipole):
    refined = _parse(dipole, 'Solid.SetMeshStepwidthTet "contacts:top", "1"')
    assert refined.discrete == _parse(dipole).discrete


# Pick the +y contact first and reverse the second edge's z direction.
EDGE1 = 'Pick.AddEdge "1", "4", "-width/2", "1", "4", "width/2"'
EDGE2 = 'Pick.AddEdge "1", "2", "width/2", "1", "2", "-width/2"'
PORT = """
With DiscreteFacePort
 .PortNumber "3"
 .Impedance "25+50"
 .SetP1 "True","1","4","0"
 .SetP2 "True","1","2","0"
 .InvertDirection "False"
 .Create
End With
"""


def test_saved_endpoint_picks_do_not_change_ports(dipole):
    picks = (
        'Pick.NextPickToDatabase "1"',
        'Pick.PickEndpointFromId "contacts:top", "3"',
    )
    expected = _parse(dipole, EDGE1, EDGE2, PORT)
    actual = _parse(dipole, *picks, "Pick.ClearAllPicks", EDGE1, EDGE2, PORT)
    assert actual.discrete == expected.discrete
    with pytest.raises(ValueError, match="Pick.AddEdge"):
        _parse(dipole, *picks, EDGE1, EDGE2, PORT)


@pytest.mark.parametrize("invert", [False, True])
def test_transverse_width_and_polarity(dipole, invert):
    project = _parse(dipole, EDGE1, EDGE2, PORT.replace('"False"', f'"{invert}"'))
    assert source_channels(project) == [(1, 1), (3, 1)]
    port = project.discrete[3]
    ends = ((0.001, 0.004, 0), (0.001, 0.002, 0))
    assert (port.p1, port.p2) == (ends[::-1] if invert else ends)
    assert port.face_axis == 2
    assert port.face_width == pytest.approx(0.004)
    assert port.resistance == 75


@pytest.mark.parametrize(
    "option",
    [
        '.Type "Voltage"',
        '.Type "Current"',
        '.FaceType "Curved"',
        '.AllowFullSize "False"',
        '.LocalCoordinates "True"',
        '.UseProjection "True"',
        '.ReverseProjection "True"',
        '.LumpedElementName "component:load"',
        ".Modify",
        '.SetP1 "True","1","4","0"',
    ],
)
def test_reject_unsupported_options(dipole, option):
    with pytest.raises(ValueError, match="CST|S-parameter"):
        _parse(dipole, EDGE1, EDGE2, PORT.replace(".Create", option + "\n .Create"))


@pytest.mark.parametrize(
    "other",
    [
        'Pick.AddEdge "1","2","0","1","2","0"',  # point
        'Pick.AddEdge "1","2","1","1","2","-1"',  # narrower
        'Pick.AddEdge "1","2","2","1","2","-1"',  # off centre
        'Pick.AddEdge "2","2","2","0","2","-2"',  # tilted
        'Pick.AddEdge "3","2","0","-1","2","0"',  # orthogonal
        'Pick.AddEdge "1","3","2","1","3","-2"',  # wrong contact
        'Pick.AddEdge "1","2","2","1","2"',  # missing z
        'Pick.AddEdge "1","2","fn()","1","2","-2"',  # unsupported expression
    ],
)
def test_reject_invalid_edges(dipole, other):
    with pytest.raises(ValueError, match="CST|Pick.AddEdge"):
        _parse(dipole, EDGE1, other, PORT)


@pytest.mark.parametrize(
    "args",
    [
        (PORT,),  # previous port consumed both edges
        (EDGE1,),
        (EDGE1, EDGE2),
        (EDGE1, EDGE2, EDGE1, PORT),
        (EDGE1, EDGE2, "Pick.ClearAllPicks", PORT),
        (EDGE1, 'Pick.PickFaceFromId "contacts:top", "2"', EDGE2, PORT),
        (EDGE1, 'Pick.PickEndpoint "contacts:top", "2"', EDGE2, PORT),
        (EDGE1, EDGE2, PORT.replace('"True"', '"False"')),
        (EDGE1, EDGE2, PORT.replace('"1","2","0"', '"1","4","3"')),  # along the width
        (EDGE1, EDGE2, PORT.replace('"1","2","0"', '"2","2","0"')),
        (EDGE1, EDGE2, PORT.replace('"False"', '"maybe"')),
        (EDGE1, EDGE2, PORT.replace('.PortNumber "3"', '.PortNumber "1"')),
    ],
)
def test_reject_ambiguous_picks_and_polarity(dipole, args):
    with pytest.raises(ValueError, match="Pick.AddEdge|CST|discrete port"):
        _parse(dipole, *args)
