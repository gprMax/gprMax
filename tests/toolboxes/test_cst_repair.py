"""Face and edge repair checks against CST 2024.5 and its STEP exports, in mm."""

import pytest

from tests.toolboxes._cst_models import body, box, model

pytest.importorskip("OCP")

BLOCK = box(material="Cu", hi=(10, 14, 19))
TOP = 'Pick.PickFaceFromId "part:body",1\n'
OPEN = BLOCK + TOP + "Solid.UnhookSelectedFaces\n"


def edges(*ids):
    return "".join(f'Pick.PickEdgeFromId "part:body",{i},{i}\n' for i in ids)


@pytest.mark.parametrize(
    "command,area",
    [
        (TOP + "Solid.UnhookSelectedFaces", 1052),
        (TOP + 'Pick.PickFaceFromId "part:body",4\nSolid.UnhookSelectedFaces', 786),
        (TOP + "Solid.ReverseSelectedFaces", 1192),
        (edges(1) + 'Solid.DeleteFacesForSelectedEdge "part:body"', 786),
        (edges(1, 2) + 'Solid.DeleteFacesForSelectedEdge "part:body"', 596),
        (edges(1, 3) + 'Solid.DeleteFacesForSelectedEdge "part:body"', 520),
    ],
)
def test_repair_opens_the_body_and_preserves_its_material(command, area):
    result = model(BLOCK + command).solids["part:body"]
    assert result.material == "Cu"
    assert result.dimension == 2
    assert result.cad().area * 1e6 == pytest.approx(area)


def test_reverse_only_the_picked_face():
    code = BLOCK + TOP + "Solid.ReverseSelectedFaces\n"
    for i, z in [(1, 18), (2, -1)]:
        command = code + f'Pick.PickFaceFromId "part:body",{i}\n'
        tab = model(command + body("Extrude", '.Mode "Picks"\n.Height 1', "tab"))
        assert tab.solids["part:tab"].lo[2] == pytest.approx(z / 1000)


@pytest.mark.parametrize(
    "selection,command",
    [
        ((1, 2, 3, 4), "CoverSelectedEdges"),
        ((1, 3), 'LoftSelectedEdges "none",1,False,"none",1,False'),
        ((2, 4), "SkinSelectedEdges"),
        ((1, 2), "SweepSelectedConnectedEdges"),
        ((1, 4), "SweepSelectedConnectedEdges"),
    ],
)
def test_repair_closes_an_opening(selection, command):
    solid = model(OPEN + edges(*selection) + "Solid." + command).solids["part:body"]
    assert solid.material == "Cu"
    assert solid.dimension == 3
    assert solid.volume * 1e9 == pytest.approx(2660)
    assert solid.cad().area * 1e6 == pytest.approx(1192)


@pytest.mark.parametrize(
    "selection,command,area",
    [
        ((1, 3), "CoverSelectedEdges", 1052),
        ((1, 2), "CoverSelectedEdges", 1122),
        ((1, 2), "SkinSelectedEdges", 1122),
    ],
)
def test_partial_repair_keeps_a_sheet(selection, command, area):
    sheet = model(OPEN + edges(*selection) + "Solid." + command).solids["part:body"]
    assert sheet.dimension == 2
    assert sheet.cad().area * 1e6 == pytest.approx(area)


def test_reject_disconnected_sweep_and_constrained_loft():
    code = OPEN + edges(1, 3)
    with pytest.raises(ValueError, match="connected edges"):
        model(code + "Solid.SweepSelectedConnectedEdges")
    with pytest.raises(ValueError, match="unconstrained"):
        model(code + 'Solid.LoftSelectedEdges "tangent",1,False,"none",1,False')


@pytest.mark.parametrize("plate,new_edge,new_vertex", [(box(lo=(0, 0, 19), hi=(10, 14, 19)), 5, 5), (OPEN, 13, 9)])
def test_split_numbers_follow_the_free_edge_even_if_picked_backwards(plate, new_edge, new_vertex):
    code = plate + 'Pick.PickEdgeFromId "part:body",1,2\nPick.PickPointFromCoordinates 10,4,19\n'
    code += "Solid.SplitSelectedEdgeAtPickedPoint\n"
    for slot, (method, number) in enumerate([("Midpoint", 1), ("Midpoint", new_edge), ("Endpoint", new_vertex)], 1):
        code += f'Pick.NextPickToDatabase {slot}\nPick.Pick{method}FromId "part:body",{number}\n'
    result = model(code)
    assert [result.parameters[f"yp({i})"] for i in (1, 2, 3)] == pytest.approx([2, 9, 4])


def test_split_requires_a_free_edge_and_an_interior_point():
    command = edges(1) + "Pick.PickPointFromCoordinates 10,4,19\nSolid.SplitSelectedEdgeAtPickedPoint"
    with pytest.raises(ValueError, match="free CST edges"):
        model(BLOCK + command)
    with pytest.raises(ValueError, match="interior"):
        model(OPEN + command.replace("10,4,19", "10,4,17"))


@pytest.mark.parametrize("old,edge_ids,new,z", [(1, (1, 2, 3, 4), 7, 19), (6, (1, 10, 5, 12), 6, 0)])
def test_repaired_face_follows_highest_remaining_reference(old, edge_ids, new, z):
    code = BLOCK + f'Pick.PickFaceFromId "part:body",{old}\nSolid.UnhookSelectedFaces\n'
    for i in edge_ids:
        code += f'Pick.PickEdgeFromId "part:body",{i},0\n'
    code += f'Solid.CoverSelectedEdges\nPick.PickFaceFromId "part:body",{new}\n'
    result = model(code + body("Extrude", '.Mode "Picks"\n.Height 1', "cap"))
    assert result.solids["part:cap"].lo[2] == pytest.approx(z / 1000)
    assert result.solids["part:cap"].volume * 1e9 == pytest.approx(140 if old == 1 else 266)
