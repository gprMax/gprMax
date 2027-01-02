"""CST selection chains and in-plane edge movement."""

import numpy as np
import pytest

from tests.toolboxes._cst_models import CYLINDER, body, box, model

pytest.importorskip("OCP")


def chain(name, edge, face="", kind="SolidEdge"):
    return f'Pick.Pick{kind}ChainFromId "part:{name}",{edge}{face}\n'


def cap(pick):
    return (
        pick
        + """
Curve.NewCurve "sketch"
With EdgeCurve
 .Reset
 .Curve "sketch"
 .Name "rim"
 .Create
End With
"""
        + body("ExtrudeCurve", '.Curve "sketch:rim"\n.Thickness "1"', "cap")
    )


@pytest.mark.parametrize("edge,face,area", [(1, 1, 8), (2, 1, 8), (1, 0, 8), (1, 6, 24), (9, 3, 12)])
def test_pick_rim_of_specific_face(edge, face, area):
    result = model(box() + cap(chain("body", edge, f",{face}")))
    assert result.solids["part:cap"].volume * 1e9 == pytest.approx(area)


def test_chain_stays_on_selected_loop():
    solid = body("Cylinder", CYLINDER)
    for edge, r in [(1, 3), (2, 1)]:
        result = model(solid + cap(chain("body", edge, ",1")))
        assert result.solids["part:cap"].volume * 1e9 == pytest.approx(np.pi * r * r)
    with pytest.raises(ValueError, match="does not lie"):
        model(box() + chain("body", 1, ",2"))


def test_dangling_edges_require_a_free_boundary():
    chosen = chain("body", 2, kind="DanglingEdge")
    scene = model(box(hi=(2, 4, 0)) + cap(chosen))
    assert scene.solids["part:cap"].volume * 1e9 == pytest.approx(8)
    with pytest.raises(ValueError, match="not in the requested chain"):
        model(box() + chosen)


def test_all_connected_faces_without_disjoint_piece():
    code = box() + box("other", lo=(10, 0, 0), hi=(11, 1, 1)) + 'Solid.Add "part:body","part:other"\n'
    # Disconnected parts retain a single design name after the union.
    scene = model(code + chain("body", 7, kind="Face") + 'Solid.CreateShapeFromFaces "cover","part","PEC"')
    assert scene.solids["part:cover"].cad().area * 1e6 == pytest.approx(88)


def test_connected_face_order_for_multiple_extrusions():
    code = (
        box()
        + chain("body", 3, kind="Face")
        + body("Extrude", '.Mode "MultiplePicks"\n.Height "1"\n.NumberOfPickedFaces "6"', "cap")
    )
    solids = list(model(code).solids.values())[1:]
    assert [s.volume * 1e9 for s in solids] == pytest.approx([24, 12, 24, 12, 8, 8])
    assert solids[0].lo[0] == pytest.approx(0.002)
    assert solids[-1].lo[2] == pytest.approx(0.006)


@pytest.mark.parametrize(
    "face,edge,vertex,start",
    [
        (1, 1, 1, (4.5, 0, 8)),
        (1, 1, 2, (3.5, 6, 8)),
        (1, 2, 2, (4, 6.5, 8)),
        (1, 3, 3, (-0.5, 6, 8)),
        (6, 1, 1, (4, 0, 7.5)),
        (6, 1, 2, (4, 6, 8.5)),
        (2, 5, 5, (4.5, 6, 0)),
    ],
)
def test_edge_in_plane(face, edge, vertex, start):
    code = (
        box(hi=(4, 6, 8))
        + f"""
Pick.PickFaceFromId "part:body","{face}"
Pick.PickEdgeFromId "part:body","{edge}","{vertex}"
Pick.MoveEdgeInPlane "0","0.5","False"
WCS.AlignWCSWithSelected "RotationEdge"
Pick.NextPickToDatabase "1"
Pick.PickPointFromCoordinates "0","0","0"
"""
    )
    scene = model(code)
    assert [scene.parameters[f"{a}p(1)"] for a in "xyz"] == pytest.approx(start)
