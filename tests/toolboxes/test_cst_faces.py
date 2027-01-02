"""CST 2024.5 auxiliary surfaces and mixed selections, in model millimetres."""

import numpy as np
import pytest

from gprMax.toolboxes.cst.__main__ import inspection
from tests.toolboxes._cst_models import body, box, curve, model, transform

pytest.importorskip("OCP")


def face(mode, fields="", name="surface"):
    return f'''
With Face
 .Reset
 .Name "{name}"
 .Type "{mode}"
 {fields}
 .Create
End With
'''


@pytest.mark.parametrize(
    "mode,height,area",
    [
        ("CoverCurve", 0, 49),
        ("ExtrudeCurve", 0.5, 112),
        ("ExtrudeCurve", -0.5, 112),
    ],
)
@pytest.mark.parametrize(
    "group,label,shift",
    [
        ("Face", "surface", (1, 3, 2)),
        ("Mixed", "face$surface", (1, 3, 2)),
        ("Mixed", "faceitem$surface", (0, 0, 0)),
    ],
)
def test_closed_surface_stays_out_of_solver(mode, height, area, group, label, shift):
    code = curve("Rectangle", '.Xrange "-2","5"\n.Yrange "-3","4"')
    code += face(mode, f'.Curve "sketch:profile"\n.Thickness "{height}"')
    code += transform('.Vector "1","3","2"', "Translate", label, group)
    result = model(code)
    item = result.construction_faces["surface"]
    assert not result.solids
    assert item.dimension == 2
    assert item.volume == 0
    assert item.area * 1e6 == pytest.approx(area)
    bounds = np.array([[-2, -3, min(0, height)], [5, 4, max(0, height)]]) + shift
    assert np.array(item.bounds) * 1000 == pytest.approx(bounds)
    assert "brep" not in inspection(result)["construction_faces"]["surface"]


def test_named_faces_picked_both_sides_and_offset():
    code = box(lo=(-2, -3, -1), hi=(5, 4, 1)) + 'Pick.PickFaceFromId "part:body",1\nPick.PickFaceFromId "part:body",2\n'
    scene = model(code + face("PickFace", '.Offset "0.3"'))
    shell = scene.construction_faces["surface"]
    assert np.array(shell.bounds)[:, 2] * 1000 == pytest.approx([-1.3, 1.3])
    assert shell.area * 1e6 == pytest.approx(98)
    assert list(scene.solids) == ["part:body"]
    assert scene.solids["part:body"].volume * 1e9 == pytest.approx(98)


@pytest.mark.parametrize("distance", [-1, 0, 1])
def test_offset_cylinder_wall(distance):
    code = body("Cylinder", '.Axis "z"\n.Zrange "-5","5"\n.Xcenter "0"\n.Ycenter "0"\n.OuterRadius "3"')
    code += 'Pick.PickFaceFromId "part:body",2\n'
    surface = model(code + face("PickFace", f'.Offset "{distance}"')).construction_faces["surface"]
    assert surface.area * 1e6 == pytest.approx(20 * np.pi * (3 + distance))
    assert np.array(surface.bounds)[1] * 1000 == pytest.approx([3 + distance, 3 + distance, 5])


def test_copy_and_rename_preserve_independent_faces():
    code = box() + 'Pick.PickFaceFromId "part:body",1\n' + face("PickFace", '.Offset ".8"')
    code += transform('.Vector "1","3","2"\n.MultipleObjects "True"\n.Repetitions "2"', "Translate", "surface", "Face")
    result = model(code + 'Face.Rename "surface_1","moved"\nFace.Delete "surface"')
    assert set(result.construction_faces) == {"surface_2", "moved"}
    for i, name in enumerate(("moved", "surface_2"), 1):
        assert np.array(result.construction_faces[name].bounds[0]) * 1000 == pytest.approx([i, 3 * i, 6.8 + 2 * i])


def test_invalid_auxiliary_surface_reports_step():
    with pytest.raises(ValueError, match="step 1.*PickFace"):
        model(face("PickFace"))
    with pytest.raises(ValueError, match="Unsupported CST auxiliary face"):
        model(face("Import"))


@pytest.mark.parametrize(
    "prefix,suffix,dx",
    [
        ("curve$", ":profile", 1),
        ("curveitem$", ":profile", 1),
        ("curve$", "", 1),
        ("curveitem$", "", 1),
        ("", ":profile", 0),
    ],
)
def test_mixed_curve_and_solid_selection(prefix, suffix, dx):
    code = box() + curve("Rectangle", '.Xrange "-2","5"\n.Yrange "-3","4"')
    code += transform(
        '.Vector "1","3","2"\n.AddName "solid$part:body"', "Translate", prefix + "sketch" + suffix, "Mixed"
    )
    scene = model(code + face("CoverCurve", '.Curve "sketch:profile"'))
    assert np.array(scene.solids["part:body"].lo) * 1000 == pytest.approx([1, 3, 2])
    assert np.array(scene.construction_faces["surface"].bounds[0]) * 1000 == pytest.approx(
        [-2 + dx, -3 + dx * 3, 2 * dx]
    )


@pytest.mark.parametrize(
    "pivot,lo", [("ShapeCenter", [-4.5, -3, -0.5]), ("CommonCenter", [-5.67557861071162, -3.70420734417885, -0.5])]
)
def test_solid_transform_pivots_in_rotated_wcs(pivot, lo):
    code = ""
    for name, x in [("a", 0), ("b", 5)]:
        code += curve(
            "Polygon", f'.Point "{x - 1}","0"\n.LineTo "{x + 6}","3"\n.LineTo "{x - 1}","6"\n.LineTo "{x - 1}","0"'
        )
        code += body("ExtrudeCurve", '.Curve "sketch:profile"\n.Thickness "1"', name=name)
    code += (
        'WCS.ActivateWCS "local"\nWCS.MoveWCS "global","3","4","5"\nWCS.RotateWCS "w","31"\nWCS.RotateWCS "v","40"\n'
    )
    code += transform(f'.Origin "{pivot}"\n.AddName "part:b"\n.ScaleFactor "2","2","2"', "Scale", "part:a")
    assert np.array(model(code).solids["part:a"].lo) * 1000 == pytest.approx(lo)
