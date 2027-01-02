"""Loft measurements from CST 2024.5, in mm, mm² and mm³."""

import pytest

from tests.toolboxes._cst_models import body, bridge, model

pytest.importorskip("OCP")


@pytest.mark.parametrize(
    "settings,volume,area",
    [
        (dict(), 115.07452036, 152.36025681),
        (dict(offset=2), 115.36596427, 154.73832064),
        (dict(tilt=25), 116.51294653, 154.62385023),
        (dict(circular=True), 256.66830272, 245.56483372),
        (dict(circular=True, offset=3), 258.75959294, 253.90626540),
    ],
)
def test_from_picked_faces(settings, volume, area):
    scene = model(bridge(0.25, **settings))
    assert scene.solids["part:bottom"].material == "A"
    solid = scene.solids["part:bridge"]
    assert solid.material == "PEC"
    assert solid.volume * 1e9 == pytest.approx(volume, rel=3e-6)
    assert solid.cad().area * 1e6 == pytest.approx(area, rel=3e-5)


def guided(kind, points, solid=True):
    def curve(folder, object_type, fields):
        return f"""
Curve.NewCurve "{folder}"
With {object_type}
 .Reset
 .Name "profile"
 .Curve "{folder}"
 {fields}
 .Create
End With
"""

    code = ""
    for z, r, folder in [(0, 2, "bottom"), (6, 1, "upper")]:
        code += f'WCS.AlignWCSWithGlobalCoordinates\nWCS.MoveWCS "global","0","0","{z}"\n'
        if kind == "Rectangle":
            profile = f'.Xrange "{-r}","{r}"\n.Yrange "{-r / 2}","{r / 2}"'
        else:
            profile = f'.Xcenter "0"\n.Ycenter "0"\n.Radius "{r}"'
        code += curve(folder, kind, profile) + 'WCS.ActivateWCS "global"\n'
    if points:
        code += curve("guide", "Polygon3D", "\n".join(f'.Point "{x}","{y}","{z}"' for x, y, z in points))
    else:
        code += curve("guide", "AnalyticalCurve", '.LawX "4*t*(1-t)"\n.LawY "0"\n.LawZ "6*t"\n.ParameterRange "0","1"')
    return code + body(
        "LoftCurves",
        f"""
        .Path "guide:profile"
        .Solid "{solid}"
        .MinimizeTwist "True"
        .AddCurve "bottom:profile"
        .AddCurve "upper:profile"
    """,
    )


@pytest.mark.parametrize(
    "kind,points,volume,area",
    [
        ("Rectangle", [(0, 0, 0), (0, 0, 6)], 28.45714605, 64.44610317),
        ("Rectangle", [(0, 0, 6), (0, 0, 0)], 28.45714605, 64.44610317),
        ("Rectangle", [(0, 0, 0), (2, 0, 3), (0, 0, 6)], 28.22857246, 64.81467445),
        ("Circle", [(1, 0, -2), (2, 0, 8)], 45.17910343, 73.50211693),
        ("Circle", None, 44.62146517, 74.79763360),
    ],
)
def test_loft_guide_tangents(kind, points, volume, area):
    shape = model(guided(kind, points)).solids["part:body"].cad()
    assert shape.volume * 1e9 == pytest.approx(volume, rel=3e-6)
    assert shape.area * 1e6 == pytest.approx(area, rel=3e-5)


def test_surface_and_invalid_guides():
    skin = model(guided("Rectangle", [(0, 0, 0), (0, 0, 6)], False)).solids["part:body"].cad()
    assert skin.area * 1e6 == pytest.approx(64.44610317 - 10, rel=3e-5)
    for path in [[(0, 0, 1), (0, 0, 6)], [(0, 0, 0), (0, 0, 7), (1, 0, 5)]]:
        with pytest.raises(ValueError, match="guide must cross"):
            model(guided("Rectangle", path))
    with pytest.raises(ValueError, match="holes"):
        model(bridge(0, circular=True, bore=1))
    with pytest.raises(ValueError, match="tangency"):
        model(bridge(1.2))
