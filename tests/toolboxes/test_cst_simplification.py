"""Circular segment recognition in CST point lists."""

import math

import numpy as np
import pytest

from tests.toolboxes._cst_models import body, model

pytest.importorskip("OCP")


def arc(n, span=360, radius=3, centre=(0, 0), offset=0):
    angles = np.deg2rad(np.linspace(offset, offset + span, n + 1))
    points = centre + radius * np.column_stack([np.cos(angles), np.sin(angles)])
    return points[:-1] if span == 360 else points


def sketch(points, angle=20, tolerance=0.5, minimum=3, circle=5, length=0, active=True):
    options = f"""
    .Mode "Pointlist"
    .Origin "0","0","0"
    .SetSimplifyActive "{active}"
    .SetSimplifyAngle "{angle}"
    .SetSimplifyMinPointsArc "{minimum}"
    .SetSimplifyMinPointsCircle "{circle}"
    .SetSimplifyRadiusTol "{tolerance}"
    .SetSimplifyAdjacentTol "1"
    .SetSimplifyAngleTang ".01"
    .SetSimplifyEdgeLength "{length}"
    """
    return options + "\n".join(
        (".LineTo" if i else ".Point") + f' "{x:.12f}","{y:.12f}"' for i, (x, y) in enumerate([*points, points[0]])
    )


def extruded(points, **kw):
    return model(body("Extrude", '.Height "2"\n' + sketch(points, **kw))).solids["part:body"].cad()


@pytest.mark.parametrize(
    "n,options,fitted",
    [
        (18, {}, True),
        (18, {"active": False}, False),
        (16, {}, False),
        (16, {"angle": 45}, True),
        (31, {"angle": 1}, False),
        (32, {"angle": 1}, True),
        (32, {"angle": 1, "circle": 40}, False),
        (40, {"angle": 1, "circle": 40}, True),
        (70, {"angle": 1, "tolerance": 0.1}, False),
        (71, {"angle": 1, "tolerance": 0.1}, True),
        (10, {"angle": 1, "tolerance": 5}, True),
    ],
)
def test_circle_chord_deviation(n, options, fitted):
    from gprMax.cad import occ

    cad = extruded(arc(n), **options)
    expected = 18 * math.pi if fitted else 9 * n * math.sin(2 * math.pi / n)
    assert cad.volume * 1e9 == pytest.approx(expected)
    assert len(list(occ.parts(cad.shape(), "Face"))) == (3 if fitted else 2 + n)


@pytest.mark.parametrize("minimum,fitted", [(8, True), (9, False)])
def test_semicircle_with_seam_and_reversed_direction(minimum, fitted):
    points = np.roll(arc(8, 180)[::-1], 3, axis=0)
    expected = 9 * math.pi if fitted else 72 * math.sin(math.pi / 8)
    cad = extruded(points, angle=45, minimum=minimum, circle=20)
    assert cad.volume * 1e9 == pytest.approx(expected)
    np.testing.assert_allclose(np.array(cad.bounds) * 1e3, [[-3, 0, 0], [3, 3, 2]], atol=1e-6)


@pytest.mark.parametrize("n,angle,fitted", [(5, 10, False), (5, 22, True), (9, 10, True), (16, 35, True)])
def test_rounded_rectangle_preserves_four_straight_sides(n, angle, fitted):
    corners = [(4, 1, -90), (4, 5, 0), (1, 5, 90), (1, 1, 180)]
    points = np.concatenate([arc(n, 90, 1, (x, y), theta) for x, y, theta in corners])
    cad = extruded(points, angle=angle, tolerance=0.3)
    assert cad.volume * 1e9 == pytest.approx(52 + (2 * math.pi if fitted else 4 * n * math.sin(math.pi / (2 * n))))
    np.testing.assert_allclose(np.array(cad.centroid) * 1e3, [2.5, 3, 1], atol=1e-6)


def test_outlier_kept_outside_radius_tolerance():
    points = arc(24)
    points[9] *= 3.02 / 3
    assert extruded(points, tolerance=1).volume * 1e9 == pytest.approx(56.580097, rel=2e-6)
    assert extruded(points, tolerance=0.1).volume * 1e9 == pytest.approx(56.526080, rel=2e-6)


def test_short_edge_filter_and_settings():
    points = [(0, 0), (4, 0), (4.1, 0.1), (4, 2), (0, 2)]
    assert extruded(points, length=0.1).volume * 1e9 == pytest.approx(16.2)
    assert extruded(points, length=0.3).volume * 1e9 == pytest.approx(15.8)
    with pytest.raises(ValueError, match="simplification"):
        extruded(points, minimum=2)


def test_simplified_revolution_in_working_plane():
    code = 'WCS.ActivateWCS "local"\nWCS.RotateWCS "u","90"\n'
    options = '.Rvector "1","0","0"\n.Zvector "0","0","1"\n.Angle "360"\n'
    cad = model(code + body("Rotate", options + sketch(arc(24, radius=1, centre=(4, 0))))).solids["part:body"].cad()
    assert cad.volume * 1e9 == pytest.approx(8 * math.pi**2)
    np.testing.assert_allclose(np.array(cad.bounds) * 1e3, [[-5, -1, -5], [5, 1, 5]], atol=1e-6)
