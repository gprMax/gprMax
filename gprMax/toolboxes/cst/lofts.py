"""Cubic connections between two CST face or curve sections."""

import numpy as np
from OCP.Geom import Geom_BezierSurface, Geom_BSplineSurface
from OCP.GeomAbs import GeomAbs_Line

from gprMax.cad import occ
from gprMax.cad.profiles import bernstein, nodes

from .profiles import _edges
from .sweep_frames import crossings, oriented_curve
from .topology import centre, normal

try:
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
except ImportError:  # OCCT 8
    from OCP.collections import Array1_double as TColStd_Array1OfReal
    from OCP.collections import Array1_int as TColStd_Array1OfInteger
    from OCP.collections import Array2_gp_Pnt as TColgp_Array2OfPnt


# Interpolate only across a section. In the direction from one section
# to the other each CST rail is already an exact cubic Bézier curve.
_DEGREE = 10
_SAMPLES = nodes(_DEGREE)
_CHECKS = nodes(2 * _DEGREE)[1::2]
_BASIS = bernstein(_SAMPLES, _DEGREE)
_VALIDATE = bernstein(_CHECKS, _DEGREE)


def _points(data, t):
    curve, low, high = data
    return np.array([curve.Value(s).Coord() for s in low + t * (high - low)])


def _poles(controls):
    poles = TColgp_Array2OfPnt(1, len(controls), 1, 4)
    for i, row in enumerate(controls.reshape(-1, 4, 3), 1):
        for j, value in enumerate(row, 1):
            poles.SetValue(i, j, occ.point(value))
    return poles


def _linear_sides(left, right, handles):
    """CST's transverse cubic Hermite fit at the ends and mid-edge.

    Each handle is proportional to the local gap. Its derivative along
    the straight edge therefore depends on the change of that gap.
    """

    def array(kind, values):
        result = kind(1, len(values))
        for i, x in enumerate(values, 1):
            result.SetValue(i, x)
        return result

    t = np.array([0.0, 0.5, 1.0])
    a, b = _points(left, t), _points(right, t)
    u, v = handles(a, b)
    gap = b - a
    da, db = a[-1] - a[0], b[-1] - b[0]
    square = (gap * gap).sum(axis=1)
    if np.any(square <= occ.TOL**2):
        raise ValueError("CST loft profiles touch")
    rate = ((gap @ (db - da)) / square)[:, None]
    values = np.stack((a, a + u, b + v, b), axis=1)
    derivative = np.stack((np.tile(da, (3, 1)), da + rate * u, db + rate * v, np.tile(db, (3, 1))), axis=1)
    # One third of each span, with a shared tangent at the internal knot.
    offsets = derivative / 6
    poles = _poles(
        np.array(
            [
                values[0],
                values[0] + offsets[0],
                values[1] - offsets[1],
                values[1] + offsets[1],
                values[2] - offsets[2],
                values[2],
            ]
        )
    )
    surface = Geom_BSplineSurface(
        poles,
        array(TColStd_Array1OfReal, t),
        array(TColStd_Array1OfReal, (0.0, 1.0)),
        array(TColStd_Array1OfInteger, (4, 2, 4)),
        array(TColStd_Array1OfInteger, (4, 4)),
        3,
        3,
    )
    return occ.built(occ.BRepBuilderAPI_MakeFace(surface, occ.TOL), "loft side")


def _patches(first, last, handles, tangency):
    """Represent a strip of cubic rails with a checked transverse fit."""
    left, right = oriented_curve(first), oriented_curve(last)
    if tangency and left[0].GetType() == right[0].GetType() == GeomAbs_Line:
        yield _linear_sides(left, right, handles)
        return

    def rails(t):
        a, b = _points(left, t), _points(right, t)
        u, v = handles(a, b)
        return np.column_stack((a, a + u, b + v, b))

    def interval(low, high, depth=0):
        controls = np.linalg.solve(_BASIS, rails(low + _SAMPLES * (high - low)))
        exact = rails(low + _CHECKS * (high - low))
        if np.abs(_VALIDATE @ controls - exact).max() > occ.TOL / 5:
            if depth >= 8:
                raise ValueError("CST loft interpolation did not converge")
            mid = (low + high) / 2
            yield from interval(low, mid, depth + 1)
            yield from interval(mid, high, depth + 1)
            return
        yield occ.built(occ.BRepBuilderAPI_MakeFace(Geom_BezierSurface(_poles(controls)), occ.TOL), "loft side")

    yield from interval(0, 1)


def _connect(faces, handles, solid, *, tangency=False):
    wires = [occ.BRepTools.OuterWire_s(occ.cast(face, "Face")) for face in faces]
    first, last = [list(_edges(w)) for w in occ.compatible_wires(wires)]
    sides = [face for a, b in zip(first, last, strict=True) for face in _patches(a, b, handles, tangency)]
    return occ.sew_faces([*faces, *sides]) if solid else occ.compound(sides)


def picked(faces, tangency):
    if not 0 <= tangency <= 1:
        raise ValueError("CST loft tangency must be between 0 and 1")
    if any(len(list(occ.parts(face, "Wire"))) != 1 for face in faces):
        raise ValueError("A loft between faces with holes requires a final STEP export")
    if not tangency:
        return occ.loft([occ.BRepTools.OuterWire_s(occ.cast(face, "Face")) for face in faces])
    if len(faces) != 2:
        raise ValueError("Smooth CST lofts need two picked faces")
    a, b = faces
    axis = centre(b) - centre(a)
    first, last = normal(a), normal(b)
    if first @ axis < 0:
        first = -first
    if last @ axis > 0:
        last = -last

    def handles(start, end):
        # Measured on CST 2024.5 rectangular, circular and tilted sections.
        # Each control distance depends on the local chord, not the distance
        # between the profile centroids.
        size = (0.165 + 1.485 * tangency) * np.linalg.norm(end - start, axis=1)[:, None]
        return first * size, last * size

    return _connect(faces, handles, True, tangency=True)


def _crossing(guide, face):
    """Find a unique path location on a profile's infinite support plane."""
    hits = [(hit.edge + hit.fraction, hit.tangent * (hit.edge_length / 3)) for hit in crossings(guide.edges, face)]
    if not hits or hits[-1][0] - hits[0][0] > 1e-7:
        raise ValueError("CST loft guide must cross each profile plane once")
    return hits


def guided(wires, guide, solid):
    """Use the full length of the crossing segment for each cubic tangent."""
    if len(wires) != 2:
        raise ValueError("Guided CST lofts need two closed profiles")
    faces = [occ.face(w) for w in wires]
    start, end = [_crossing(guide, face) for face in faces]
    if start[0][0] < end[0][0]:
        handles = start[-1][1], -end[0][1]
    else:
        handles = -start[0][1], end[-1][1]
    return _connect(faces, lambda a, b: handles, solid)
