"""Construct a planar PCB trace around the centre line of a CST curve."""

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection, GeomAbs_Line
from OCP.TopAbs import TopAbs_REVERSED

from gprMax.cad import occ

from .profiles import Curve, _edges, _reverse


def _direction(edge, start):
    curve = BRepAdaptor_Curve(edge)
    reverse = edge.Orientation() == TopAbs_REVERSED
    t = curve.FirstParameter() if start != reverse else curve.LastParameter()
    direction = occ.unit(curve.DN(t, 1).Coord())
    return -direction if reverse else direction


def _cap(a, b, direction, rounded):
    if not rounded:
        return occ.line(a, b)
    middle = (a + b) / 2 + direction * (np.linalg.norm(a - b) / 2)
    arc = GC_MakeArcOfCircle(occ.point(a), occ.point(middle), occ.point(b))
    return BRepBuilderAPI_MakeEdge(arc.Value()).Edge()


def _offset(wire, join, delta):
    builder = BRepOffsetAPI_MakeOffset(wire, join, not wire.Closed())
    builder.Perform(delta)
    result = list(occ.parts(occ.built(builder, "trace offset"), "Wire"))
    if len(result) != 1 or result[0].Closed() != wire.Closed():
        raise ValueError("CST trace width splits or collapses the profile")
    return result[0]


def _profile(wire):
    """Repair inconsistent p-curves left on otherwise valid spline offsets."""
    from OCP.ShapeFix import ShapeFix_Face

    face = occ.built(occ.BRepBuilderAPI_MakeFace(wire, True), "planar trace")
    if occ.BRepCheck_Analyzer(face).IsValid():
        return face
    repair = ShapeFix_Face(occ.cast(face, "Face"))
    repair.SetMaxTolerance(10 * occ.TOL)
    repair.Perform()
    fixed = repair.Face()
    if (
        fixed.IsNull()
        or not np.allclose(occ.bounds(face), occ.bounds(fixed), rtol=0, atol=10 * occ.TOL)
        or len(list(occ.parts(face, "Edge"))) != len(list(occ.parts(fixed, "Edge")))
    ):
        raise ValueError("The CST trace offset produced an invalid contour")
    return occ.check(fixed, "trace profile", (2,))


def trace(curve, axis, p):
    """Offsets are normal to the path, with optional semicircles at open ends."""
    radius = p.length("width") / 2
    gap = p.integer("gaptype", 2)
    if radius <= occ.TOL or gap not in (0, 1, 2):
        raise ValueError("CST traces require positive width and gap type 0, 1 or 2")
    wire = curve.wire()
    if np.ptp(occ.bounds(occ.transform(wire, _basis(axis)))[:, 2]) > 10 * occ.TOL:
        raise ValueError("The CST trace must lie in a plane perpendicular to the WCS normal")
    if len(curve.edges) == 1 and BRepAdaptor_Curve(curve.edges[0]).GetType() == GeomAbs_Line:
        # A straight wire by itself does not determine an offset plane.
        a, b = curve.ends()
        side = occ.unit(np.cross(axis, b - a)) * radius
        sides = [[occ.line(a + v, b + v)] for v in (side, -side)]
    else:
        join = GeomAbs_Arc if gap == 0 else GeomAbs_Intersection
        offsets = [_offset(wire, join, d) for d in (radius, -radius)]
        if wire.Closed():
            outer, inner = sorted(offsets, key=lambda w: occ.properties(occ.face(w))[0], reverse=True)
            return occ.face(outer, [inner])
        sides = [list(_edges(w)) for w in offsets]
    # Orient the two offset paths in the original drawing direction before
    # deciding which end of the trace receives each independent cap.
    start, end = curve.ends()
    for i, edges in enumerate(sides):
        a, b = Curve(edges).ends()
        if np.linalg.norm(a - start) > np.linalg.norm(b - start):
            sides[i] = _reverse(edges)
            a, b = b, a
        if not np.allclose([np.linalg.norm(start - a), np.linalg.norm(end - b)], radius, atol=10 * occ.TOL, rtol=1e-7):
            raise ValueError("CST trace offset did not preserve the endpoints")
    front, back = sides
    a, b = Curve(front).ends()
    c, d = Curve(back).ends()
    head = _cap(c, a, -_direction(curve.edges[0], True), p.flag("roundstart"))
    tail = _cap(b, d, _direction(curve.edges[-1], False), p.flag("roundend"))
    return _profile(occ.wire([*front, tail, *_reverse(back), head]))


def _basis(axis):
    u = occ.unit(np.cross(np.eye(3)[np.argmin(abs(axis))], axis))
    return np.array([u, np.cross(axis, u), axis])
