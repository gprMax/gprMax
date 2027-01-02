"""General affine placement retaining analytic planes and shared CAD topology."""

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_GTransform,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeVertex,
)
from OCP.BRepTools import BRepTools, BRepTools_ReShape, BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
from OCP.gp import gp_GTrsf
from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopExp import TopExp

from .occ import built, cast, check, face, parts, plane_normal, point, wire


def _transform_flat(shape, matrix, offset, faces):
    """Preserve lines and planes through a general stretch or shear.

    The general OCCT transformer converts even planes to B-splines. This
    would break a later face extrusion, local offset or straight-edge pick.
    Replace each shared vertex and edge once, then rebuild the supporting
    planes using the same loops and shell connectivity.
    """
    edges = list(parts(shape, "Edge"))
    if not edges or any(BRepAdaptor_Curve(e).GetType() != GeomAbs_Line for e in edges):
        return None
    if any(e.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED) for e in edges):
        return None
    if faces and any(not w.Closed() for w in parts(shape, "Wire")):
        return None

    edits = BRepTools_ReShape()
    for v in parts(shape, "Vertex"):
        xyz_new = matrix @ np.asarray(BRep_Tool.Pnt_s(v).Coord()) + offset
        edits.Replace(v.Oriented(TopAbs_FORWARD), BRepBuilderAPI_MakeVertex(point(xyz_new)).Vertex())
    for e in edges:
        a, b = (
            cast(edits.Value(end(e)).Oriented(TopAbs_FORWARD), "Vertex")
            for end in (TopExp.FirstVertex_s, TopExp.LastVertex_s)
        )
        edits.Replace(e.Oriented(TopAbs_FORWARD), BRepBuilderAPI_MakeEdge(a, b).Edge())

    def loop(w):
        iterator = BRepTools_WireExplorer(w)
        while iterator.More():
            yield cast(edits.Value(iterator.Current()), "Edge")
            iterator.Next()

    dual = np.linalg.inv(matrix).T
    for original in faces:
        old = cast(original.Oriented(TopAbs_FORWARD), "Face")
        outer = BRepTools.OuterWire_s(old)
        holes = [wire(loop(w)) for w in parts(old, "Wire") if not w.IsSame(outer)]
        new = face(wire(loop(outer)), holes)
        if plane_normal(new) @ (dual @ plane_normal(old)) < 0:
            new = new.Reversed()
        edits.Replace(old, new)
    result = check(edits.Apply(shape), "affine transformation", (1, 2, 3))
    return result, edits.Value


def _restore_planes(target, builder, planar, matrix):
    """Keep a tube cap or perforated plate available for a later extrusion.

    The curves already belong to the stretched walls. Reuse them in the
    planar boundary. Only replace simple closed loops, preserving embedded
    geometry in the general CAD representation otherwise.
    """
    supports = {hash(builder.ModifiedShape(f)): f for f in planar}
    edits = BRepTools_ReShape()
    dual = np.linalg.inv(matrix).T
    for f in parts(target, "Face"):
        source = supports.get(hash(f))
        if source is None or not builder.ModifiedShape(source).IsSame(f):
            continue
        loops = list(parts(f, "Wire"))
        if not loops or any(not w.Closed() or w.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED) for w in loops):
            continue
        outer = BRepTools.OuterWire_s(f)
        new = face(outer, [w for w in loops if not w.IsSame(outer)])
        if plane_normal(new) @ (dual @ plane_normal(source)) < 0:
            new = new.Reversed()
        edits.Replace(f, new)
    shape = check(edits.Apply(target), "planar face restoration")
    return shape, lambda old: edits.Value(builder.ModifiedShape(old))


def transform(shape, affine):
    """Apply a nonsingular affine map that changes angles or relative lengths."""
    matrix = affine[:, :3]
    faces = list(parts(shape, "Face"))
    planar = [f for f in faces if BRepAdaptor_Surface(f).GetType() == GeomAbs_Plane]
    if len(planar) == len(faces):
        result = _transform_flat(shape, matrix, affine[:, 3], faces)
        if result is not None:
            return result
    trsf = gp_GTrsf()
    for (i, j), value in np.ndenumerate(affine):
        trsf.SetValue(i + 1, j + 1, value)
    builder = BRepBuilderAPI_GTransform(shape, trsf, True)
    transformed = built(builder, "transformation")
    if planar:
        return _restore_planes(transformed, builder, planar, matrix)
    return transformed, builder.ModifiedShape
