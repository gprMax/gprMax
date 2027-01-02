"""Measurements and selections on an OCCT boundary representation in millimetres."""

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Ellipse
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp

from . import occ


def centre(entity):
    if entity.ShapeType() == TopAbs_EDGE:
        # Fixed-order line integration can miss the centre of a complete
        # ellipse by more than the pick tolerance, depending on its seam.
        curve = BRepAdaptor_Curve(occ.cast(entity, "Edge"))
        if curve.IsClosed():
            if curve.GetType() == GeomAbs_Ellipse:
                return np.array(curve.Ellipse().Location().Coord())
            if curve.GetType() == GeomAbs_Circle:
                return np.array(curve.Circle().Location().Coord())
    return occ.properties(entity)[1]


normal = occ.plane_normal


def principal_axis(face, plane):
    """Match the plane's first direction to the nearest principal axis of area.

    A trimmed plane retains its parameter direction. Alignment, however, also
    sees the mass distribution of the remaining face, including any holes.
    For a disk or regular polygon the moments coincide and only the original
    plane direction is meaningful.
    """
    props = occ.GProp_GProps(occ.point(centre(face)))
    occ.BRepGProp.SurfaceProperties_s(face, props, Eps=1e-12)
    tensor = props.MatrixOfInertia()
    inertia = np.array([[tensor.Value(i, j) for j in range(1, 4)] for i in range(1, 4)])
    values, vectors = np.linalg.eigh(plane.T @ inertia @ plane)
    if np.isclose(*values, rtol=1e-8, atol=0):
        return plane[:, 0]
    direction = vectors[:, np.argmax(abs(vectors[0]))]
    return plane @ direction * np.sign(direction[0])


def endpoints(edge):
    edge = occ.cast(edge, "Edge")
    return np.array([centre(method(edge, True)) for method in (TopExp.FirstVertex_s, TopExp.LastVertex_s)])


def half_length_parameter(curve):
    from OCP.GCPnts import GCPnts_AbscissaPoint

    half = 0.5 * GCPnts_AbscissaPoint.Length_s(curve, occ.TOL * 0.1)
    cut = GCPnts_AbscissaPoint(occ.TOL * 0.1, curve, half, curve.FirstParameter())
    if not cut.IsDone():
        raise ValueError("Could not locate the midpoint of the trimmed segment")
    return cut.Parameter()


def midpoint(edge, *, by_length=False):
    curve = BRepAdaptor_Curve(occ.cast(edge, "Edge"))
    t = half_length_parameter(curve) if by_length else (curve.FirstParameter() + curve.LastParameter()) / 2
    return np.array(curve.Value(t).Coord())


def distance(entity, location):
    vertex = BRepBuilderAPI_MakeVertex(occ.point(location)).Vertex()
    measure = BRepExtrema_DistShapeShape(vertex, entity)
    if not measure.IsDone():
        raise ValueError("Could not measure distance to picked entity")
    return measure.Value()


def wire_edges(wire):
    explorer = BRepTools_WireExplorer(occ.cast(wire, "Wire"))
    while explorer.More():
        yield explorer.Current()
        explorer.Next()


def select(shape, kind, points):
    """Select entities by unambiguous interior picks supplied in metres."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.ndim != 2 or points.shape[1] != 3 or not points.size:
        raise ValueError("Supply a point or a sequence of xyz points in metres")
    entities = list(occ.parts(shape, kind))
    selected = []
    for point in points:
        matches = [item for item in entities if distance(item, point * 1000) <= occ.TOL]
        if len(matches) != 1:
            raise ValueError(f"Expected one {kind.lower()} at {point} m, found {len(matches)}")
        if not any(matches[0].IsSame(other) for other in selected):
            selected.append(matches[0])
    return selected


def edges(shape, selection):
    """Select straight edges parallel to an axis, all edges, or individual picks."""
    from OCP.GeomAbs import GeomAbs_Line

    if not isinstance(selection, str):
        return select(shape, "Edge", selection)
    if selection == "all":
        return list(occ.parts(shape, "Edge"))
    if selection == "vertical":
        selection = "z"
    if selection not in ("x", "y", "z"):
        raise ValueError("Select edges by points, all, vertical, x, y or z")
    axis = "xyz".index(selection)
    chosen = []
    for edge in occ.parts(shape, "Edge"):
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() == GeomAbs_Line and abs(curve.Line().Direction().Coord()[axis]) > 1 - 1e-10:
            chosen.append(edge)
    if not chosen:
        raise ValueError(f"No straight edges parallel to {selection}")
    return chosen
