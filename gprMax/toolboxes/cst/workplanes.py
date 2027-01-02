"""Working plane placement from trimmed surfaces and curved edges."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp_Face
from OCP.GeomAbs import (
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Ellipse,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_Torus,
)
from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCP.gp import gp_Pnt, gp_Vec
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_REVERSED

from gprMax.cad import occ

from .topology import centre, distance, midpoint, normal


def _axes(position):
    return tuple(
        np.asarray(item.Coord())
        for item in (position.Location(), position.XDirection(), position.YDirection(), position.Direction())
    )


def _elliptical_point(face, origin):
    rims = [BRepAdaptor_Curve(edge) for edge in occ.parts(face, "Edge")]
    ellipses = [e.Ellipse() for e in rims if e.IsClosed() and e.GetType() == GeomAbs_Ellipse]
    if len(ellipses) != 2:
        return None
    ellipse = ellipses[0]
    base, x, y, w = _axes(ellipse.Position())
    span = (np.array(ellipses[1].Location().Coord()) - base) @ w
    height = (origin - base) @ w
    lo, hi = sorted((0.0, span))
    if np.linalg.norm(origin - base - height * w) > occ.TOL:
        return None
    return base + np.clip(height, lo, hi) * w + ellipse.MinorRadius() * y * (-1 if height > hi else 1)


def _axial_point(surface, origin, reference):
    """Resolve the non-unique projections along an axis of revolution."""
    kind = surface.GetType()
    if kind == GeomAbs_Sphere:
        primitive = surface.Sphere()
    elif kind == GeomAbs_Cylinder:
        primitive = surface.Cylinder()
    elif kind == GeomAbs_Cone:
        primitive = surface.Cone()
    elif kind == GeomAbs_Torus:
        primitive = surface.Torus()
    else:
        return None
    base, x, y, w = _axes(primitive.Position())
    h = (origin - base) @ w
    if np.linalg.norm(origin - base - h * w) > occ.TOL:
        return None
    if kind == GeomAbs_Sphere:
        if abs(h) <= occ.TOL:
            ref = x if reference is None else reference
            if abs(ref @ w) < 1e-10:
                return base + primitive.Radius() * ref
            h = ref @ w
        # At a clipped pole CST selects the point at azimuth pi.
        v = surface.LastVParameter() if h > 0 else surface.FirstVParameter()
        return np.asarray(surface.Value(math.pi, v).Coord())
    if kind == GeomAbs_Torus:
        anchor = base + x * primitive.MajorRadius()
        return anchor + occ.unit(origin - anchor) * primitive.MinorRadius()
    if kind == GeomAbs_Cone:
        angle = primitive.SemiAngle()
        h = h * math.cos(angle) - primitive.RefRadius() * math.sin(angle)
    v = np.clip(h, surface.FirstVParameter(), surface.LastVParameter())
    return np.asarray(surface.Value(math.pi / 2, v).Coord())


def _closest(face, surface, origin, reference):
    if surface.GetType() == GeomAbs_SurfaceOfExtrusion:
        point = _elliptical_point(face, origin)
    else:
        point = _axial_point(surface, origin, reference)
    if point is not None and distance(face, point) <= occ.TOL:
        return point
    vertex = BRepBuilderAPI_MakeVertex(occ.point(origin)).Vertex()
    nearest = BRepExtrema_DistShapeShape(vertex, face)
    if not nearest.IsDone() or not nearest.NbSolution():
        raise ValueError("Could not locate the picked surface from the WCS")
    return np.asarray(nearest.PointOnShape2(1).Coord())


def _surface_normal(face, point):
    surface = BRepAdaptor_Surface(face)
    if surface.GetType() == GeomAbs_Plane:
        return normal(face)
    data = ShapeAnalysis_Surface(occ.BRep_Tool.Surface_s(face))
    u, v = data.ValueOfUV(occ.point(point), occ.TOL).Coord()
    n = gp_Vec()
    BRepGProp_Face(face).Normal(u, v, gp_Pnt(), n)
    if n.Magnitude() < 1e-12 and surface.GetType() == GeomAbs_Sphere:
        radial = point - np.asarray(surface.Sphere().Location().Coord())
        return occ.unit(radial) * (-1 if face.Orientation() == TopAbs_REVERSED else 1)
    return occ.unit(n.Coord())


def align_face(frame, face, reference):
    face = occ.cast(face, "Face")
    surface = BRepAdaptor_Surface(face)
    if surface.GetType() == GeomAbs_Plane:
        frame.origin = centre(face)
    else:
        frame.origin = _closest(face, surface, frame.origin, reference)
    frame.orient(_surface_normal(face, frame.origin))


def _parameter(curve, side, point, seam=None):
    low, high = curve.FirstParameter(), curve.LastParameter()
    if curve.IsClosed() and curve.GetType() == GeomAbs_Circle:
        base, x, y, _ = _axes(curve.Circle().Position())
        a, b = (point - base) @ x, (point - base) @ y
        if math.hypot(a, b) <= occ.TOL:
            if seam is None:
                return low
            a, b = (seam - base) @ x, (seam - base) @ y
        return math.atan2(b, a)
    if curve.IsClosed() and curve.GetType() == GeomAbs_Ellipse:
        base, _, _, w = _axes(curve.Ellipse().Position())
        if np.linalg.norm(np.cross(point - base, w)) <= occ.TOL:
            return math.pi / 2 if side.Orientation() != TopAbs_REVERSED else -math.pi / 2
    data = occ.BRep_Tool.Curve_s(side, 0.0, 0.0)
    projection = GeomAPI_ProjectPointOnCurve(occ.point(point), data, low, high)
    candidates = [low, high] + [projection.Parameter(j + 1) for j in range(projection.NbPoints())]
    return min(candidates, key=lambda t: np.linalg.norm(np.asarray(curve.Value(t).Coord()) - point))


def edge_axes(model, frame, mode):
    """Return the tangent and optional adjacent face normal for a WCS pick."""
    pick = model.history.edges[-1]
    a, b = pick.points
    centred = mode in ("edgeandface", "edgecenter")
    if pick.solid is None:
        return b - a, None
    body = model.body(pick.solid)
    edge = body.find("Edge", pick.index)
    curve = BRepAdaptor_Curve(edge)
    if not centred and curve.GetType() == GeomAbs_Line:
        return b - a, None
    if mode == "rotationedge":
        raise ValueError("CST RotationEdge needs a straight edge")
    faces = [body.faces[i] for i in sorted(body.faces, reverse=True)]
    preferred = body.edge_faces.get(pick.index)
    if not centred and preferred in body.faces:
        if BRepAdaptor_Surface(body.faces[preferred]).GetType() == GeomAbs_Sphere:
            preferred = pick.index
        elif preferred == 3 and body.faces.keys() <= {1, 3} and len(body.edges) == 2 and pick.index == 1:
            # On a ring CST runs both edge tangents in the same direction.
            faces = [occ.cast(body.faces[3].Reversed(), "Face")]
            preferred = None
    if preferred in body.faces:
        faces.insert(0, body.faces[preferred])
    if mode == "edgeandface":
        faces = model.selected_faces()[-1:] + faces
    faces.extend(occ.parts(body.shape, "Face"))
    for face in faces:
        for side in occ.parts(face, "Edge"):
            if not side.IsSame(edge):
                continue
            curve = BRepAdaptor_Curve(side)
            if centred:
                t = (curve.FirstParameter() + curve.LastParameter()) / 2
                frame.origin = midpoint(side)
                if pick.index in body.rims and curve.IsClosed():
                    frame.origin = 2 * centre(side) - body.rims[pick.index][1]
                    t = _parameter(curve, side, frame.origin)
            else:
                t = _parameter(curve, side, frame.origin, body.rims.get(pick.index, (None, None))[1])
            tangent = np.asarray(curve.DN(t, 1).Coord())
            if side.Orientation() == TopAbs_REVERSED:
                tangent = -tangent
            return tangent, _surface_normal(face, frame.origin) if centred else None
    return b - a, None
