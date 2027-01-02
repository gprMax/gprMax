"""Geometric queries on placed OpenCASCADE shapes. Public lengths are in metres."""

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape, BRepExtrema_IsInFace
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_BSplineSurface, GeomAbs_Plane
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.IntCurveSurface import IntCurveSurface_In, IntCurveSurface_Out
from OCP.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from . import occ


def tessellate(shape, deflection=None, angle=0.14, *, relative=False):
    """Return vertices and consistently oriented triangles, including inside walls."""
    span = np.ptp(occ.bounds(shape), axis=0).max()
    tolerance = span / 2000 if deflection is None else float(deflection) * (1 if relative else 1000)
    if not np.isfinite(tolerance) or not np.isfinite(angle) or min(tolerance, angle) <= 0:
        raise ValueError("Positive finite tessellation tolerances are required")
    mesh = BRepMesh_IncrementalMesh(shape, max(tolerance, occ.TOL), relative, float(angle))
    if not mesh.IsDone():
        raise ValueError("CAD tessellation failed")
    points, triangles = [], []
    for face in occ.parts(shape, "Face"):
        loc = TopLoc_Location()
        tri = occ.BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            raise ValueError("A CAD face could not be tessellated")
        transform = loc.Transformation()
        start = len(points) - 1
        points.extend(tri.Node(i).Transformed(transform).Coord() for i in range(1, tri.NbNodes() + 1))
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            triangles.append((a + start, b + start, c + start))
    vertices = np.array(points)
    _, first, remap = np.unique(vertices.round(10), axis=0, return_index=True, return_inverse=True)
    faces = remap.ravel()[np.asarray(triangles)]
    valid = (np.diff(np.sort(faces, axis=1), axis=1) != 0).all(axis=1)
    return vertices[first] / 1000, faces[valid]


def distances(shape, points):
    """Shortest distances to the supplied CAD entity, in metres."""
    measure = BRepExtrema_DistShapeShape()
    measure.LoadS2(shape)
    for point in points:
        measure.LoadS1(BRepBuilderAPI_MakeVertex(occ.point(point * 1000)).Vertex())
        if not measure.Perform() or not measure.IsDone():
            raise ValueError("Failed to measure distance to CAD geometry")
        yield measure.Value() / 1000


def face_at(shape, position, tolerance):
    """Select exactly one trimmed face, including the effect of holes."""
    position = occ.xyz(position)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("A finite non-negative distance tolerance is required")
    selected = None
    for face in occ.parts(shape, "Face"):
        if next(distances(face, [position])) <= tolerance:
            if selected is not None:
                raise ValueError("Multiple CAD faces at this point. Pick a point inside one face.")
            selected = face
    if selected is None:
        raise ValueError("No CAD face at this point")
    return selected


class _Intersections:
    """Reuse the CAD surface intersector over batches on spline solids.

    Only accept matching results on two whole lines. Each must have a
    sequence of alternating entries and exits through face interiors.
    Measure the nearest boundary directly for uncertain crossings. This
    also avoids the solid classifier missing a turn of a helicoidal wall.
    """

    directions = (gp_Dir(0.189, 0.7, -0.57), gp_Dir(-0.81, 0.431, 0.242))

    def __init__(self, solid, tolerance):
        self.ray = IntCurvesFace_ShapeIntersector()
        self.ray.Load(solid, tolerance)
        self.tolerance = tolerance
        self.nearest = BRepExtrema_DistShapeShape()
        self.nearest.LoadS2(occ.compound(occ.parts(solid, "Face")))
        self.gap = 16 * max(tolerance, occ.TOL)
        self.span = 2 * np.linalg.norm(np.ptp(occ.bounds(solid), axis=0)) + self.gap

    def _cross(self, point, direction):
        ray = self.ray
        ray.Perform(gp_Lin(point, direction), -self.span, self.span)
        if not ray.IsDone() or ray.NbPnt() % 2:
            return None
        previous = -self.span
        inside = False
        for i in range(1, ray.NbPnt() + 1):
            t = ray.WParameter(i)
            if t - previous <= self.gap or abs(t) <= self.gap or ray.State(i) != TopAbs_IN:
                return None
            if ray.Transition(i) != (IntCurveSurface_In if i % 2 else IntCurveSurface_Out):
                return None
            previous = t
            if t < 0:
                inside = not inside
        return inside

    def classify(self, point):
        first, second = self.directions
        value = self._cross(point, first)
        if value is not None and value == self._cross(point, second):
            return value
        measure = self.nearest
        measure.LoadS1(BRepBuilderAPI_MakeVertex(point).Vertex())
        if not measure.Perform() or not measure.IsDone():
            return None
        if measure.Value() <= self.tolerance:
            return True
        if measure.NbSolution() != 1 or measure.SupportTypeShape2(1) != BRepExtrema_IsInFace:
            return None
        face = occ.cast(measure.SupportOnShape2(1), "Face")
        if face.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED):
            return None
        # Only use a unique, regular, perpendicular projection. On a rim
        # or at a surface singularity the face normal can be ambiguous.
        foot, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        BRepAdaptor_Surface(face).D1(*measure.ParOnFaceS2(1), foot, du, dv)
        normal = du.Crossed(dv)
        if normal.Magnitude() == 0:
            return None
        distance = gp_Vec(foot, point).Dot(normal) / normal.Magnitude()
        if abs(distance) < 0.999999 * measure.Value():
            return None
        return (distance < 0) != (face.Orientation() == TopAbs_REVERSED)


def _classify(solid, points, surface, tolerance):
    classifier = BRepClass3d_SolidClassifier(solid)
    states = (TopAbs_ON,) if surface else (TopAbs_IN, TopAbs_ON)
    intersector = None
    if any(
        BRepAdaptor_Surface(f).GetType() in (GeomAbs_BSplineSurface, GeomAbs_BezierSurface)
        for f in occ.parts(solid, "Face")
    ):
        if surface:
            boundary = occ.compound(occ.parts(solid, "Face"))
            for d in distances(boundary, points):
                yield d <= tolerance * 1e-3
            return
        intersector = _Intersections(solid, tolerance)
    for point in points:
        p = occ.point(point * 1000)
        if intersector is not None:
            value = intersector.classify(p)
            if value is not None:
                yield value
                continue
        classifier.Perform(p, tolerance)
        yield classifier.State() in states


def contains(shape, points, *, surface=False, tolerance=1e-10):
    """Point membership or boundary membership, reusing classifiers over a batch."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError("Expected an array of finite xyz points in metres")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("A finite non-negative distance tolerance is required")
    if occ.dimension(shape) == 2:
        return np.fromiter(distances(shape, pts), float) <= tolerance
    result = np.zeros(len(pts), bool)
    for solid in occ.parts(shape, "Solid"):
        ids = np.flatnonzero(~result)
        if not len(ids):
            break
        result[ids] = np.fromiter(_classify(solid, pts[ids], surface, tolerance * 1000), bool, count=len(ids))
    return result


def contact_width(shape, a, b, axis, *, side=None, width=None):
    """Largest circular contact diameter or supported width of a picked line.

    Only faces normal to the feed can form planar contacts. Inner contours
    count as edges, so a nearby clearance hole reduces the supported radius.
    """
    result = np.inf
    for p in np.array([a, b]):
        matches = []
        for face in occ.parts(shape, "Face"):
            surface = BRepAdaptor_Surface(face)
            if surface.GetType() != GeomAbs_Plane:
                continue
            direction = surface.Plane().Axis().Direction().Coord()
            if abs(direction[axis]) < 1 - 1e-12 or next(distances(face, [p])) > 1e-10:
                continue
            matches.append(face)
        if not matches:
            continue
        if side is not None:
            offset = np.eye(3)[side] * width / 2
            line = occ.line((p - offset) * 1000, (p + offset) * 1000)
            common = occ.boolean("intersect", line, matches).Shape()
            length = occ.properties(common, 1)[0] / 1000 if occ.dimension(common) == 1 else 0
            result = min(result, length)
        else:
            boundary = occ.compound(e for f in matches for e in occ.parts(f, "Edge"))
            gap = next(distances(boundary, [p]))
            if gap > 1e-10:
                result = min(result, 2 * gap)
    return result
