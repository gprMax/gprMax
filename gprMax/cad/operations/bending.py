"""Map layers onto a cylindrical surface in the active working coordinates."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
from OCP.BRepFill import BRepFill
from OCP.BRepLib import BRepLib
from OCP.Geom import Geom_CylindricalSurface
from OCP.Geom2d import Geom2d_Line, Geom2d_TrimmedCurve
from OCP.Geom2dConvert import Geom2dConvert
from OCP.GeomAbs import (
    GeomAbs_Cylinder,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_SurfaceOfExtrusion,
)
from OCP.GeomAPI import GeomAPI
from OCP.gp import gp_Ax3, gp_Dir, gp_Dir2d, gp_Pln, gp_Pnt, gp_Pnt2d
from OCP.TopAbs import TopAbs_REVERSED

from .. import occ
from ..topology import centre, endpoints, normal, wire_edges


def _cap(shape, limits, axis):
    """Find the lower cap and check for a constant cross-section along an axis."""
    caps = {}
    for face in occ.parts(shape, "Face"):
        surface = BRepAdaptor_Surface(face)
        kind = surface.GetType()
        if kind == GeomAbs_Plane:
            slope = abs(normal(face)[axis])
            if slope < 1e-10:
                continue
            index = np.argmin(abs(limits[:, axis] - centre(face)[axis]))
            if slope < 1 - 1e-12 or index in caps or abs(centre(face)[axis] - limits[index, axis]) > 2 * occ.TOL:
                return None
            caps[index] = face
        elif kind in (GeomAbs_Cylinder, GeomAbs_SurfaceOfExtrusion):
            direction = surface.Cylinder().Axis().Direction() if kind == GeomAbs_Cylinder else surface.Direction()
            if abs(direction.Coord()[axis]) < 1 - 1e-12:
                return None
        else:
            return None
    if len(caps) != 2:
        return None
    height = limits[1, axis] - limits[0, axis]
    area = occ.properties(caps[0])[0]
    if math.isclose(occ.properties(shape)[0], area * height, rel_tol=1e-6):
        return caps[0]
    return None


def _pcurve(edge, plane, radius):
    """Map profile (u, v) to cylinder parameters (-u / R, v), preserving rational weights."""
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() == GeomAbs_Line:
        a, b = [gp_Pnt2d(-p[0] / radius, p[1]) for p in endpoints(edge)]
        line = Geom2d_Line(a, gp_Dir2d(b.X() - a.X(), b.Y() - a.Y()))
        return Geom2d_TrimmedCurve(line, 0.0, a.Distance(b))

    data = occ.BRep_Tool.Curve_s(edge, 0.0, 0.0)
    c2 = GeomAPI.To2d_s(data, plane)
    trim = Geom2d_TrimmedCurve(c2, curve.FirstParameter(), curve.LastParameter())
    spline = Geom2dConvert.CurveToBSplineCurve_s(trim)
    for i in range(1, spline.NbPoles() + 1):
        p = spline.Pole(i)
        spline.SetPole(i, gp_Pnt2d(-p.X() / radius, p.Y()))
    if edge.Orientation() == TopAbs_REVERSED:
        spline.Reverse()
    return spline


def _surface(w, radius):
    axis = gp_Ax3(gp_Pnt(0, 0, radius), gp_Dir(0, 1, 0), gp_Dir(0, 0, -np.sign(radius)))
    return Geom_CylindricalSurface(axis, abs(radius - w))


def _wrap_edges(source, height, radius, surface):
    plane = gp_Pln(gp_Ax3(gp_Pnt(0, 0, height), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)))
    edges = []
    for edge in source:
        curve = _pcurve(edge, plane, radius)
        mapped = BRepBuilderAPI_MakeEdge(curve, surface).Edge()
        if not BRepLib.BuildCurves3d_s(mapped, occ.TOL * 0.1):
            raise ValueError("Could not map the outline to a cylinder")
        edges.append(mapped)
    return edges


def _skin(face, w, radius, wrap=None):
    """Wrap an arbitrary planar outline and its holes around the local v axis."""
    surface = _surface(w, radius)
    height = centre(face)[2]
    outer = occ.BRepTools.OuterWire_s(face)
    loops = []
    rims = []
    for wire in [outer] + [item for item in occ.parts(face, "Wire") if not item.IsSame(outer)]:
        if wrap:
            edges = [wrap.edge(e, surface) for e in wire_edges(wire)]
        else:
            edges = _wrap_edges(wire_edges(wire), height, radius, surface)
        rims.append(edges)
        loop = occ.wire(edges)
        if normal(face)[2] * radius > 0:
            loop = occ.cast(loop.Reversed(), "Wire")
        loops.append(loop)
    builder = BRepBuilderAPI_MakeFace(surface, loops[0], False)
    for loop in loops[1:]:
        builder.Add(loop)
    return builder.Face(), rims


def _turn(shape, station, radius):
    """Rigid extension of the tangent at an endpoint of the bending interval."""
    matrix = occ.rotation([0, 1, 0], -math.degrees(station / radius))
    centreline = np.array([0.0, 0.0, radius])
    return occ.transform(shape, matrix, centreline - matrix @ (centreline + [station, 0, 0]))


def _curved(shape, radius):
    limits = occ.bounds(shape)
    lo, hi = limits
    if (radius > 0 and hi[2] >= radius - occ.TOL) or (radius < 0 and lo[2] <= radius + occ.TOL):
        raise ValueError("bend radius must clear every layer")
    if occ.dimension(shape) == 2:
        if hi[2] - lo[2] > 2 * occ.TOL or BRepAdaptor_Surface(shape).GetType() != GeomAbs_Plane:
            raise ValueError("bending requires a planar sheet parallel to the uv plane")
        if hi[0] - lo[0] >= 2 * math.pi * abs(radius):
            raise ValueError("Overlapping sheet wraps are unsupported")
        return _skin(shape, lo[2], radius)[0]

    # A uniform rail can be revolved analytically. This also covers layers
    # with rounded sides or through-holes running parallel to u.
    end = _cap(shape, limits, 0)
    if end is not None:
        sweep = math.degrees((hi[0] - lo[0]) / radius)
        # A rail wound all the way around the target closes into one ring.
        return occ.revolve(_turn(end, lo[0], radius), (0, 0, radius), (0, -1, 0), np.clip(sweep, -360, 360))
    if hi[0] - lo[0] >= 2 * math.pi * abs(radius):
        raise ValueError("Overlapping wraps are unsupported")
    cap = _cap(shape, limits, 2)
    if cap is None:
        raise ValueError("bending requires a layer of constant thickness.")
    lower, bottom = _skin(cap, lo[2], radius)
    upper, top = _skin(cap, hi[2], radius)
    walls = [lower, upper]
    for inner, outer in zip(bottom, top, strict=True):
        for first, second in zip(inner, outer, strict=True):
            walls.append(BRepFill.Face_s(first, second))
    return occ.sew_faces(walls)


def bend_layer(shape, radius, u0, u1):
    # Split before mapping so adjacent rigid and curved parts have coincident
    # rims, even when a tangent boundary cuts across a hole or a trace.
    if occ.dimension(shape) == 3 and next(occ.free_faces(shape), None) is not None:
        raise ValueError("Separate sheets from volumes before bending a mixed shape")
    cuts = [BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(x, 0, 0), gp_Dir(1, 0, 0))).Face() for x in (u0, u1)]
    split = occ.boolean("split", shape, cuts).Shape()
    results = []
    for section in occ.parts(split, "Solid" if occ.dimension(shape) == 3 else "Face"):
        u = centre(section)[0]
        if u < u0 or u > u1:
            mapped = _turn(section, np.clip(u, u0, u1), radius)
        else:
            mapped = _curved(section, radius)
        results.append(occ.check(mapped, "bent section"))
    if not results:
        raise ValueError("Empty bending region")
    if len(results) == 1:
        return results[0]
    combined = occ.boolean("add", results[0], results[1:]).Shape()
    if abs((u1 - u0) / radius) > math.pi:
        expected = sum(occ.properties(part)[0] for part in results)
        if not math.isclose(occ.properties(combined)[0], expected, rel_tol=1.0e-5):
            raise ValueError("The bend intersects itself.")
    return combined
