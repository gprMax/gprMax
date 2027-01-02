"""Project trimmed curves onto planar and cylindrical faces."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepLib import BRepLib
from OCP.Geom import Geom_Plane
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.GeomProjLib import GeomProjLib
from OCP.gp import gp_Pnt2d
from OCP.TopAbs import TopAbs_REVERSED

from .. import occ
from ..topology import endpoints, half_length_parameter


def _interpolate(uv):
    """Use the original parameter interval so later midpoint picks are reproducible."""
    from OCP.Geom2dAPI import Geom2dAPI_Interpolate

    try:
        from OCP.TColgp import TColgp_HArray1OfPnt2d
        from OCP.TColStd import TColStd_HArray1OfReal
    except ImportError:  # OCCT 8
        from OCP.collections import HArray1_double as TColStd_HArray1OfReal
        from OCP.collections import HArray1_gp_Pnt2d as TColgp_HArray1OfPnt2d
    coords = TColgp_HArray1OfPnt2d(1, len(uv))
    parameters = TColStd_HArray1OfReal(1, len(uv))
    for i, (u, v) in enumerate(uv, 1):
        coords.SetValue(i, gp_Pnt2d(u, v))
        parameters.SetValue(i, (i - 1) / (len(uv) - 1))
    fit = Geom2dAPI_Interpolate(coords, parameters, False, occ.TOL * 0.01)
    fit.Perform()
    if not fit.IsDone():
        raise ValueError("surface projection did not converge")
    return fit.Curve()


def fit_surface(edge, surface, mapping, radius, tolerance):
    """Fit a parameter curve, checking the actual error at interleaved points."""
    curve = BRepAdaptor_Curve(edge)
    for n in (16, 32, 64, 128, 256, 512, 1024, 2048):
        params = np.linspace(curve.FirstParameter(), curve.LastParameter(), 2 * n + 1)
        samples = np.array([curve.Value(t).Coord() for t in params])
        uv = mapping(samples)
        fit = _interpolate(uv[::2])
        check = np.array([fit.Value((i + 0.5) / n).Coord() for i in range(n)])
        if np.max(np.abs((check - uv[1::2]) * [radius, 1])) < tolerance:
            mapped = BRepBuilderAPI_MakeEdge(fit, surface).Edge()
            if not BRepLib.BuildCurves3d_s(mapped, occ.TOL * 0.1):
                raise ValueError("Could not build a curve on the target cylinder")
            return occ.cast(mapped.Oriented(edge.Orientation()), "Edge")
    raise ValueError("curve approximation on the cylinder did not converge")


def radial_projection(edge, face):
    """Project along the normals of the cylinder."""
    cylinder = BRepAdaptor_Surface(face).Cylinder()
    center = np.array(cylinder.Location().Coord())
    frame = cylinder.Position()
    axes = np.array([d.Coord() for d in (frame.XDirection(), frame.YDirection(), frame.Direction())])

    def coordinates(samples):
        x, y, z = axes @ (samples - center).T
        if np.min(np.hypot(x, y)) <= occ.TOL:
            raise ValueError("projection crosses the cylinder axis")
        return np.column_stack((np.unwrap(np.arctan2(y, x)), z))

    return fit_surface(edge, occ.BRep_Tool.Surface_s(face), coordinates, cylinder.Radius(), occ.TOL)


def _flat(edge, plane):
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() == GeomAbs_Line:
        points = endpoints(edge)
        n = np.array(plane.Axis().Direction().Coord())
        height = (points - np.array(plane.Location().Coord())) @ n
        a, b = points - np.outer(height, n)
        if np.linalg.norm(a - b) <= occ.TOL:
            return None
        return occ.line(a, b)
    data = occ.BRep_Tool.Curve_s(edge, 0.0, 0.0)
    projected = GeomProjLib.ProjectOnPlane_s(data, Geom_Plane(plane), plane.Axis().Direction(), True)
    mapped = BRepBuilderAPI_MakeEdge(projected, curve.FirstParameter(), curve.LastParameter()).Edge()
    return occ.cast(mapped.Oriented(edge.Orientation()), "Edge")


def _clip(edge, face):
    result = occ.boolean("intersect", edge, [face], simplify=False).Shape()
    parts = [occ.cast(e.Oriented(edge.Orientation()), "Edge") for e in occ.parts(result, "Edge")]
    parts.sort(key=lambda e: BRepAdaptor_Curve(e).FirstParameter(), reverse=edge.Orientation() == TopAbs_REVERSED)
    return parts


def project_edges(source, face):
    """Return the projected edges and the relative locations of original arc midpoints."""
    surface = BRepAdaptor_Surface(face)
    kind = surface.GetType()
    edges = []
    mid_parameters = {}
    for edge in source:
        if kind == GeomAbs_Plane:
            projected = _flat(edge, surface.Plane())
        elif kind == GeomAbs_Cylinder:
            projected = radial_projection(edge, face)
        else:
            raise ValueError("Projection requires a planar or cylindrical face.")
        if projected is None:
            continue
        pieces = None
        if kind == GeomAbs_Cylinder and surface.LastUParameter() - surface.FirstUParameter() >= 2 * math.pi - 1.0e-9:
            # Do not introduce an artificial vertex at the surface's parameter seam.
            limits = occ.bounds(projected)
            target = occ.bounds(face)
            if np.all(limits[0] >= target[0] - 2 * occ.TOL) and np.all(limits[1] <= target[1] + 2 * occ.TOL):
                pieces = [projected]
        if pieces is None:
            pieces = _clip(projected, face)
        if len(pieces) == 1 and BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line:
            original = BRepAdaptor_Curve(edge)
            lo, hi = original.FirstParameter(), original.LastParameter()
            a, b = BRepAdaptor_Curve(projected), BRepAdaptor_Curve(pieces[0])
            if abs(a.FirstParameter() - b.FirstParameter()) + abs(a.LastParameter() - b.LastParameter()) < occ.TOL:
                mid_parameters[len(edges)] = (half_length_parameter(original) - lo) / (hi - lo)
        edges.extend(pieces)
    return edges, mid_parameters
