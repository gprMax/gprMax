"""Analytic and interpolated OpenCASCADE edges for CAD profiles (millimetres)."""

import math

import numpy as np

from . import occ


def disk(origin, u, v, radius, inner_radius=0, *, radial=None):
    """Build one disk or annulus, with optional explicit radial vectors for facets."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir

    if not np.isfinite(radius) or not 0 <= inner_radius < radius:
        raise ValueError("Expected positive radius and smaller nonnegative inner radius")

    def ring(r):
        if radial is not None:
            return occ.polygon(origin + r * radial)
        axes = gp_Ax2(occ.point(origin), gp_Dir(*np.cross(u, v)), gp_Dir(*u))
        return occ.wire([BRepBuilderAPI_MakeEdge(gp_Circ(axes, r)).Edge()])

    return occ.face(ring(radius), [ring(inner_radius)] if inner_radius else [])


def nodes(degree):
    """Chebyshev–Lobatto interpolation points mapped to [0, 1]."""
    return (1 - np.cos(np.pi * np.arange(degree + 1) / degree)) / 2


def bernstein(t, degree):
    """Evaluate the Bernstein basis at the specified parameters."""
    return np.array([math.comb(degree, k) * (1 - t) ** (degree - k) * t**k for k in range(degree + 1)]).T


def bezier(controls):
    """Create one edge from Bézier control points, retaining its orientation."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BezierCurve

    try:
        from OCP.TColgp import TColgp_Array1OfPnt
    except ImportError:  # OCCT 8
        from OCP.collections import Array1_gp_Pnt as TColgp_Array1OfPnt

    poles = TColgp_Array1OfPnt(1, len(controls))
    for i, p in enumerate(controls, 1):
        poles.SetValue(i, occ.point(p))
    return BRepBuilderAPI_MakeEdge(Geom_BezierCurve(poles)).Edge()


def spline(points, periodic=False):
    """Interpolate, rather than approximate, the specified xyz points."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GeomAPI import GeomAPI_Interpolate

    try:
        from OCP.TColgp import TColgp_HArray1OfPnt
    except ImportError:
        from OCP.collections import HArray1_gp_Pnt as TColgp_HArray1OfPnt

    points = np.array([occ.xyz(p) for p in points])
    if len(points) < 2 or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= occ.TOL):
        raise ValueError("A spline needs distinct successive points")
    if periodic and np.linalg.norm(points[-1] - points[0]) <= occ.TOL:
        points = points[:-1]
    data = TColgp_HArray1OfPnt(1, len(points))
    for i, p in enumerate(points, 1):
        data.SetValue(i, occ.point(p))
    fit = GeomAPI_Interpolate(data, periodic, occ.TOL)
    fit.Perform()
    if not fit.IsDone():
        raise ValueError("Cannot interpolate the profile spline")
    return BRepBuilderAPI_MakeEdge(fit.Curve()).Edge()


def control_spline(points):
    """CST Spline points are quadratic B-spline poles with midpoint joins."""
    points = np.asarray(points, dtype=float)
    closed = np.linalg.norm(points[0] - points[-1]) <= occ.TOL
    if len(points) < 3 + int(closed):
        raise ValueError("Insufficient CST spline control points")
    if closed:
        points = np.vstack((points[-2], points))
    edges = []
    for i in range(1, len(points) - 1):
        a, b, c = points[i - 1 : i + 2]
        start = (a + b) / 2 if closed or i > 1 else a
        end = (b + c) / 2 if closed or i < len(points) - 2 else c
        edges.append(bezier((start, b, end)))
    return edges


def arc(start, via, end):
    """Circular edge through three distinct, non-collinear points."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GC import GC_MakeArcOfCircle

    chord = end - start
    if np.linalg.norm(chord) <= occ.TOL or np.linalg.norm(np.cross(occ.unit(chord), via - start)) <= occ.TOL:
        raise ValueError("A CAD arc needs three distinct, non-collinear points")
    curve = GC_MakeArcOfCircle(occ.point(start), occ.point(via), occ.point(end))
    if not curve.IsDone():
        raise ValueError("Could not construct the requested circular arc")
    return BRepBuilderAPI_MakeEdge(curve.Value()).Edge()
