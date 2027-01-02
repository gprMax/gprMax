"""Profile crossings and rotation-minimising frames along CST guide paths."""

import math
from dataclasses import dataclass

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.Geom import Geom_Plane, Geom_TrimmedCurve
from OCP.GeomAbs import GeomAbs_Line
from OCP.GeomAPI import GeomAPI_IntCS
from OCP.gp import gp_Dir
from OCP.TopAbs import TopAbs_REVERSED

from gprMax.cad import occ

from .topology import centre, normal


def oriented_curve(edge):
    curve = BRepAdaptor_Curve(edge)
    a, b = curve.FirstParameter(), curve.LastParameter()
    return (curve, b, a) if edge.Orientation() == TopAbs_REVERSED else (curve, a, b)


@dataclass(frozen=True)
class Crossing:
    edge: int
    fraction: float
    edge_length: float
    distance: float
    point: np.ndarray
    tangent: np.ndarray


def crossings(edges, face):
    """Meet the infinite support plane, in traversal order, including end points."""
    origin, axis = centre(face), normal(face)
    plane = Geom_Plane(occ.point(origin), gp_Dir(*axis))
    travelled = 0.0
    for i, edge in enumerate(edges):
        curve, u, v = oriented_curve(edge)
        data = occ.BRep_Tool.Curve_s(edge, 0.0, 0.0)
        cross = GeomAPI_IntCS(Geom_TrimmedCurve(data, min(u, v), max(u, v)), plane)
        if not cross.IsDone() or cross.NbSegments():
            raise ValueError("Ambiguous guide intersection with a profile plane")
        values = [cross.Parameters(j + 1)[2] for j in range(cross.NbPoints())]
        # A fitted analytical curve can end slightly short of its plane.
        for t in (u, v):
            if abs((np.asarray(curve.Value(t).Coord()) - origin) @ axis) <= occ.TOL:
                values.append(t)
        length = GCPnts_AbscissaPoint.Length_s(curve, occ.TOL * 0.1)
        for t in sorted(set(values), reverse=v < u):
            fraction = (t - u) / (v - u)
            if -1e-8 <= fraction <= 1 + 1e-8:
                tangent = occ.unit(curve.DN(t, 1).Coord()) * np.sign(v - u)
                delta = GCPnts_AbscissaPoint.Length_s(curve, min(t, u), max(t, u), occ.TOL * 0.1)
                yield Crossing(i, fraction, length, travelled + delta, np.array(curve.Value(t).Coord()), tangent)
        travelled += length


def _reflection(normal):
    direction = occ.unit(normal)
    return np.eye(3) - 2 * np.outer(direction, direction)


def _transport(chord, before, after):
    # Two reflections carry a section without a spurious rotation
    # about the tangent at an inflection.
    if np.linalg.norm(chord) <= occ.TOL:
        return np.eye(3)
    first = _reflection(chord)
    return _reflection(after - first @ before) @ first


def _samples(curve, reverse, twist, length):
    """Subdivide until both the tangent and section rotation change slowly."""
    a, b = curve.FirstParameter(), curve.LastParameter()
    if reverse:
        a, b = b, a
    count = 12
    while count <= 768:
        parameters = np.linspace(a, b, count + 1)
        points = np.array([curve.Value(float(t)).Coord() for t in parameters])
        tangents = np.array([occ.unit(curve.DN(float(t), 1).Coord()) for t in parameters])
        if reverse:
            tangents = -tangents
        chords = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cosine = np.sum(tangents[:-1] * tangents[1:], axis=1)
        # The chord check catches a full turn between parallel tangents.
        if (
            min(cosine) >= math.cos(math.radians(5))
            and chords.sum() >= 0.9995 * length
            and abs(twist) * max(chords) <= 5 * length
        ):
            return parameters, points, tangents
        count *= 2
    raise ValueError("The CST sweep path needs finer sections. Use a final STEP export")


def frames(edges, twist):
    """Return path length in mm and (fraction, origin, rotation) by edge."""
    curves = [BRepAdaptor_Curve(e) for e in edges]
    lengths = [GCPnts_AbscissaPoint.Length_s(c, occ.TOL * 0.1) for c in curves]
    if min(lengths) <= occ.TOL:
        raise ValueError("A sweep path has a degenerate edge")
    total = sum(lengths)
    travelled = 0.0
    transport = np.eye(3)
    sections = []
    previous = None
    for edge, curve, length in zip(edges, curves, lengths):
        reverse = edge.Orientation() == TopAbs_REVERSED
        parameters, points, tangents = _samples(curve, reverse, twist * length / total, length)
        if previous is not None and np.linalg.norm(previous - tangents[0]) > 1e-6:
            raise ValueError("Varying a sweep across a nonsmooth curve join needs a final STEP export")
        previous = tangents[-1]
        group = []
        for i, (point, tangent) in enumerate(zip(points, tangents)):
            if i:
                transport = _transport(point - points[i - 1], tangents[i - 1], tangent) @ transport
            if i in (0, len(points) - 1):
                distance = length if i else 0.0
            else:
                a, b = sorted((float(parameters[0]), float(parameters[i])))
                distance = GCPnts_AbscissaPoint.Length_s(curve, a, b, occ.TOL * 0.1)
            fraction = (travelled + distance) / total
            matrix = occ.rotation(tangent, twist * fraction) @ transport
            group.append((fraction, point, matrix))
        travelled += length
        sections.append(group)
    return total, sections


def at_crossing(groups, length, twist, tangent, hit):
    """Evaluate the frame at a sketch between the sampled sections."""
    f = hit.distance / length
    t, pt, matrix = min(groups[hit.edge], key=lambda frame: abs(frame[0] - f))
    carry = _transport(hit.point - pt, matrix @ tangent, hit.tangent)
    return f, occ.rotation(hit.tangent, (f - t) * twist) @ carry @ matrix


def extend(group, edge, length, twist, extra):
    """Continue at the final curvature to cut an oblique end back to its plane."""
    curve, u, v = oriented_curve(edge)
    rate = np.array(curve.DN(v, 1).Coord())
    axis = occ.unit(rate) * np.sign(v - u)
    _, end, matrix = group[-1]
    curvature = np.zeros(3)
    if curve.GetType() != GeomAbs_Line:
        change = np.array(curve.DN(v, 2).Coord())
        curvature = (change - axis * (axis @ change)) / (rate @ rate)
    for ds in np.linspace(0, extra, max(2, 1 + math.ceil(abs(twist) * extra / (length * 5))))[1:]:
        chord = axis * ds + 0.5 * curvature * ds**2
        carry = _transport(chord, axis, occ.unit(axis + ds * curvature))
        rotation = carry @ occ.rotation(axis, twist * ds / length) @ matrix
        group.append((1 + ds / length, end + chord, rotation))
    return end, axis
