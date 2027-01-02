"""Miter offsets of planar walls between two parallel open ends."""

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_BSplineSurface, GeomAbs_Plane
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_REVERSED

from .. import occ
from ..topology import centre


def _plane(face):
    """Recover planar spline patches only when the entire control net is flat."""
    surface = BRepAdaptor_Surface(face)
    kind = surface.GetType()
    if kind == GeomAbs_Plane:
        return occ.plane_normal(face)
    if kind not in (GeomAbs_BezierSurface, GeomAbs_BSplineSurface):
        return None
    spline = surface.Bezier() if kind == GeomAbs_BezierSurface else surface.BSpline()
    u = (surface.FirstUParameter() + surface.LastUParameter()) / 2
    v = (surface.FirstVParameter() + surface.LastVParameter()) / 2
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(u, v, p, du, dv)
    direction = np.cross(du.Coord(), dv.Coord())
    if np.linalg.norm(direction) < 1e-14:
        return None
    n = occ.unit(direction)
    for i in range(1, spline.NbUPoles() + 1):
        for j in range(1, spline.NbVPoles() + 1):
            if abs(n @ np.subtract(spline.Pole(i, j).Coord(), p.Coord())) > occ.TOL:
                return None
    return -n if face.Orientation() == TopAbs_REVERSED else n


def _profile(segments, length, offset):
    """Intersect consecutive straight segments after a signed normal offset."""
    lines = []
    joints = [0.0]
    end = 0.0
    for low, high, slope, intercept in sorted(segments):
        if abs(low - end) > occ.TOL or high - low <= occ.TOL:
            return None
        if lines:
            a, b = lines[-1]
            if abs((a - slope) * low + b - intercept) > occ.TOL:
                return None
            if abs(a - slope) < 1e-12:
                end = high
                continue
            # The original joint lies at low. Separate parallel offsets
            # change its axial position by the difference of their rises.
            cut = low - offset * (a + slope) / (np.hypot(a, 1) + np.hypot(slope, 1))
            if cut <= joints[-1] + occ.TOL:
                return None
            joints.append(cut)
        lines.append((slope, intercept))
        end = high
    if abs(end - length) > occ.TOL or joints[-1] >= length - occ.TOL:
        return None
    return joints, [(a, b + offset * np.hypot(1, a)) for a, b in lines]


def planar_wall_offset(shape, openings, thickness):
    """Offset a sequence of convex polygonal sections with fixed side directions.

    A break in slope on one wall need not coincide with its neighbour's
    break after offsetting. Insert a section at every new joint, intersect
    neighbouring walls there, and join the resulting planar strips.
    """
    if len(openings) != 2 or len(list(occ.parts(shape, "Solid"))) != 1 or any(occ.free_faces(shape)):
        return None
    axis, opposite = map(_plane, openings)
    if axis is None or opposite is None or np.linalg.norm(axis + opposite) > 1e-10:
        return None
    origin = centre(openings[1])
    length = (centre(openings[0]) - origin) @ axis
    if length <= occ.TOL:
        return None
    x = occ.unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    basis = np.column_stack((x, np.cross(axis, x)))
    normals, paths = [], []
    for face in occ.parts(shape, "Face"):
        if len(list(occ.parts(face, "Wire"))) != 1:
            return None
        if any(face.IsSame(end) for end in openings):
            continue
        n = _plane(face)
        if n is None:
            return None
        # In the transverse frame each wall satisfies
        # direction · (x,y) = slope * z + intercept. A normal offset
        # of t adds t * sqrt(1 + slope**2) to that intercept.
        transverse = n @ basis
        scale = np.linalg.norm(transverse)
        if scale < 1e-10:
            return None
        direction = transverse / scale
        index = next((i for i, old in enumerate(normals) if np.linalg.norm(direction - old) < 1e-10), None)
        if index is None:
            index = len(normals)
            normals.append(direction)
            paths.append([])
        heights = [(centre(v) - origin) @ axis for v in occ.parts(face, "Vertex")]
        paths[index].append((min(heights), max(heights), -(n @ axis) / scale, n @ (centre(face) - origin) / scale))
    if len(normals) < 3 or all(len(path) == 1 for path in paths):
        return None
    order = np.argsort([np.arctan2(n[1], n[0]) for n in normals])
    normals = np.asarray(normals)[order]
    pairs = np.stack([normals, np.roll(normals, -1, axis=0)], axis=1)
    if np.any(np.linalg.det(pairs) < 1e-10):
        return None

    def section_solid(delta):
        profiles = [_profile(paths[i], length, delta) for i in order]
        if any(p is None for p in profiles):
            return None
        levels = sorted({z for joints, _ in profiles for z in joints} | {length})
        rings = []
        last = -np.inf
        for z in levels:
            if z - last < occ.TOL:
                continue
            last = z
            levels_xy = []
            for joints, lines in profiles:
                a, b = lines[np.searchsorted(joints, z, side="right") - 1]
                levels_xy.append(a * z + b)
            rhs = np.stack([levels_xy, np.roll(levels_xy, -1)], axis=1)
            vertices = np.linalg.solve(pairs, rhs[..., None])[..., 0]
            if np.max(vertices @ normals.T - levels_xy) > occ.TOL:
                return None
            if np.any(np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1) <= occ.TOL):
                return None
            rings.append(origin + z * axis + vertices @ basis.T)
        return occ.check(occ.sew_rings(rings), "offset sections", (3,))

    # Check that the complete shape fits this construction, excluding
    # lobed sections, inner cavities and discontinuous steps.
    original = section_solid(0.0)
    if original is None or not np.isclose(
        occ.properties(original)[0], occ.properties(shape)[0], rtol=1e-10, atol=occ.TOL**3
    ):
        return None
    return section_solid(thickness)
