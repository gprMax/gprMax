"""CST analytic, helical and faceted revolutions in global coordinates."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Line

from gprMax.cad import occ

from .topology import centre, normal


def revolve(profile, origin, axis, p, *, height, parent_centre):
    """Rotate a face and keep the correct section reference for each mode."""
    angle = p.scalar("angle", 360)
    start = p.scalar("startangle") if parent_centre is None else 0
    if start:
        rot = occ.rotation(axis, start)
        profile = occ.transform(profile, rot, origin - rot @ origin)
    steps = p.integer("nsteps")
    ratio = p.scalar("radiusratio", 1)
    if not steps and not height and ratio == 1:
        return occ.revolve(profile, origin, axis, angle)
    if ratio <= 0 or not 0 <= steps <= 4096 or not 0 < abs(angle) <= 36000:
        raise ValueError("Invalid helical profile dimensions")
    loops = list(occ.parts(profile, "Wire"))
    if steps:
        if len(loops) > 1:
            raise ValueError("CST does not support segmented rotation of a face with holes")
        # CST NSteps is per turn, with a shorter final facet if necessary.
        count = math.ceil(abs(angle) * steps / 360)
        if count > 4096 or steps < 3:
            raise ValueError("Invalid number of segmented rotation steps")
        parameters = np.r_[np.arange(count) * (360 / steps / abs(angle)), 1.0]
    else:
        parameters = np.linspace(0, 1, max(8, math.ceil(abs(angle) / 7.5)) + 1)
    segmented = steps and p.flag("segmentedprofile")
    # The analytic path uses the centre of the bounds. For a drawn
    # section measure the box in its plane, including after StartAngle.
    if segmented:
        # CST places a tessellated section by its average vertex.
        pivot = np.mean([centre(v) for v in occ.parts(profile, "Vertex")], axis=0)
    elif parent_centre is not None:
        pivot = parent_centre
    else:
        n = normal(profile)
        basis = np.vstack((occ.unit(np.cross(n, axis)), n, axis))
        pivot = basis.T @ occ.bounds(occ.transform(profile, basis)).mean(axis=0)
    origin = origin + axis * (axis @ (pivot - origin))
    radial = pivot - origin
    if steps:
        positions = []
        pitch = height if segmented or angle > 0 else -height
        for t in parameters:
            rotation = occ.rotation(axis, angle * t)
            delta = pitch * t * axis + radial * (ratio - 1) * t
            positions.append((rotation, origin + rotation @ (delta - origin)))
    else:
        positions = _spiral_frames(profile, origin, axis, angle, height, ratio, radial, parameters)

    closed = abs(angle) == 360 and not height and ratio == 1
    if segmented:
        return _triangulate(loops[0], positions, angle * normal(profile) @ np.cross(axis, radial), closed)

    def rotate_loop(loop):
        wires = [occ.cast(occ.transform(loop, *placement), "Wire") for placement in positions]
        if closed:
            wires[-1] = wires[0]
        return occ.loft(wires, ruled=bool(steps), align=False)

    if len(loops) == 1:
        return rotate_loop(loops[0])
    outer = occ.BRepTools.OuterWire_s(occ.cast(profile, "Face"))
    # A single transformation per section keeps off-centre holes in
    # position as the centre of the entire profile follows a spiral.
    stock = rotate_loop(outer)
    cutters = [rotate_loop(loop) for loop in loops if not loop.IsSame(outer)]
    return occ.check(occ.boolean("subtract", stock, cutters).Shape(), "perforated rotation", (3,))


def _triangulate(loop, positions, direction, closed):
    """SegmentedProfile splits nonplanar panels along a directed diagonal."""
    explorer = BRepTools_WireExplorer(loop)
    points = []
    while explorer.More():
        if BRepAdaptor_Curve(explorer.Current()).GetType() != GeomAbs_Line:
            raise ValueError("SegmentedProfile requires a polygon")
        points.append(centre(explorer.CurrentVertex()))
        explorer.Next()
    if direction > 0:
        points.reverse()
    rings = [points @ rot.T + offset for rot, offset in positions]
    faces = []
    for a, b in zip(rings, rings[1:]):
        for j in range(len(points)):
            for triangle in ([a[j - 1], a[j], b[j]], [a[j - 1], b[j], b[j - 1]]):
                if np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])) > occ.TOL**2:
                    faces.append(occ.face(occ.polygon(triangle)))
    if not closed:
        faces.extend(occ.face(occ.polygon(ring)) for ring in (rings[0], rings[-1]))
    return occ.sew_faces(faces)


def _spiral_frames(profile, origin, axis, angle, height, ratio, radial, parameters):
    """Transport a section at a fixed angle to the spiral's tangent."""
    direction = occ.unit(radial)
    radius = np.linalg.norm(radial)
    theta = math.radians(angle)
    dr = (ratio - 1) * radius / theta
    dz = height / theta

    def frame(t):
        u = occ.rotation(axis, angle * t) @ direction
        v = np.cross(axis, u)
        r = radius * (1 + (ratio - 1) * t)
        point = origin + r * u + height * t * axis
        x = occ.unit(r * u - dr * v)
        y = occ.unit(dr * u + r * v + dz * axis)
        return point, np.column_stack((x, y, np.cross(x, y)))

    # The input section is fixed where the path first crosses its plane.
    # If the crossing lies outside the path, use the start frame.
    target = occ.unit(np.cross(normal(profile), axis))
    if target @ (centre(profile) - origin) < 0:
        target = -target
    turn = math.atan2(axis @ np.cross(direction, target), direction @ target)
    crossing = turn / theta
    base, initial = frame(crossing if 0 < crossing <= 1 else 0)
    positions = []
    for t in parameters:
        point, current = frame(t)
        rotation = current @ initial.T
        positions.append((rotation, point - rotation @ base))
    return positions
