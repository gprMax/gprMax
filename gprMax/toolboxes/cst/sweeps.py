"""CST taper, twist, and transport of planar sections along a guide curve."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_RightCorner
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset, BRepOffsetAPI_MakePipeShell
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Intersection, GeomAbs_Line
from OCP.gp import gp_Ax2, gp_Dir

from gprMax.cad import occ

from .sweep_frames import at_crossing, crossings, extend, frames, oriented_curve
from .topology import Body, _at_centres, centre, endpoints, normal


def _single_loop(face):
    loops = list(occ.parts(face, "Wire"))
    if len(loops) != 1:
        raise ValueError("This CST sweep needs one profile loop")
    return loops[0]


def _offsets(face, loop, distance, base=0.0):
    """Intersect the translated supporting lines of adjacent polygon sides."""
    points = []
    explorer = BRepTools_WireExplorer(loop)
    while explorer.More():
        if BRepAdaptor_Curve(explorer.Current()).GetType() != GeomAbs_Line:
            raise ValueError("Taper requires a polygon or a circle")
        points.append(centre(explorer.CurrentVertex()))
        explorer.Next()
    points = np.array(points)
    tangent = np.roll(points, -1, axis=0) - points
    out = np.cross(tangent, normal(face))
    out /= np.linalg.norm(out, axis=1)[:, None]
    prior = np.roll(out, 1, axis=0)
    denom = 1 + np.sum(out * prior, axis=1)
    if min(denom) < 1e-12:
        raise ValueError("Degenerate CST taper corner")
    offsets = distance * (out + prior) / denom[:, None]
    for t in (-base, 1 - base):
        sides = tangent + t * (np.roll(offsets, -1, axis=0) - offsets)
        if np.any(np.sum(sides * tangent, axis=1) <= 0):
            raise ValueError("CST taper collapses a profile edge")
    return points - base * offsets, offsets


def _curved_sections(face, loop, distance, ticks):
    """Offset curves along their normals and align the seams before twisting."""
    wires = [loop]
    for t in ticks[1:]:
        builder = BRepOffsetAPI_MakeOffset(face, GeomAbs_Intersection)
        builder.Perform(distance * t)
        if not builder.IsDone():
            raise ValueError("CST taper could not offset the profile")
        wire = _single_loop(builder.Shape())
        occ.face(wire)  # Reject open or self-intersecting offsets before lofting.
        wires.append(wire)
    # For example, a single ellipse becomes four offset curves. Split
    # the original at the corresponding parameters to keep sides aligned.
    return occ.compatible_wires(wires, rotate=False)


def varied(face, axis, height, taper, twist, *, pivot=None):
    """Taper perpendicular to each edge and twist all loops about a common axis."""
    if abs(taper) >= 90 or abs(twist) > 3600:
        raise ValueError("Invalid taper or twist angle")
    distance = math.tan(math.radians(taper)) * abs(height)
    centre_point = centre(face)
    if pivot is None:
        pivot = centre_point
    loops = list(occ.parts(face, "Wire"))
    if len(loops) > 1:
        outer = occ.BRepTools.OuterWire_s(occ.cast(face, "Face"))
        stock = varied(occ.face(outer), axis, height, taper, twist, pivot=pivot)
        # A positive taper widens the stock and narrows its holes. Even
        # eccentric holes rotate about the centre of the complete face.
        tools = [
            varied(occ.face(wire), axis, height, -taper, twist, pivot=pivot) for wire in loops if not wire.IsSame(outer)
        ]
        return occ.check(occ.boolean("subtract", stock, tools).Shape(), "tapered or twisted face", (3,))
    loop = _single_loop(face)
    edges = [BRepAdaptor_Curve(e) for e in occ.parts(loop, "Edge")]
    ticks = np.linspace(0, 1, max(2, math.ceil(abs(twist) / 5) + 1))
    circular = len(edges) == 1 and edges[0].GetType() == GeomAbs_Circle
    polygonal = all(e.GetType() == GeomAbs_Line for e in edges)
    if circular:
        radius = edges[0].Circle().Radius()
        if radius + distance < 0:
            raise ValueError("CST taper exceeds the radius of the circle")
        if not twist or np.linalg.norm(pivot - centre_point) <= occ.TOL:
            if not taper:
                return occ.extrude(face, axis * height)
            frame = gp_Ax2(occ.point(centre_point), gp_Dir(*(axis * np.sign(height))))
            return BRepPrimAPI_MakeCone(frame, radius, radius + distance, abs(height)).Shape()
    elif taper and polygonal:
        points, offsets = _offsets(face, loop, distance)
    elif taper:
        wires = _curved_sections(face, loop, distance, ticks)
    sections = []
    for i, t in enumerate(ticks):
        matrix = occ.rotation(axis, t * twist)
        offset = pivot + axis * height * t - matrix @ pivot
        if taper and polygonal:
            section = occ.polygon((points + t * offsets) @ matrix.T + offset)
        else:
            if circular:
                scale = 1 + t * distance / radius
                offset += (1 - scale) * (matrix @ centre_point)
                matrix *= scale
            wire = wires[i] if taper and not circular else loop
            section = occ.cast(occ.transform(wire, matrix, offset), "Wire")
        sections.append(section)
    return occ.loft(sections, ruled=not twist, align=False)


def _align(face, tangent):
    """Rotate about the section centre without losing the position along the path."""
    axis = normal(face)
    if tangent @ axis < 0:
        axis = -axis
    rotation_axis = np.cross(axis, tangent)
    sine = np.linalg.norm(rotation_axis)
    if sine <= 1e-12:
        return face
    pivot = centre(face)
    matrix = occ.rotation(rotation_axis, math.degrees(math.atan2(sine, tangent @ axis)))
    return occ.cast(occ.transform(face, matrix, pivot - matrix @ pivot), "Face")


def _place(profile, edges, start, tangent, project):
    """Find the station where the original section fixes the taper and twist."""
    axis = normal(profile)
    delta = (centre(profile) - start) @ axis
    hit = None if abs(delta) <= occ.TOL else next(crossings(edges, profile), None)
    if project:
        # CST projects about the sketch centre. This can move the intersection.
        aligned = _align(profile, hit.tangent if hit else tangent)
        if aligned is not profile:
            profile = aligned
            axis = normal(profile)
            delta = (centre(profile) - start) @ axis
            hit = None if abs(delta) <= occ.TOL else next(crossings(edges, profile), None)
    if hit is None and abs(delta) > occ.TOL:
        # A sketch beyond the guide is brought to the start along its own normal.
        profile = occ.cast(occ.transform(profile, np.eye(3), -delta * axis), "Face")
    return profile, hit


def _trim(shape, point, direction, keep):
    """Cut on a plane, retaining the side that contains keep."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace
    from OCP.gp import gp_Pln

    plane = gp_Pln(occ.point(point), gp_Dir(*direction))
    cap = BRepBuilderAPI_MakeFace(plane).Face()
    half_space = BRepPrimAPI_MakeHalfSpace(cap, occ.point(keep)).Solid()
    return occ.boolean("intersect", shape, [half_space]).Shape()


def _oblique(face, start, end, tangent):
    """An unprojected sweep keeps the original base but ends normal to the path."""
    span = np.linalg.norm(np.diff(occ.bounds(face), axis=0))
    length = np.linalg.norm(end - centre(face)) + span
    prism = occ.extrude(face, length * tangent)
    return _trim(prism, end, tangent, start)


def _merge_straight(edges):
    """A collinear intermediate point has no mitre plane of its own."""
    result = []
    for edge in edges:
        if result and all(BRepAdaptor_Curve(e).GetType() == GeomAbs_Line for e in (result[-1], edge)):
            a, b = endpoints(result[-1])
            c, d = endpoints(edge)
            if np.linalg.norm(b - c) <= occ.TOL and np.linalg.norm(d - a) > occ.TOL:
                axis = occ.unit(d - a)
                if (b - a) @ (d - c) > 0 and np.linalg.norm(np.cross(axis, b - a)) < occ.TOL:
                    result[-1] = occ.line(a, d)
                    continue
        result.append(edge)
    return result


def _corner_sweep(profile, path):
    """At C0 joins, extend and intersect adjoining sweep pieces at the mitre."""
    builder = BRepOffsetAPI_MakePipeShell(path)
    # The default sweep fit can be coarser than CST's surface mesh nodes
    # on a small bond. Keep both the rim and the side at model precision.
    builder.SetTolerance(occ.TOL, occ.TOL, occ.TOL)
    builder.SetMaxDegree(14)
    builder.SetMaxSegments(128)
    builder.SetTransitionMode(BRepBuilderAPI_RightCorner)
    builder.Add(_single_loop(profile))
    builder.Build()
    if not builder.IsDone() or not builder.MakeSolid():
        raise ValueError("Could not join the segments of the CST sweep")
    return occ.built(builder, "segmented sweep")


def _tapered_corners(profile, edges, taper):
    """Intersect the tapered supporting planes at each path bisector."""
    rim = list(occ.parts(profile, "Edge"))
    if len(rim) == 1:
        curve = BRepAdaptor_Curve(rim[0])
        if curve.GetType() == GeomAbs_Circle:
            return _conical_corners(profile, edges, taper, curve.Circle().Radius())
    points, _ = _offsets(profile, _single_loop(profile), 0)
    segments = np.array([endpoints(edge) for edge in edges])
    directions = [occ.unit(b - a) for a, b in segments]
    orientation = np.sign(normal(profile) @ directions[0])
    rings = [points]
    slope = math.tan(math.radians(taper))
    for i, axis in enumerate(directions):
        bisector = axis if i + 1 == len(edges) else occ.unit(axis + directions[i + 1])
        sides = np.roll(points, -1, axis=0) - points
        outward = np.array([occ.unit(np.cross(side, axis)) for side in sides]) * orientation
        # At a bend the starting section is oblique. The tapered plane
        # passes through its edge and slopes relative to the new tangent.
        directions_in_plane = sides / np.linalg.norm(sides, axis=1)[:, None]
        along = np.array([occ.unit(axis - s * (s @ axis)) for s in directions_in_plane])
        cosines = along @ axis
        planes = outward - (slope / cosines)[:, None] * along
        rays = np.cross(np.roll(planes, 1, axis=0), planes)
        denom = rays @ bisector
        if np.any(np.abs(denom) < 1e-12):
            raise ValueError("Degenerate tapered sweep corner")
        distance = ((segments[i, 1] - points) @ bisector) / denom
        delta = distance[:, None] * rays
        if np.any(delta @ axis <= 0):
            raise ValueError("CST taper extends past a sweep corner")
        points = points + delta
        rings.append(points)
    return occ.sew_rings(rings)


def _bend(a, b):
    axis = np.cross(a, b)
    angle = math.atan2(np.linalg.norm(axis), a @ b)
    if math.pi - angle < 1e-9:
        raise ValueError("A sweep cannot double back at a corner")
    return occ.rotation(axis, math.degrees(angle)), math.tan(angle / 2)


def _conical_corners(profile, edges, taper, radius):
    """Match the elliptical bisector sections of consecutive cones."""
    segments = np.array([endpoints(edge) for edge in edges])
    axes = np.array([occ.unit(b - a) for a, b in segments])
    shift = centre(profile) - segments[0, 0]
    if abs(normal(profile) @ axes[0]) < 1 - 1e-10:
        raise ValueError("Tapering an oblique circle needs profile projection")
    slope = math.tan(math.radians(taper))
    before = 0.0
    result = None
    for i, ((a, b), axis) in enumerate(zip(segments, axes)):
        length = np.linalg.norm(b - a)
        end_radius = radius + length * slope
        after = 0.0
        if i + 1 < len(edges):
            other = axes[i + 1]
            rotation, m = _bend(axis, other)
            side = occ.unit(other - axis * (other @ axis))
            k = m * slope
            if abs(k) >= 1:
                raise ValueError("Tapered cone does not close at the sweep corner")
            d = shift @ side
            after = (abs(d) + end_radius) * m / (1 - abs(k)) + 10 * occ.TOL
        frame = gp_Ax2(occ.point(a + shift - before * axis), gp_Dir(*axis))
        r0, r1 = radius - before * slope, end_radius + after * slope
        if min(r0, r1) <= occ.TOL:
            raise ValueError("CST taper collapses the swept circle")
        piece = BRepPrimAPI_MakeCone(frame, r0, r1, length + before + after).Shape()
        if i:
            piece = _trim(piece, a, axes[i - 1] + axis, b)
        if i + 1 < len(edges):
            piece = _trim(piece, b, axis + other, a)
            # In the bisector plane the radii vary with opposite slopes
            # +/- k along the bend. Match the linear and constant terms
            # of the two conic equations to obtain the next radius and
            # offset. Keeping the old axis would leave a step in the rim.
            radius = (end_radius * (1 + k * k) - 2 * k * d) / (1 - k * k)
            shift = rotation @ (shift - k * (radius + end_radius) * side)
            before = after
        result = piece if result is None else occ.boolean("add", result, [piece]).Shape()
    return occ.check(result, "tapered circular sweep", (3,))


def _twisted_corners(profile, edges, twist):
    """Twist straight runs before clipping their ends to the mitre planes."""
    segments = np.array([endpoints(edge) for edge in edges])
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    directions = (segments[:, 1] - segments[:, 0]) / lengths[:, None]
    start = segments[0, 0]
    if abs(normal(profile) @ directions[0]) < 1 - 1e-10:
        raise ValueError("Twisting an oblique sweep needs profile projection")
    rim = [BRepAdaptor_Curve(e) for e in occ.parts(profile, "Edge")]
    if len(rim) == 1 and rim[0].GetType() == GeomAbs_Circle and np.linalg.norm(centre(profile) - start) <= occ.TOL:
        return _corner_sweep(profile, occ.wire(edges))
    if not all(edge.GetType() == GeomAbs_Line for edge in rim):
        raise ValueError("Twisted corners need a polygonal or centred circular profile")
    radius = max(np.linalg.norm(centre(v) - start) for v in occ.parts(profile, "Vertex"))
    margins = np.zeros(len(edges) + 1)
    turns = [np.eye(3)]
    for i, (a, b) in enumerate(zip(directions, directions[1:]), 1):
        turn, m = _bend(a, b)
        turns.append(turn)
        margins[i] = radius * m
    # The twist rate uses the specified path length. At each join CST
    # counts both extensions of the preceding bend. This correction is
    # local to the outgoing segment, so it does not add up down the path.
    rate = twist / lengths.sum()
    distance = 0.0
    basis = np.eye(3)
    result = None
    padding = max(10 * occ.TOL, 0.02 * radius)
    for i, ((a, b), axis) in enumerate(zip(segments, directions)):
        basis = turns[i] @ basis
        length = lengths[i] + margins[i] + margins[i + 1]
        # Put the temporary caps clear of the clipping planes even if a
        # farthest vertex happens to line up with a bisector.
        pre = padding if i else 0.0
        post = padding if i + 1 < len(edges) else 0.0
        pivot = a - (margins[i] + pre) * axis
        rotation = occ.rotation(axis, rate * (distance + margins[i] - pre)) @ basis
        section = occ.transform(profile, rotation, pivot - rotation @ start)
        span = length + pre + post
        piece = varied(section, axis, span, 0, rate * span, pivot=pivot)
        if i:
            piece = _trim(piece, a, directions[i - 1] + axis, b)
        if i + 1 < len(edges):
            piece = _trim(piece, b, axis + directions[i + 1], a)
        result = piece if result is None else occ.boolean("add", result, [piece]).Shape()
        distance += lengths[i]
    return occ.check(result, "twisted sweep", (3,))


def _along_path(profile, start, taper, length, groups, base=0.0, inclined=None):
    """Apply the same taper law to arcs, splines and analytical paths."""
    loop = _single_loop(profile)
    edges = list(occ.parts(loop, "Edge"))
    circle = len(edges) == 1 and BRepAdaptor_Curve(edges[0]).GetType() == GeomAbs_Circle
    distance = length * math.tan(math.radians(taper))
    pivot = centre(profile)
    if taper:
        if circle:
            rim = BRepAdaptor_Curve(edges[0]).Circle()
            r = rim.Radius()
            if min(r - base * distance, r + (1 - base) * distance) <= occ.TOL:
                raise ValueError("CST taper collapses the swept circle")
        else:
            points, offsets = _offsets(profile, loop, distance, base)
    result = None
    for group in groups:
        sections = []
        for t, point, matrix in group:
            if inclined and circle:
                u = np.array(rim.XAxis().Direction().Coord())
                section = inclined.circle(pivot - start, r - base * distance, u, t * length, point, matrix)
            elif inclined:
                section = inclined.polygon(points - start, t * length, point, matrix)
            elif taper and not circle:
                section = occ.polygon(point + (points + t * offsets - start) @ matrix.T)
            else:
                scale = 1 + (t - base) * distance / r if taper else 1
                offset = point - matrix @ (start + (scale - 1) * pivot)
                section = occ.cast(occ.transform(loop, matrix * scale, offset), "Wire")
            sections.append(section)
        piece = occ.loft(sections, align=False)
        result = piece if result is None else occ.boolean("add", result, [piece]).Shape()
    return occ.check(result, "varying sweep", (3,))


def _arc_sections(profile, start, tangent, origin, axis, angle, radius, taper, twist):
    """Transport profiles around the circle, varying them by arc length."""
    rim = list(occ.parts(profile, "Edge"))
    circle = len(rim) == 1 and BRepAdaptor_Curve(rim[0]).GetType() == GeomAbs_Circle
    if circle and not taper and np.linalg.norm(centre(profile) - start) <= occ.TOL:
        return occ.revolve(profile, origin, axis, angle)
    length = radius * abs(math.radians(angle))
    group = []
    steps = max(8, math.ceil((abs(angle) + abs(twist)) / 5))
    for t in np.linspace(0, 1, steps + 1):
        transport = occ.rotation(axis, angle * t)
        matrix = transport @ occ.rotation(tangent, t * twist)
        pivot = origin + transport @ (start - origin)
        group.append((t, pivot, matrix))
    return _along_path(profile, start, taper, length, [group])


def _smooth(profile, start, tangent, edges, taper, twist, hit=None):
    length, groups = frames(edges, twist)
    base = 0.0
    if hit:
        base, matrix = at_crossing(groups, length, twist, tangent, hit)
        profile = occ.cast(occ.transform(profile, matrix.T, start - matrix.T @ hit.point), "Face")
    oblique = abs(normal(profile) @ tangent) < 1 - 1e-10
    end = groups[-1][-1][1]
    straight = abs(np.linalg.norm(end - start) - length) <= occ.TOL
    if straight and not taper and not twist:
        return Body(_oblique(profile, start, end, tangent) if oblique else occ.extrude(profile, end - start))
    inclined = None
    if oblique:
        if straight and taper:
            from .oblique import InclinedTaper

            inclined = InclinedTaper(normal(profile), tangent, math.tan(math.radians(taper)), twist / length)
        # End all side walls on a common plane perpendicular to the guide.
        lo, hi = occ.bounds(profile)
        span = np.linalg.norm(hi - lo) + np.linalg.norm(centre(profile) - start)
        span += abs(length * math.tan(math.radians(taper)))
        extra = 1.5 * span * np.linalg.norm(np.cross(normal(profile), tangent))
        end, axis = extend(groups[-1], edges[-1], length, twist, extra)
    result = _along_path(profile, start, taper, length, groups, base, inclined)
    if oblique:
        result = _trim(result, end, axis, end - axis)
    return Body(result)


def sweep(model, p):
    key, path = p.text("curve"), p.text("path")
    profile = occ.face(model.curves.take(key, exclude=(path,)).wire())
    trajectory = model.curves.take(path)
    start, end = trajectory.ends()
    edges = _merge_straight(trajectory.edges)
    edge = edges[0]
    curve, t, last = oriented_curve(edge)
    reverse = last < t
    tangent = occ.unit(curve.DN(t, 1).Coord()) * np.sign(last - t)
    profile, hit = _place(profile, edges, start, tangent, p.flag("projectprofiletopathadvanced"))
    taper, twist = p.scalar("taperangle"), p.scalar("twistangle")
    if abs(taper) >= 90 or abs(twist) > 3600:
        raise ValueError("Invalid sweep taper or twist angle")
    line = len(edges) == 1 and curve.GetType() == GeomAbs_Line
    oblique = abs(normal(profile) @ tangent) < 1 - 1e-10
    if hit or (oblique and (taper or twist or (not line and len(edges) == 1))):
        return _smooth(profile, start, tangent, edges, taper, twist, hit)
    if line:
        if taper or twist:
            return Body(varied(profile, tangent, np.linalg.norm(end - start), taper, twist, pivot=start))
        if oblique:
            return Body(_oblique(profile, start, end, tangent))
        return Body(occ.extrude(profile, end - start))
    if len(edges) > 1:
        if all(BRepAdaptor_Curve(e).GetType() == GeomAbs_Line for e in edges):
            if taper and not twist:
                return Body(_tapered_corners(profile, edges, taper))
            if twist and not taper:
                return Body(_twisted_corners(profile, edges, twist))
            if taper and twist:
                raise ValueError("Combined taper and twist at a sharp bend needs a final CST STEP export")
        if taper or twist:
            return _smooth(profile, start, tangent, edges, taper, twist)
        return Body(_corner_sweep(profile, occ.wire(edges)))
    if curve.GetType() == GeomAbs_Circle:
        circle = curve.Circle()
        origin = np.array(circle.Location().Coord())
        axis = np.array(circle.Axis().Direction().Coord())
        angle = math.degrees(curve.LastParameter() - curve.FirstParameter())
        if reverse:
            angle = -angle
        if taper or twist:
            return Body(_arc_sections(profile, start, tangent, origin, axis, angle, circle.Radius(), taper, twist))
        shape = occ.revolve(profile, origin, axis, angle)
        if abs(angle) >= 360 - 1e-10:
            return Body(shape)
        # Swept profiles have one side per edge followed by the two caps.
        n = len(list(occ.parts(profile, "Edge")))
        point = centre(profile)
        other = origin + occ.rotation(axis, angle) @ (point - origin)
        caps = _at_centres(shape, "Face", [point, other])
        return Body(shape, {n + i: face for i, face in caps.items()})
    if taper or twist:
        return _smooth(profile, start, tangent, edges, taper, twist)
    return Body(occ.sweep(profile, trajectory.wire()))
