"""CST primitive, profile and picked-face construction in global millimetres."""

import math

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCP.gp import gp_Ax2, gp_Dir, gp_Elips

from gprMax.cad import occ
from gprMax.cad.profiles import disk

from .axial import Block
from .geometry import AXES
from .profiles import point_list
from .sweeps import sweep, varied
from .topology import (
    Body,
    _at_centres,
    capped,
    centre,
    faceted_cylinder,
    faceted_tube,
    normal,
    plane_u,
    polygonal_extrusion,
)


def _circular_sheet(face, u):
    # The active face is the upper cap. Unlike a through bore in a
    # cylinder, a planar ring numbers its inner circumference first.
    edges = sorted(occ.parts(face, "Edge"), key=lambda item: occ.properties(item)[0])
    vertices = {i: next(occ.parts(edge, "Vertex")) for i, edge in enumerate(edges, 1)}
    return Body(
        face, {3: face}, dict(enumerate(edges, 1)), vertices, align_u={3: u}, edge_faces=dict.fromkeys(vertices, 3)
    )


def _sphere(shape, axis, w):
    """Assign the surviving caps, circular seams and spherical face."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    caps = []
    for face in occ.parts(shape, "Face"):
        if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane:
            caps.append(face)
        else:
            side = face
    # CST traverses the top clip first about Z and the bottom first
    # about X and Y. Both rim centres align to the spherical side.
    caps.sort(key=lambda face: normal(face) @ w, reverse=axis == 2)
    body = Body(shape, {len(caps) + 1: side}, align_u={len(caps) + 1: np.eye(3)[0]})
    transverse = np.cross(w, np.eye(3)[1 if axis == 0 else 0])
    for i, face in enumerate(caps, 1):
        body.faces[i] = face
        edge = next(occ.parts(face, "Edge"))
        body.edges[i] = edge
        body.vertices[i] = next(occ.parts(edge, "Vertex"))
        r = occ.properties(edge)[0] / (2 * np.pi)
        start = centre(edge) - np.sign(normal(face) @ w) * r * transverse
        body.rims[i] = (i, start)
        body.edge_faces[i] = len(caps) + 1
    return body


def _sheet(p):
    lo, hi = np.array([p.limits(axis) for axis in AXES]).T
    axes = np.flatnonzero(hi > lo)
    if len(axes) != 2:
        raise ValueError("Zero-thickness brick must span a plane")
    # CST orients the retained face along the positive collapsed axis.
    # GetFaceIdFromPoint reports 4 on YZ, 3 on ZX, and 1 on XY.
    axis = int(np.argmin(hi - lo))
    delta = np.eye(3)[(axis + 1) % 3] * (hi - lo)
    points = np.array([lo, lo + delta, hi, hi - delta])
    if axis == 2:
        points = np.roll(points, -1, axis=0)
    face = occ.face(occ.polygon(points))
    mids = (points + np.roll(points, -1, axis=0)) / 2
    vertices = _at_centres(face, "Vertex", points)
    if axis == 2:
        # A parameter change can collapse a brick to a sheet while retaining
        # references to the original bottom vertices in saved history.
        vertices.update({5: vertices[2], 6: vertices[1], 7: vertices[4], 8: vertices[3]})
    number = (4, 3, 1)[axis]
    x, _, z = np.eye(3)
    return Body(
        face,
        {number: face},
        _at_centres(face, "Edge", mids),
        vertices,
        {number: (1, 2, 3, 4)},
        {number: (-z, z, x)[axis]},
        sheet=Block(lo, np.eye(3), hi - lo),
    )


def _elliptical(p, axis, origin, height, segments):
    """ECylinder is a profile extrusion with the caps inserted after side one.

    CST orders the two transverse coordinates alphabetically. In the XZ
    plane this places the first rim at the lower Y limit and the base at
    the upper one. The seam of a smooth ellipse follows its major radius.
    """
    u, v = np.delete(np.eye(3), axis, axis=0)
    w = np.cross(u, v)
    if axis == 1:
        origin = origin - w * height
    radii = np.array([p.length(a + "radius") for a in AXES])
    rx, ry = radii @ u, radii @ v
    if min(rx, ry) <= occ.TOL:
        raise ValueError("An elliptical cylinder needs two positive transverse radii")
    if not segments:
        frame = gp_Ax2(occ.point(origin), gp_Dir(*w), gp_Dir(*(v if ry > rx else u)))
        ellipse = gp_Elips(frame, max(rx, ry), min(rx, ry))
        face = occ.face(occ.wire([BRepBuilderAPI_MakeEdge(ellipse).Edge()]))
        body = _extrude(face, w, height, 0, 0, cap_u=u)
        if not height:
            body.faces = {2: face}
            body.align_u = {2: u}
        else:
            body.edge_faces = {1: 1, 2: 1}
        body.vertices = {i: next(occ.parts(edge, "Vertex")) for i, edge in body.edges.items()}
        return body
    angles = np.arange(segments)[:, None] * (2 * np.pi / segments)
    points = origin + rx * u * np.cos(angles) + ry * v * np.sin(angles)
    face = occ.face(occ.polygon(points))
    if not height:
        mids = (points + np.roll(points, -1, axis=0)) / 2
        return Body(
            face,
            {2: face},
            _at_centres(face, "Edge", mids),
            _at_centres(face, "Vertex", points),
            {2: tuple(range(1, segments + 1))},
            {2: u},
        )
    body = _extrude(face, w, height, 0, 0, points, u)
    order = [1, segments + 1, segments + 2, *range(2, segments + 1)]

    def remap(table):
        return {i: table[j] for i, j in enumerate(order, 1) if j in table}

    body.faces = remap(body.faces)
    body.loops = remap(body.loops)
    body.align_u = remap(body.align_u)
    return body


def primitive_body(name, p):
    if name == "brick":
        return _sheet(p)
    axis = AXES.index(p.text("axis", "z").lower())
    w, u, v = np.roll(np.eye(3), -axis, axis=0)
    if name in ("cone", "cylinder") and axis == 0:
        # CST starts the faceted ring on +Z for both X and Y cylinders.
        u, v = v, -u
    elif name == "torus":
        # The seam is visible on odd polygons.
        u = -np.eye(3)[2] if axis == 0 else np.eye(3)[0]
        v = np.cross(w, u)
    origin = np.array([p.length(a + "center") for a in AXES])
    segments = p.integer("segments")
    if segments and not 3 <= segments <= 4096:
        raise ValueError("Invalid CST segment count")
    if name in ("sphere", "ellipsoid", "torus"):
        if "center" in p.fields:
            origin = p.position("center")
        frame = gp_Ax2(occ.point(origin), gp_Dir(*w), gp_Dir(*u))
        if name == "ellipsoid":
            radii = np.array([p.length(a + "radius") for a in AXES])
            if min(radii) <= 0:
                raise ValueError("Expected positive ellipsoid radii")
            shape = BRepPrimAPI_MakeSphere(1.0).Shape()
            return Body(occ.transform(shape, np.diag(radii), origin))
        if name == "torus":
            outer, inner = p.length("outerradius"), p.length("innerradius")
            if not 0 < inner < outer:
                raise ValueError("A CST torus needs positive outer and smaller inner radii")
            major, minor = (outer + inner) / 2, (outer - inner) / 2
            if segments:
                if segments > 256:
                    raise ValueError("Excessive torus facet count")
                sides = max(3, int(segments * minor / major))
                angles = 2 * np.pi * np.arange(sides) / sides
                rings = []
                for t in np.arange(segments) * 2 * np.pi / segments:
                    radial = u * np.cos(t) + v * np.sin(t)
                    rings.append(
                        [origin + radial * (major + minor * np.cos(a)) + w * minor * np.sin(a) for a in angles]
                    )
                return Body(occ.sew_rings(rings + rings[:1], closed=True))
            shape = BRepPrimAPI_MakeTorus(frame, major, minor).Shape()
            return Body(shape, {1: next(occ.parts(shape, "Face"))})
        radius = p.length("centerradius")
        top, bottom = p.length("topradius"), p.length("bottomradius")
        if radius <= 0 or min(top, bottom) < 0 or max(top, bottom) > radius:
            raise ValueError("Invalid truncated sphere radii")
        a, b = -math.acos(bottom / radius), math.acos(top / radius)
        if segments:
            if segments > 256:
                raise ValueError("Excessive sphere facet count")
            rim = np.array([u * np.cos(t) + v * np.sin(t) for t in np.arange(segments) * 2 * np.pi / segments])
            rings = [
                origin + radius * (rim * np.cos(t) + w * np.sin(t)) for t in np.linspace(a, b, (segments + 1) // 2 + 1)
            ]
            return Body(occ.sew_rings(rings))
        return _sphere(BRepPrimAPI_MakeSphere(frame, radius, a, b).Shape(), axis, w)
    lo, hi = p.limits(AXES[axis])
    origin[axis] = lo
    height = hi - lo
    if name == "ecylinder":
        return _elliptical(p, axis, origin, height, segments)
    frame = gp_Ax2(occ.point(origin), gp_Dir(*w), gp_Dir(*u))
    radial = None
    if segments:
        angles = np.arange(segments)[:, None] * (2 * np.pi / segments)
        radial = u * np.cos(angles) + v * np.sin(angles)
    if name == "cone":
        r1, r2 = p.length("bottomradius"), p.length("topradius")
        if r1 != r2:
            if min(r1, r2) < 0 or height <= 0:
                raise ValueError("Invalid cone height or radii")
            if segments:
                rings = [origin + r1 * radial, origin + height * w + r2 * radial]
                shape = occ.sew_rings(rings)
                return faceted_cylinder(shape, origin, origin + height * w, radial, r1, r2)
            else:
                shape = BRepPrimAPI_MakeCone(frame, r1, r2, height).Shape()
            return capped(shape, origin, origin + height * w, u)
        outer, inner = r1, 0
    else:
        outer, inner = p.length("outerradius"), p.length("innerradius")
    if not 0 <= inner < outer:
        raise ValueError("Expected positive radius and smaller nonnegative inner radius")
    if not segments and not inner and height > 0:
        return capped(BRepPrimAPI_MakeCylinder(frame, outer, height).Shape(), origin, origin + height * w, u)
    face = disk(origin, u, v, outer, inner, radial=radial)
    if not height:
        if not segments:
            return _circular_sheet(face, u)
        return Body(face, {1: face}, align_u={1: u})
    shape = occ.extrude(face, height * w)
    if segments and inner:
        return faceted_tube(shape, origin, origin + height * w, radial, outer, inner)
    if segments:
        return faceted_cylinder(shape, origin, origin + height * w, radial, outer, outer)
    return capped(shape, origin, origin + height * w, u)


def _profile(p, frame, rotate=False):
    a, b = ("rvector", "zvector") if rotate else ("uvector", "vvector")
    axis = frame.axes @ occ.unit(p.vector(a, (1, 0, 0)))
    side = frame.axes @ occ.unit(p.vector(b, (0, 0, 1) if rotate else (0, 1, 0)))
    if abs(axis @ side) > 1e-8:
        raise ValueError("Profile axes must be orthogonal")
    origin = frame.point(p.position("origin", (0, 0, 0)))
    basis = np.vstack((axis, side))
    sketch = point_list(p)
    if np.linalg.norm(sketch[-1] - sketch[0]) <= occ.TOL:
        sketch = sketch[:-1]
    if p.flag("setsimplifyactive"):
        from .simplification import simplify

        wire, points = simplify(sketch, origin, basis, p)
    else:
        points = origin + sketch @ basis
        wire = occ.polygon(points)
    if rotate:
        return occ.face(wire), points, origin, side
    # In Pointlist mode the two vectors position the sketch. The sign of
    # CST's positive height is chosen on the local plane, before applying
    # the active WCS. Zero components count as negative for this parity
    # test. In particular, either winding on an axial plane extrudes along
    # the positive axis. ExtrudeCurve instead follows the path's winding.
    direction = np.cross(axis, side)
    local = frame.axes.T @ direction
    sign = np.prod(np.where(local > 1e-12, 1, -1))
    return occ.face(wire), points, origin, sign * direction


def _extrude(profile, axis, height, taper, twist, points=None, cap_u=None):
    def axes(indices):
        return dict.fromkeys(indices, cap_u) if cap_u is not None else {}

    if not height:
        if twist or taper:
            raise ValueError("Cannot taper or twist a zero-height extrusion")
        rims = list(occ.parts(profile, "Edge"))
        return Body(profile, {1: profile}, {1: rims[0]} if len(rims) == 1 else {}, align_u=axes([1]))
    if twist or taper:
        return Body(varied(profile, axis, height, taper, twist * np.sign(height)))
    shape = occ.extrude(profile, axis * height)
    if points is None:
        count = sum(1 for _ in occ.parts(profile, "Edge"))
        centres = [centre(profile) + height * axis, centre(profile)]
        caps = _at_centres(shape, "Face", centres)
        if count == 1 and len(caps) == 2:
            # A closed, single-edge curve has one side and two rim edges.
            # The internal seam on an OCC cylinder has no CST edge ID.
            sides = [f for f in occ.parts(shape, "Face") if not any(f.IsSame(c) for c in caps.values())]
            if len(sides) == 1:
                rims = {i: next(occ.parts(c, "Edge")) for i, c in caps.items()}
                return Body(shape, {1: sides[0], 2: caps[1], 3: caps[2]}, rims, align_u=axes([2, 3]))
        faces = {count + i: f for i, f in caps.items()}
        return Body(shape, faces, align_u=axes(faces))
    return polygonal_extrusion(shape, points, height * axis, cap_u)


def _extrusion_face(model, source, index, result, p):
    """Recover a missing pick only for a uniquely matching straight extrusion."""
    history = model.history
    if index in source.profiles:
        return source.profile(index)
    if (index not in source.faces and result in history.saved_bodies
            and not p.flag("usepicksforheight") and not p.scalar("twist") and not p.scalar("taper")):
        target = np.asarray(history.saved_bodies[result]) * history.scale
        tol = 10 * occ.TOL + 2 * np.finfo(np.float32).eps * np.max(np.abs(target))
        candidates = []
        for face in occ.parts(source.shape, "Face"):
            try:
                delta = p.length("height") * normal(face)
            except ValueError:
                continue
            bounds = occ.bounds(face) + np.array([np.minimum(delta, 0), np.maximum(delta, 0)])
            if np.allclose(bounds, target, atol=tol, rtol=0):
                candidates.append(face)
        if len(candidates) == 1:
            source.faces[index] = candidates[0]
    return source.find("Face", index)


def multiple_extrusions(model, key, p):
    """CST creates one independently named extrusion per selected face."""
    from .transforms import free_name

    count = p.integer("numberofpickedfaces", len(model.history.faces))
    if not 1 <= count <= len(model.history.faces):
        raise ValueError("Expected the declared number of picked faces")
    selection = model.history.faces[-count:]
    height = p.length("height")
    for i, (name, index) in enumerate(selection):
        source = model.body(name)
        result = free_name(key, model.history.solids) if i else key
        profile = _extrusion_face(model, source, index, result, p)
        axis = normal(profile) if height or p.flag("usepicksforheight") else None
        if p.flag("usepicksforheight") and (not i or not p.flag("pickheightdeterminedbyfirstface", True)):
            height = (model.history.points[-1] - centre(profile)) @ axis
        body = _extrude(
            profile,
            axis,
            height,
            p.scalar("taper"),
            p.scalar("twist"),
            source.contour(index),
            source.align_u.get(index),
        )
        model.put(result, p.text("material", p.text("layer", "Vacuum")), body)
    if p.flag("deletebasefacesolid"):
        for key in dict(selection):
            model.history.delete(key)
    if p.flag("clearpickedface"):
        model.history.clear()


def construct(model, name, p):
    """Resolve picks while their source bodies still exist."""
    if name == "analyticalface":
        from .profiles import analytical_face

        face = analytical_face(p, model.frame, model.history.project.parameters)
        return Body(face, {1: face})
    if name == "tracefromcurve":
        from .traces import trace

        curve = model.curves.take(p.text("curve"))
        # The assembled path inherits the sense of its first curve item.
        axis = model.frame.axes[:, 2] * (-1 if curve.start_reversed else 1)
        return _extrude(trace(curve, axis, p), axis, p.length("thickness"), 0, 0)
    if name in ("covercurve", "extrudecurve", "planar"):
        curve = model.curves.take(p.text("curve"))
        # Rebuild ordered straight segments so that the normal follows
        # the loop, even if the first source coedge was reversed in OCC.
        if np.linalg.norm(np.subtract(*curve.ends())) > occ.TOL:
            raise ValueError("A planar face needs a closed profile")
        points = curve.polygon_points()
        profile = occ.face(occ.polygon(points) if points is not None else curve.wire())
        axis = normal(profile)
        return _extrude(
            profile, axis, p.length("thickness"), p.scalar("taperangle"), p.scalar("twistangle"), points, plane_u(axis)
        )
    if name in ("sweepcurve", "sweep"):
        return sweep(model, p)
    if name == "loftcurves":
        names = [args[0] for key, args in p.calls if key == "addcurve"]
        path = p.text("path")
        wires = [model.curves.take(key, exclude=[*names, path]).wire() for key in names]
        if path:
            from .lofts import guided

            return Body(guided(wires, model.curves.take(path), p.flag("solid")))
        return Body(occ.loft(wires, solid=p.flag("solid"), align=p.flag("minimizetwist")))
    if name == "loft":
        from .lofts import picked

        result = picked(model.selected_faces(), p.scalar("tangency"))
        model.history.clear()
        return Body(result)
    if name not in ("rotate", "extrude", "rotatecurve"):
        raise ValueError(f"Unsupported CST construction {name}")
    rotate = name != "extrude"
    mode = p.text("mode", "pointlist").lower()
    height = p.length("height")
    points = None
    cap_u = None
    parent_centre = None
    if name == "rotatecurve":
        profile = occ.face(model.curves.take(p.text("curve")).wire())
        axis = model.frame.axes @ occ.unit(p.vector("zvector", (0, 0, 1)))
        origin = model.frame.point(p.position("origin", (0, 0, 0)))
    elif mode == "pointlist":
        profile, points, origin, axis = _profile(p, model.frame, rotate)
        if not rotate:
            cap_u = model.frame.axes @ plane_u(model.frame.axes.T @ axis)
    elif mode == "picks":
        selection = model.history.faces[-1:]
        if not selection:
            raise ValueError("CST construction needs a picked face")
        key, index = selection[0]
        source = model.body(key)
        result = (p.text("component", p.text("layer")) or "default") + ":" + p.text("name")
        profile = source.profile(index) if rotate else _extrusion_face(model, source, index, result, p)
        points = source.contour(index)
        cap_u = source.align_u.get(index)
        origin = centre(profile)
        # Copying a face as a sheet also works for a curved wall, which
        # has no single extrusion direction.
        if not rotate and not height and not p.flag("usepicksforheight"):
            if p.flag("deletebasefacesolid"):
                model.history.delete(key)
            if p.flag("clearpickedface"):
                model.history.clear()
            return _extrude(profile, None, 0, p.scalar("taper"), p.scalar("twist"), points, cap_u)
        axis = normal(profile)
        if rotate:
            parent_centre = occ.bounds(model.body(key).shape).mean(axis=0)
            a, b = model.history.edges[-1].points
            # The picked axis is projected into the plane of the profile.
            origin = a - axis * ((a - origin) @ axis)
            axis = occ.unit(b - a - axis * ((b - a) @ axis))
        if p.flag("usepicksforheight"):
            height = (model.history.points[-1] - origin) @ axis
        if p.flag("deletebasefacesolid"):
            for key in dict(selection):
                model.history.delete(key)
        if p.flag("clearpickedface"):
            model.history.clear()
    else:
        raise ValueError(f"Unsupported CST profile mode {mode!r}")
    if rotate:
        from .rotations import revolve

        return Body(revolve(profile, origin, axis, p, height=height, parent_centre=parent_centre))
    return _extrude(profile, axis, height, p.scalar("taper"), p.scalar("twist"), points, cap_u)
