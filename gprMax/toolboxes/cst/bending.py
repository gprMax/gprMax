"""Map CST layers onto a cylindrical surface in the active working coordinates."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane

from gprMax.cad import occ
from gprMax.cad.operations.bending import _skin, _surface, bend_layer

from .coordinates import Frame
from .topology import Body, centre, normal
from .wrapping import Wrap


def _cylinder(target):
    surface = BRepAdaptor_Surface(target)
    if (
        surface.GetType() != GeomAbs_Cylinder
        or surface.LastUParameter() - surface.FirstUParameter() < 2 * math.pi - 1e-9
    ):
        raise ValueError("CST Bend requires a complete cylindrical face. Import other targets via STEP.")
    cylinder = surface.Cylinder()
    v = np.array(cylinder.Axis().Direction().Coord())
    center = np.array(cylinder.Location().Coord())
    radius = cylinder.Radius()
    return center, v, radius


def _tangent(target, layers):
    """Recover a common tangent plane at the contact of a layer with its target."""
    center, v, radius = _cylinder(target)
    for layer in layers:
        distance = BRepExtrema_DistShapeShape(target, layer)
        if not distance.IsDone():
            raise ValueError("Could not measure CST bend contact")
        if distance.Value() > occ.TOL:
            continue
        for face in occ.parts(layer, "Face"):
            if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
                continue
            n = normal(face)
            offset = n @ (centre(face) - center)
            if abs(n @ v) > 1e-10 or abs(abs(offset) - radius) > occ.TOL:
                continue
            w = -np.sign(offset) * n
            axes = np.column_stack((np.cross(v, w), v, w))
            return Frame(center - radius * w, axes), radius
        raise ValueError("CST Bend needs a sheet or layer tangent to the selected cylinder")
    # CST leaves disconnected selections unchanged when no layer touches the target.
    return None


def target_face(model, p, keys=()):
    target = model.history.key(p.text("solid"))
    face_ids = p.text("faces").split(",")
    if target in keys or len(face_ids) != 1 or not face_ids[0].strip():
        raise ValueError("CST Bend requires one cylindrical face of a separate target")
    index = int(face_ids[0])
    model.recover(target, "Face", index)
    return target, model.body(target).find("Face", index)


def wrap_curve(model, p, face, item):
    """Wrap sketch edges in the tangent plane defined by the active WCS."""
    center, v, radius = _cylinder(face)
    n = model.frame.axes[:, 2]
    offset = n @ (model.frame.origin - center)
    if abs(n @ v) > 1e-10 or abs(abs(offset) - radius) > occ.TOL:
        raise ValueError("CST curve Wrap requires a WCS tangent to the selected cylinder")
    w = -np.sign(offset) * n
    frame = Frame(center - radius * w, np.column_stack((np.cross(v, w), v, w)))
    wrap = Wrap(model, p, face, frame)
    local = item.transformed(frame.axes.T, -frame.axes.T @ frame.origin)
    wrapped = wrap.curve(local, _surface(0.0, radius))
    return wrapped.transformed(frame.axes, frame.origin)


def _on_target(model, p, keys):
    _, face = target_face(model, p, keys)
    contact = _tangent(face, (model.body(key).shape for key in keys))
    if contact is None:
        if "wrap" in p.fields:
            raise ValueError("CST Wrap needs a tangent sheet or a final STEP assembly")
        return
    frame, radius = contact
    for key in keys:
        shape = occ.transform(model.body(key).shape, frame.axes.T, -frame.axes.T @ frame.origin)
        if "wrap" in p.fields:
            if occ.dimension(shape) != 2:
                raise ValueError("CST Wrap requires a sheet")
            if np.max(abs(occ.bounds(shape)[:, 2])) > 2 * occ.TOL:
                raise ValueError("CST sheet Wrap requires a plane tangent to the target")
            wrap = Wrap(model, p, face, frame)
            bent = occ.compound(_skin(f, 0.0, radius, wrap)[0] for f in occ.parts(shape, "Face"))
            model.update(key, Body(occ.transform(bent, frame.axes, frame.origin)))
            continue
        lo, hi = occ.bounds(shape)
        if hi[2] > 2 * occ.TOL:
            raise ValueError("A selected CST layer penetrates the target cylinder")
        # Flexible stackups stretch with the innermost surface. With this
        # option off each layer instead keeps its own inner arc length.
        offset = 0.0 if p.flag("flexbending", True) else hi[2]
        local = occ.transform(shape, np.eye(3), (0, 0, -offset)) if offset else shape
        bent = bend_layer(local, radius - offset, lo[0], hi[0])
        model.update(key, Body(occ.transform(bent, frame.axes, frame.point((0, 0, offset)))))


def bend(model, p):
    """Bend explicit layers on a cylinder or about the active local v axis."""
    keys = [model.history.key(value) for method, args in p.calls if method in ("shape", "sheet") for value in args]
    if not keys or len(set(keys)) != len(keys) or {"sheet", "shape"} <= p.fields.keys():
        raise ValueError("CST cylindrical bending requires distinct Shape names")
    if "bend" in p.fields or "wrap" in p.fields:
        return _on_target(model, p, keys)
    frame = model.frame
    layers = {key: occ.transform(model.body(key).shape, frame.axes.T, -frame.axes.T @ frame.origin) for key in keys}
    bounds = np.array([occ.bounds(shape) for shape in layers.values()])
    centered = p.flag("centralized")
    if not centered and np.max(bounds[:, 1, 0]) <= occ.TOL:
        return
    length = (
        p.length("ulength")
        if "ulength" in p.fields
        else (2 * np.max(abs(bounds[:, :, 0])) if centered else np.max(bounds[:, 1, 0]))
    )
    if length <= occ.TOL:
        raise ValueError("CST bending requires a positive u extent")
    # VLength is a limit for detecting connected arms on a one-sided
    # bend. A central bend wraps complete layers, even outside that strip.
    if "vlength" in p.fields:
        width = p.length("vlength")
        if width <= 0 or (
            not centered
            and np.any((bounds[:, 0, 1] < 0) & (bounds[:, 1, 1] > 0))
            and width < 2 * np.max(abs(bounds[:, :, 1])) - occ.TOL
        ):
            raise ValueError("Partial CST bending along v requires the final STEP assembly")
    angle, radius = p.scalar("angle"), p.length("radius")
    if (angle == 0) == (radius == 0) or radius < 0:
        raise ValueError("Specify either a nonzero bend angle or a positive bend radius")
    if angle:
        radius = length / math.radians(angle)
    if abs(length / radius) >= 2 * math.pi:
        raise ValueError("A full turn of the CST bend would overlap itself")
    u0 = -length / 2 if centered else 0.0
    for key, shape in layers.items():
        bent = bend_layer(shape, radius, u0, u0 + length)
        model.update(key, Body(occ.transform(bent, frame.axes, frame.origin)))
