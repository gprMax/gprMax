"""Modify selected surfaces in the CST working frame and update adjoining faces."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.gp import gp_Dir

from gprMax.cad import occ

from . import edge_picks, edited_picks
from .topology import Body, box, centre, normal


def _offset_box(block, offsets, remove_inverted=False):
    """Only the default CST mode permits a wall to cross its opposite wall."""
    from .coordinates import BRICK_FACES

    limits = np.array([np.zeros(3), block.size])
    for index, delta in offsets.items():
        axis, side = BRICK_FACES[index - 1]
        limits[side, axis] += delta if side else -delta
    sizes = limits[1] - limits[0]
    if remove_inverted and np.min(sizes) <= occ.TOL:
        raise ValueError("Removing inverted faces would leave no solid")
    if np.min(np.abs(sizes)) <= occ.TOL:
        raise ValueError("CST face movement collapsed a brick")
    basis = block.basis * np.sign(sizes)
    return box(np.zeros(3), np.abs(sizes)).transformed(basis, block.world(limits[0]))


def _offset_body(body, offsets, remove_inverted=False):
    """Retain CST identifiers on surviving surfaces after a CAD offset."""
    from gprMax.cad.operations.offset import offset_faces

    if body.block and not body.block.edits and all(1 <= index <= 6 for index in offsets):
        return _offset_box(body.block, offsets, remove_inverted)
    selected = [(body.find("Face", key), distance) for key, distance in offsets.items()]
    shape, builder, survivors = offset_faces(body.shape, selected, remove_inverted=remove_inverted)
    if builder is not None:
        from OCP.BRepOffset import BRepOffset_MakeOffset

        return body.modified(builder, face_offset=isinstance(builder, BRepOffset_MakeOffset))
    result = Body(shape)
    for old, new in survivors:
        for key, original in body.faces.items():
            if original.IsSame(old):
                result.faces[key] = new
                if key in body.align_u:
                    result.align_u[key] = body.align_u[key]
    return result


def _offset_tangent(body, index, amount):
    """A blend left in place creates a step where the faces used to be tangent."""
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid

    face = body.find("Face", index)
    layer = BRepOffsetAPI_MakeThickSolid()
    layer.MakeThickSolidBySimple(face, amount)
    tool = occ.check(occ.built(layer, "face offset"), "face offset layer", (3,))
    if occ.properties(tool)[0] < 0:
        tool = tool.Reversed()
    builder = occ.boolean("add" if amount > 0 else "subtract", body.shape, [tool])
    result = body.modified(builder)
    occ.check(result.shape, "CST tangent face offset", (3,))
    generated = list(layer.Generated(face))
    if len(generated) == 1:
        targets = list(builder.Modified(generated[0])) or generated
        if len(targets) == 1:
            for item in occ.parts(result.shape, "Face"):
                if item.IsSame(targets[0]):
                    result.faces[index] = item
                    if index in body.align_u:
                        result.align_u[index] = body.align_u[index]
                    break
    if index not in result.faces:
        raise ValueError("The moved face no longer has a unique boundary")
    return result


def _offset_feature(body, offsets, consider, remove_inverted=False):
    """CST can either leave tangent blends fixed or refit them after an edit."""
    from .coordinates import BRICK_EDGES, BRICK_LOOPS
    from .modifications import rounded

    feature = body.edge_feature
    if not feature or not feature.fillet:
        if (
            consider
            and not feature
            and any(BRepAdaptor_Surface(f).GetType() != GeomAbs_Plane for f in occ.parts(body.shape, "Face"))
        ):
            raise ValueError("Cannot reapply an unidentified CST blend. Supply the final STEP assembly.")
        return _offset_body(body, offsets, remove_inverted)
    moved = {feature.original_face(body.find("Face", i)): d for i, d in offsets.items()}
    tangent = None in moved or any(
        set(BRICK_EDGES[i - 1]) <= set(BRICK_LOOPS[f - 1]) for i in feature.indices for f in moved
    )
    if not tangent:
        return _offset_body(body, offsets, remove_inverted)
    if consider and None not in moved:
        parent = _offset_box(feature.block, moved, remove_inverted)
        return rounded(parent, feature.indices, feature.radius)
    if len(offsets) != 1:
        raise ValueError("Moving multiple tangent faces requires a final STEP assembly")
    return _offset_tangent(body, *next(iter(offsets.items())))


def _plane_vector(model, options, distance):
    """Translate by the change in the signed coordinate of the reference point."""
    direction = options.text("setplanedirection").lower()
    if len(direction) != 1 or direction not in "xyzuvw":
        raise ValueError("Expected a principal direction for the CST face plane distance")
    axis = "xyzuvw".index(direction) % 3
    reference = options.position("setreferencepoint")
    return model.frame.axes[:, axis] * (distance - reference[axis])


def _base_point(model, options):
    """CST 2024.5 prepends a picked-point flag to the three coordinates."""
    from .geometry import Options

    args = options.fields.get("setbasepoint", ())
    if len(args) == 4:
        picked = Options([("picked", args[:1])], options.number, options.scale).flag("picked")
        if picked:
            if not model.history.points:
                raise ValueError("No CST point selected for the distance constraint")
            return model.history.points[-1]
        args = args[1:]
    return model.history.point(args)


def _move_tube(body, selected, vector):
    """Move a cylindrical wall, keeping the bore and planar caps independent."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2

    from .topology import capped

    if set(body.faces) != {1, 2, 3, 4} or len(list(occ.parts(body.shape, "Face"))) != 4:
        raise ValueError("CST curved displacement needs planar neighbours or a straight tube")
    caps = [body.faces[i] for i in (1, 3)]
    axis = normal(caps[1])
    walls = [BRepAdaptor_Surface(occ.cast(body.faces[i], "Face")) for i in (2, 4)]
    if not all(s.GetType() == GeomAbs_Cylinder for s in walls):
        raise ValueError("Expected two circular cylindrical tube walls")
    cylinders = [s.Cylinder() for s in walls]
    lo, hi = (centre(f) @ axis for f in caps)
    radii = [c.Radius() for c in cylinders]
    if not math.isclose(
        occ.properties(body.shape)[0], np.pi * (radii[0] ** 2 - radii[1] ** 2) * (hi - lo), rel_tol=1e-7
    ):
        raise ValueError("CST tube displacement needs complete untapered walls")
    lo += (vector @ axis) if 1 in selected else 0
    hi += (vector @ axis) if 3 in selected else 0
    if hi - lo <= occ.TOL:
        raise ValueError("CST face movement collapsed the tube")
    bases = []
    solids = []
    for i, c in zip((2, 4), cylinders):
        if abs(np.array(c.Axis().Direction().Coord()) @ axis) < 1 - 1e-9:
            raise ValueError("CST tube displacement needs parallel walls")
        origin = np.array(c.Location().Coord())
        if i in selected:
            origin += vector
        base = origin + (lo - origin @ axis) * axis
        bases.append(base)
        frame = gp_Ax2(occ.point(base), gp_Dir(*axis), c.Position().XDirection())
        solids.append(BRepPrimAPI_MakeCylinder(frame, c.Radius(), hi - lo).Shape())
    if np.linalg.norm(bases[1] - bases[0]) + radii[1] >= radii[0] - occ.TOL:
        raise ValueError("The moved bore would cross the outside wall")
    shape = occ.boolean("subtract", solids[0], solids[1:]).Shape()
    return capped(shape, bases[0], bases[0] + (hi - lo) * axis, body.align_u.get(3))


def _move_body(body, selected, vector, remove_inverted=False):
    """Translate a curved support while keeping every unselected plane fixed."""

    moving = [body.find("Face", i) for i in selected]
    fixed = [face for face in occ.parts(body.shape, "Face") if not any(f.IsSame(face) for f in moving)]
    if any(BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane for face in fixed):
        return _move_tube(body, selected, vector)
    # In a frame translating with the curved surfaces, every fixed
    # supporting plane moves in the opposite direction along its normal.
    offsets = {}
    for face in fixed:
        amount = -vector @ normal(face)
        if abs(amount) <= occ.TOL:
            continue
        index = next((i for i, f in body.faces.items() if f.IsSame(face)), None)
        if index is None:
            index = min(0, *body.faces) - 1
            body.faces[index] = face
        offsets[index] = amount
    adjusted = _offset_body(body, offsets, remove_inverted) if offsets else body
    return adjusted.transformed(np.eye(3), vector)


def _normal_offset(face, method, distance):
    from OCP.TopAbs import TopAbs_REVERSED

    surface = BRepAdaptor_Surface(occ.cast(face, "Face"))
    if surface.GetType() == GeomAbs_Cylinder:
        cylinder = surface.Cylinder()
        inside = (face.Orientation() == TopAbs_REVERSED) != (not cylinder.Direct())
        sign = -1 if inside else 1
        if method.endswith("radius"):
            distance = sign * (distance - cylinder.Radius())
        if cylinder.Radius() + sign * distance <= occ.TOL:
            raise ValueError("CST radius modification requires a positive radius")
    elif method.endswith("radius"):
        raise ValueError("CST radius modification requires a cylindrical face")
    elif method == "moveselectedplanarface":
        normal(face)
    return distance


def move_faces(model, method, args, options=None):
    """Turn the displacement into a signed normal offset for each selected face."""
    if not model.history.faces:
        raise ValueError("No CST face selected")
    vector = point = distance = None
    if method in ("moveselectedface", "moveselectedfaces"):
        vector = model.frame.axes @ model.history.point(args, local=False)
    else:
        if len(args) != 1:
            raise ValueError(f"Expected one value for CST {method}")
        distance = model.length(args[0])
        if method == "defineconstraintselectedfaceplanedistance":
            vector = _plane_vector(model, options, distance)
        elif method == "defineconstraintselectedfacepointdistance":
            point = _base_point(model, options)

    groups = {}
    curved = set()
    for key, index in model.history.faces:
        face = model.body(key).find("Face", index)
        group = groups.setdefault(key, {})
        if vector is not None:
            if BRepAdaptor_Surface(occ.cast(face, "Face")).GetType() != GeomAbs_Plane:
                curved.add(key)
                continue
            delta = vector @ normal(face)
        elif point is not None:
            previous = (centre(face) - point) @ normal(face)
            delta = distance - previous
        else:
            delta = _normal_offset(face, method, distance)
        if abs(delta) > occ.TOL:
            group[index] = delta
    remove_inverted = options is not None and options.flag("enableinvertedfaceremoval")
    consider = options is not None and options.flag("setconsiderblends")
    for key, offsets in groups.items():
        previous = model.body(key)
        selected = {i for k, i in model.history.faces if k == key}
        if key in curved:
            result = _move_body(previous, selected, vector, remove_inverted)
        elif offsets:
            result = _offset_feature(previous, offsets, consider, remove_inverted)
        else:
            continue
        edited_picks.apply(result, previous, selected, options is not None)
        if previous.edge_feature and key not in curved:
            edge_picks.after_offset(result, previous, offsets, options)
        model.update(key, result)
    model.history.clear()
