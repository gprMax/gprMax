"""CST local modifications, shelling, slicing and picked-edge operations."""

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.gp import gp_Dir, gp_Pln
from scipy.constants import c

from gprMax.cad import occ
from gprMax.cad.operations import features

from .topology import Body, box, centre, thickened_rectangle
from .transforms import free_name


def _fill_limits(history):
    """Current CST construction domain, independent of the active WCS."""
    from .project import FACES, _scalar

    project = history.project
    objects = [s for s in history.solids.values() if s.use_for_bounds]
    if not objects:
        raise ValueError("CST FillUpSpace needs a nonempty bounding box")
    lo = np.min([s.lo for s in objects], axis=0)
    hi = np.max([s.hi for s in objects], axis=0)
    bg = project.settings.get("background", {})
    boundary = project.settings.get("boundary", {})
    spaces = np.array([history.number(_scalar(bg, face + "space", "0")) for face in FACES]) * project.length_scale
    expanded = [_scalar(boundary, face).lower() == "expanded open" for face in FACES]
    if any(expanded):
        rule = _scalar(boundary, "minimumdistancetype", "fraction").lower()
        if rule == "absolute":
            clearance = history.number(_scalar(boundary, "setabsolutedistance")) * project.length_scale
        elif rule == "fraction":
            reference = _scalar(boundary, "minimumdistancereferencefrequencytype", "center").lower()
            if reference == "user" or _scalar(boundary, "minimumdistanceatcenterfrequency", "true").lower() == "false":
                frequency = history.number(_scalar(boundary, "frequencyforminimumdistance")) * project.frequency_scale
            elif reference == "center":
                frequency = sum(project.band) / 2
            else:
                raise ValueError(f"Unsupported CST fill reference frequency {reference!r}")
            # In CST HF 2024.5 this modelling operation uses a quarter
            # wavelength in the background even if the boundary settings
            # specify another MinimumDistancePerWavelength for meshing.
            er = history.number(_scalar(bg, "epsilon", "1"))
            mr = history.number(_scalar(bg, "mue", _scalar(bg, "mu", "1")))
            if min(frequency, er, mr) <= 0:
                raise ValueError("CST fill needs a positive frequency and background permittivity and permeability")
            clearance = c / frequency / (4 * np.sqrt(er * mr))
        else:
            raise ValueError(f"Unsupported CST fill clearance {rule!r}")
        spaces[expanded] = np.maximum(spaces[expanded], clearance)
    return (lo - spaces[:3]) * 1000, (hi + spaces[3:]) * 1000


def fill_space(model, name, component, material):
    """Insert existing volumes into a new material in the current calculation box."""
    key = component + ":" + name
    if key in model.history.solids:
        raise ValueError(f"Expected new CST fill body {key}")
    lo, hi = _fill_limits(model.history)
    if np.any(hi - lo <= occ.TOL):
        raise ValueError("Empty CST fill domain")
    body = box(lo, hi)
    tools = [
        solid
        for k, s in model.history.solids.items()
        if s.dimension == 3
        for solid in occ.parts(model.body(k).shape, "Solid")
    ]
    if tools:
        # A disabled object still cuts the material. A zero-thickness sheet
        # removes no volume and retains its own material and identity.
        body = Body(occ.boolean("subtract", body.shape, tools).Shape())
    if occ.dimension(body.shape) == 3:
        model.put(key, material, body)


def separate(model, method, args):
    key = model.history.key(args[1] + ":" + args[0] if len(args) == 2 else args[0])
    body = model.body(key)
    shape = body.shape
    original_solid = model.history.solids[key]
    sliced = method == "sliceshape"
    if sliced:
        frame = model.frame
        plane = gp_Pln(occ.point(frame.origin), gp_Dir(*frame.axes[:, 2]))
        cutter = BRepBuilderAPI_MakeFace(plane).Face()
        shape = occ.boolean("split", shape, [cutter]).Shape()
    pieces = list(occ.parts(shape, "Solid" if occ.dimension(shape) == 3 else "Face"))
    if sliced:
        # SliceShape creates two named halves, even if cutting a slot
        # disconnects several pieces on one side. Only SplitShape gives
        # each disconnected piece its own name. Positive W keeps the name.
        positive, negative = [], []
        for piece in pieces:
            side = positive if frame.relative(centre(piece))[2] >= -occ.TOL else negative
            side.append(piece)
        pieces = [occ.compound(group) for group in (positive, negative) if group]
    if len(pieces) <= 1:
        return
    parts = []
    complete = True
    for piece in pieces:
        part = body.subset(piece)
        complete &= bool(part.vertices) and len(part.vertices) == sum(1 for _ in occ.parts(piece, "Vertex"))
        parts.append(part)
    names = [key]
    occupied = set(model.history.solids)
    for _ in parts[1:]:
        names.append(free_name(key, occupied))
        occupied.add(names[-1])
    if not sliced:
        from . import saved_bodies
        from .saved_picks import split_order

        order = split_order(pieces, key, model.history.references)
        if order is None and model.history.saved_bodies:
            order = saved_bodies.split_order(pieces, names, model.history.saved_bodies, model.history.scale)
        if order is not None:
            parts = [parts[i] for i in order]
        elif complete:
            # SplitShape visits the component with the highest surviving
            # vertex number first. The first one keeps the original name.
            parts.sort(key=lambda part: max(part.vertices), reverse=True)
    for name, part in zip(names, parts):
        model.put(name, original_solid.material, part, source=original_solid)


def rounded(body, indices, distance, *, fillet=True, angle=45.0, reference=None, switch=False):
    """Apply an entire set of picked edges in one kernel operation."""
    from .edge_picks import assign

    try:
        builder = features.rounded(
            body.shape,
            [body.find("Edge", i) for i in indices],
            distance,
            fillet=fillet,
            angle=angle,
            reference=body.find("Face", reference) if not fillet and angle != 45 else None,
            switch=switch,
        )
    except ValueError as exc:
        raise ValueError(f"{exc} (CST edge IDs {indices})") from exc
    result = body.modified(builder)
    assign(result, body, indices, distance, fillet)
    return result


def edge_operation(model, method, args):
    picks = [(edge.solid, edge.index) for edge in model.history.edges if edge.solid is not None]
    if not picks:
        raise ValueError(f"CST {method} needs picked solid edges")
    distance = model.length(args[0])
    if distance <= 0:
        raise ValueError("Expected positive edge distance")
    fillet = method == "blendedge"
    angle = model.history.number(args[1]) if not fillet and len(args) > 1 else 45.0
    if not fillet and not 0 < angle < 90:
        raise ValueError("Expected a CST chamfer angle between 0 and 90 degrees")
    if not fillet and angle != 45 and len(args) < 4:
        raise ValueError("An angled CST chamfer needs a reference face")
    for key in dict(picks):
        indices = [i for name, i in picks if name == key]
        # An angled chamfer records its reference face on the edit step,
        # separately from the preceding edge selection.
        if not fillet and angle != 45:
            model.recover(key, "Face", int(args[3]))
        result = rounded(
            model.body(key),
            indices,
            distance,
            fillet=fillet,
            angle=angle,
            reference=int(args[3]) if not fillet and len(args) > 3 else None,
            switch=not fillet and len(args) > 2 and args[2].lower() in ("true", "1"),
        )
        model.update(key, result)
    model.history.clear()


def thicken(model, method, args):
    from .edge_picks import BlendedSheet

    key = model.history.key(args[0])
    body = model.body(key)
    shape = body.shape
    mode, thickness = args[1].lower(), model.length(args[2])
    if mode not in ("inside", "outside", "centered") or thickness < 0:
        raise ValueError("Invalid CST wall thickness or side")
    retained = None
    if method.startswith("thickensheet"):
        if thickness <= occ.TOL:
            raise ValueError("Expected a positive wall thickness")
        if body.blended_sheet:
            result = body.blended_sheet.wall(thickness, mode)
        else:
            result = occ.thicken(shape, thickness, mode)
    else:
        faces = model.selected_faces(key)
        kept = [f for f in occ.parts(shape, "Face") if not any(f.IsSame(opening) for opening in faces)]
        blend = BlendedSheet.selection(body, kept)
        if not thickness:
            result = occ.compound(kept)
            retained = blend
        elif blend:
            result = blend.wall(thickness, mode)
        elif mode == "centered":
            halves = [features.shell(shape, faces, sign * thickness / 2) for sign in (-1, 1)]
            result = occ.boolean("add", halves[0], halves[1:]).Shape()
        else:
            result = features.shell(shape, faces, -thickness if mode == "inside" else thickness)
    if method.startswith("thickensheet") and body.sheet:
        updated = thickened_rectangle(body, result, mode)
    elif method.startswith("shell") and mode != "centered":
        updated = body.shelled(result)
        updated.blended_sheet = retained
    else:
        updated = Body(result, blended_sheet=retained)
    model.update(key, updated)
    if len(args) < 4 or args[3].lower() in ("true", "1"):
        model.history.clear()


def remove_faces(model):
    """Remove features such as a bore by extending adjacent surfaces."""

    if not model.history.faces:
        raise ValueError("No CST face selected")
    for key in dict(model.history.faces):
        body = model.body(key)
        if occ.dimension(body.shape) != 3 or model.history.solids[key].hybrid:
            raise ValueError("CST face removal requires a solid")
        builder = features.remove_faces(body.shape, model.selected_faces(key))
        model.update(key, body.modified(builder))
    model.history.clear()
