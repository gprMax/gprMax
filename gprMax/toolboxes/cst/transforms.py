"""CST working frames, copy naming and affine transformations."""

from dataclasses import replace

import numpy as np

from gprMax.cad import occ

from .coordinates import Frame
from .topology import centre, normal, principal_axis
from .workplanes import align_face, edge_axes


def _orient_u(frame, u):
    u = occ.unit(u)
    w = frame.axes[:, 2]
    if abs(w @ u) > 1 - 1e-10:
        w = np.cross(u, frame.axes[:, 1])
    frame.orient(np.cross(u, np.cross(w, u)), u)


def set_wcs(model, method, args):
    """Edit the remembered local frame. Global mode only suspends it."""
    frame = model.working
    history = model.history
    if method == "activatewcs":
        if args[0].lower() not in ("local", "global"):
            raise ValueError("Expected local or global WCS")
        model.local = args[0].lower() == "local"
        return
    if method == "store":
        model.frames[args[0]] = frame.copy()
        return
    if method == "delete":
        del model.frames[args[0]]
        return
    if method == "rename":
        model.frames[args[1]] = model.frames.pop(args[0])
        return
    if method == "restore":
        model.working = model.frames[args[0]].copy()
        model.local = True
    elif method == "alignwcswithglobalcoordinates":
        model.working = Frame()
        model.local = True
    elif method == "movewcs":
        delta = history.point(args[1:], local=False)
        if args[0].lower() == "local":
            delta = frame.axes @ delta
        elif args[0].lower() != "global":
            raise ValueError("Expected local or global WCS displacement")
        frame.origin += delta
    elif method == "rotatewcs":
        axis = "uvw".index(args[0].lower())
        frame.axes = frame.axes @ occ.rotation(np.eye(3)[axis], history.number(args[1]))
        frame.axes[np.abs(frame.axes) < 1e-14] = 0
        frame.reference_u = None
    elif method == "setorigin":
        frame.origin = history.point(args, local=False)
    elif method == "setnormal":
        frame.define(normal=[history.number(x) for x in args])
    elif method == "setuvector":
        frame.define(u=[history.number(x) for x in args])
    elif method.startswith("alignwcswithselected"):
        model.local = True
        mode = (args[0] if args else method[len("alignwcswithselected") :]).lower()
        if mode == "point":
            frame.origin = history.points[-1].copy()
        elif mode == "3points":
            a, b, c = history.points[-3:]
            frame.origin = a.copy()
            frame.orient(np.cross(b - a, c - a), b - a)
        elif mode == "face":
            name, index = history.faces[-1]
            body = model.body(name)
            align_face(frame, body.profile(index), body.align_u.get(index))
        elif mode in ("edge", "edgecenter", "rotationedge", "edgeandface"):
            a, b = history.edges[-1].points
            if mode in ("edgecenter", "edgeandface"):
                frame.origin = (a + b) / 2
            elif mode == "rotationedge":
                frame.origin = a
            u, w = edge_axes(model, frame, mode)
            if w is None:
                _orient_u(frame, u)
            else:
                frame.orient(w, u)
        else:
            raise ValueError(f"Unsupported CST WCS alignment {mode}")
        history.clear()
    else:
        raise ValueError(f"Unsupported CST WCS command {method}")


def anchor_point(model, method, args):
    """Named placement frames live independently of stored WCS definitions."""
    points = model.anchors
    # CST's waveguide library permits the reserved 'Port Pins' folder
    # immediately before Store. The directive has no spatial effect.
    if method in ("newfolder", "allowonetimepinnameusage"):
        return
    if not args:
        raise ValueError(f"Expected a CST anchor point name for {method}")
    label = args[0]
    if method in ("deletefolder", "renamefolder"):
        for key in list(points):
            if key.startswith((label + ":", label + "/")):
                if method == "renamefolder":
                    target = args[1] + key[len(label) :]
                    if target in points:
                        raise ValueError(f"Duplicate CST anchor point {target}")
                    points[target] = points[key]
                del points[key]
        return
    if method in ("store", "define") and label in points:
        raise ValueError(f"Duplicate CST anchor point {label}")
    if method == "store":
        points[label] = model.working.copy()
    elif method == "define":
        from .geometry import Options

        if len(args) not in (10, 11):
            raise ValueError("Expected a CST anchor name, optional frame flag and nine coordinates")
        history = model.history
        local = len(args) == 11 and Options([("local", args[1:2])], history.number, history.scale).flag("local")
        basis = model.frame if local else Frame()
        frame = Frame(basis.point(history.point(args[-9:-6], local=False)))
        w, u = np.array([history.number(x) for x in args[-6:]]).reshape(2, 3)
        if abs(occ.unit(w) @ occ.unit(u)) > 1e-7:
            raise ValueError("CST anchor point normal and u vector must be perpendicular")
        frame.orient(basis.axes @ w, basis.axes @ u)
        points[label] = frame
    elif method not in ("restore", "updatetocurrentwcs", "rename", "delete"):
        raise ValueError(f"Unsupported CST anchor point operation {method}")
    elif label not in points:
        raise ValueError(f"Unknown CST anchor point {label}")
    elif method == "restore":
        model.working = points[label].copy()
        model.local = True
    elif method == "updatetocurrentwcs":
        points[label] = model.working.copy()
    elif method == "rename":
        if args[1] in points:
            raise ValueError(f"Duplicate CST anchor point {args[1]}")
        points[args[1]] = points.pop(label)
    else:
        del points[label]


def free_name(key, items):
    i = 1
    while f"{key}_{i}" in items:
        i += 1
    return f"{key}_{i}"


def _align_angle(history, p, centre, axis, mode, picks):
    if mode == "rotatebydegree":
        key, value = p.fields["setnumericalvalue"]
        if key.lower() != "angle":
            raise ValueError("CST RotateByDegree needs an angle")
        return history.number(value)
    # The two input directions can each be defined by either a point
    # relative to the pivot or a directed edge in the target plane.
    points, edges = list(history.points), list(history.edges)
    directions = []
    for key in ("finalangle", "zeroangle"):
        if picks[key] == "point":
            direction = points.pop() - centre
        elif picks[key] == "edge":
            a, b = edges.pop().points
            direction = b - a
        else:
            raise ValueError("CST angle directions require picked points or edges")
        directions.append(occ.unit(direction - axis * (axis @ direction)))
    end, start = directions
    return np.degrees(np.arctan2(np.cross(start, end) @ axis, start @ end))


def _alignment_frame(model, pick):
    name, index = pick
    body = model.body(name)
    face = body.find("Face", index)
    if index not in body.align_u:
        raise ValueError(f"Unresolved CST alignment axes on {name} face {index}. Supply the final STEP model.")
    frame = Frame()
    frame.orient(normal(face), body.align_u[index])
    frame.orient(frame.axes[:, 2], principal_axis(face, frame.axes[:, :2]))
    return frame.axes


def align(model, p):
    """Align a group rigidly with a picked face or rotate it about that face."""
    history = model.history
    group, mode = (s.lower() for s in p.fields["align"])
    if group not in ("shape", "shapes") or mode not in ("faces", "rotate", "rotatebydegree"):
        raise ValueError(f"Unsupported CST alignment {group} {mode}")
    names = [history.key(args[0].removeprefix("solid$")) for key, args in p.calls if key in ("name", "addname")]
    if not names or len(set(names)) != len(names):
        raise ValueError("CST Align needs distinct source shapes")
    picks = {a[0].lower(): a[1].lower() for k, a in p.calls if k == "setkindofpickfor"}
    if any(picks.get(name, "face") != "face" for name in ("targetplane", "sourceplane")):
        raise ValueError("CST Align requires picked planar faces")
    faces = model.selected_faces()
    target = faces[-1]
    pivot, axis = centre(target), normal(target)
    if mode == "faces":
        if history.faces[-2][0] not in names or history.faces[-1][0] in names:
            raise ValueError("Select one source face then a stationary target face for CST Align")
        # In CST HF 2024.5 both settings place the outward normals against
        # one another. The switch reverses both in-plane axes.
        sign = -1 if p.flag("setoppositefaceorientation") else 1
        source_basis, target_basis = (_alignment_frame(model, ref) for ref in history.faces[-2:])
        matrix = target_basis @ np.diag((sign, -sign, -1)) @ source_basis.T
        offset = pivot - matrix @ centre(faces[-2])
    else:
        angle = _align_angle(history, p, pivot, axis, mode, picks)
        matrix = occ.rotation(axis, angle)
        offset = pivot - matrix @ pivot
    for name in names:
        source = history.solids[name]
        if source.frame:
            source = replace(source, frame=source.frame.transformed(matrix, offset))
        model.put(name, source.material, model.body(name).transformed(matrix, offset), source=source)
    history.clear()


def _operation(p):
    if "transform" in p.fields:
        group, op = p.fields["transform"]
        return group.lower(), op.lower()
    for op in ("translate", "rotate", "mirror", "scale"):
        for suffix, group in (("advanced", "shape"), ("", "shape"), ("curve", "curve"), ("wire", "wire")):
            if op + suffix in p.fields:
                return group, op
    raise ValueError("Missing CST transformation")


def _pivot(frame, p, shape_centre, common_centre):
    origin = p.text("origin", "ShapeCenter").lower()
    if origin == "free":
        return frame.point(p.position("center", (0, 0, 0)))
    if origin == "shapecenter":
        return shape_centre
    if origin == "commoncenter":
        return common_centre
    raise ValueError(f"Unknown CST transformation centre {origin}")


def affine(model, p, op, shape_centre, common_centre, travel=None, *, uniform=False):
    """Convert a local transform to a global matrix and offset in millimetres."""
    frame = model.frame
    axes = frame.axes
    if op == "localtoglobal":
        return axes.T, -axes.T @ frame.origin
    if op == "globaltolocal":
        return axes, frame.origin
    if op == "translate":
        if p.flag("usepickedpoints"):
            a, b = model.history.points[-2:]
            offset = a - b if p.flag("invertpickedpoints") else b - a
        else:
            offset = axes @ p.position("vector")
        return np.eye(3), offset if travel is None else travel * occ.unit(offset)
    pivot = _pivot(frame, p, shape_centre, common_centre)
    if op == "rotate":
        # CST .Angle is a rotation vector in degrees, including for .Repetitions.
        vector = p.vector("angle")
        angle = np.linalg.norm(vector) if travel is None else np.degrees(travel)
        matrix = occ.rotation(vector, angle) if angle else np.eye(3)
    elif op == "mirror":
        matrix = occ.reflection(p.vector("planenormal"))
    elif op == "scale":
        factors = p.vector("scalefactor")
        if uniform:
            if min(factors) <= 0:
                raise ValueError("Expected positive CST wire scale factors")
            matrix = np.eye(3) * factors[0]
        else:
            matrix = np.diag(factors)
    elif op == "matrix":
        matrix = p.vector("matrix", size=9).reshape(3, 3).T
        linear = axes @ matrix @ axes.T
        translation = axes @ p.position("vector", (0, 0, 0))
        return linear, frame.origin + translation - linear @ frame.origin
    else:
        raise ValueError(f"Unsupported CST transformation {op}")
    linear = axes @ matrix @ axes.T
    return linear, pivot - linear @ pivot


def _touch(model, p, op, selected, centres, common):
    """Advance conservatively by the measured clearance, including for a rotation."""
    from itertools import product

    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    def names(method):
        return [model.history.key(args[0].removeprefix("solid$")) for k, args in p.calls if k == method]

    active = names("addnametoactivetouchset") or selected
    passive = names("addnametopassivetouchset") or [n for n in model.history.solids if n not in active]
    if not set(active) <= set(selected) or set(active) & set(passive) or not passive:
        raise ValueError("CST touch needs separate moving and fixed shapes")
    tolerance = p.length("touchtolerance", 1e-6)
    iterations = p.integer("touchmaxiterations", 500)
    offset = p.length("touchoffset")
    if not 1 <= iterations <= 10000 or tolerance <= 0:
        raise ValueError("Invalid touch tolerance or iteration count")
    fixed = occ.compound(model.body(name).shape for name in passive)
    moving = [(model.body(name).shape, pivot) for name, pivot in zip(selected, centres) if name in active]
    if op == "translate":
        direction = occ.unit(affine(model, p, op, common, common)[1])
        upper = max(
            max(np.dot(point, direction) for point in product(*occ.bounds(fixed).T))
            - min(np.dot(point, direction) for point in product(*occ.bounds(shape).T))
            for shape, _ in moving
        )
        speed = 1.0
    else:
        direction = model.frame.axes @ occ.unit(p.vector("angle"))
        speed = max(
            np.linalg.norm(np.cross(direction, point - _pivot(model.frame, p, c, common)))
            for shape, c in moving
            for point in product(*occ.bounds(shape).T)
        )
        if speed <= occ.TOL or offset:
            raise ValueError("Rotational touch requires a nonzero radius and zero offset")
        upper = 2 * np.pi
    travel = 0.0
    for _ in range(iterations):
        if travel > upper + tolerance / speed:
            break
        gap = np.inf
        for shape, c in moving:
            matrix, delta = affine(model, p, op, c, common, travel)
            distance = BRepExtrema_DistShapeShape(occ.transform(shape, matrix, delta), fixed)
            if not distance.IsDone():
                raise ValueError("Cannot measure clearance for CST touch")
            gap = min(gap, distance.Value())
        if gap <= max(tolerance, occ.TOL):
            return travel + offset
        travel += gap / speed
    # CST leaves the original placement unchanged if the search fails.
    return 0.0


def _targets(model, p, group):
    """Resolve global mixed selectors without merging the different namespaces."""
    tables = {
        "shape": model.history.solids,
        "curve": model.curves.items,
        "wire": model.wires.items,
        "face": model.faces,
        "anchorpoint": model.anchors,
    }
    if group not in (*tables, "mixed"):
        raise ValueError(f"Unsupported CST transform target {group}")
    inventory = model.history.project.geometry_source == "step"
    selected = []
    for key, args in p.calls:
        if key not in ("name", "addname"):
            continue
        prefix, sep, label = args[0].partition("$")
        kind = group
        if sep:
            prefix = prefix.lower()
            kind = {
                "solid": "shape",
                "component": "shape",
                "curve": "curve",
                "curveitem": "curve",
                "wire": "wire",
                "wireitem": "wire",
                "face": "face",
                "anchorpoint": "anchorpoint",
            }.get(prefix)
            if group == "mixed" and prefix in ("wires", "faceitem", "anchor"):
                continue
            if group == "curve" and kind == "curve" and ":" not in label:
                continue
            if kind is None or group not in (kind, "mixed") or group in ("wire", "curve"):
                raise ValueError(f"Unsupported CST transform selector {prefix!r}")
        elif group == "mixed":
            # Mixed transforms only resolve global names in CST.
            continue
        else:
            label = prefix
        if inventory and kind != "wire":
            continue
        items = tables[kind]
        names = [label] if label in items else [n for n in items if n.startswith((label + ":", label + "/"))]
        if not names:
            raise ValueError(f"Unknown CST transform target {label!r}")
        selected.extend((kind, name) for name in names)
    if len(set(selected)) != len(selected) or (
        not selected and not (group in ("mixed", "curve") and "name" in p.fields)
    ):
        raise ValueError("CST transform needs distinct target objects")
    return [(kind, name, tables[kind]) for kind, name in selected]


def _bounds(model, kind, name, items):
    """Measure parallel to the working axes. Its origin cancels in the midpoint."""
    item = items[name]
    if kind == "anchorpoint":
        return np.tile(model.frame.axes.T @ item.origin, (2, 1))
    if kind == "shape":
        if not model.local:
            return np.array([item.lo, item.hi]) * 1000
        shape = model.body(name).shape
    elif kind == "face":
        shape = item.shape
    elif kind == "wire" and item.solid:
        # The radius and mitered corners contribute to a solid wire's pivot.
        shape = item.body().shape
    else:
        curve = item.curve if kind == "wire" else item
        shape = occ.compound(curve.edges)
    return occ.bounds(occ.transform(shape, model.frame.axes.T) if model.local else shape)


def _centres(model, p, group, op, selected):
    centres = np.zeros((len(selected), 3))
    origin = p.text("origin", "ShapeCenter").lower()
    if op not in ("rotate", "mirror", "scale") or origin == "free" or model.history.project.geometry_source == "step":
        return centres, np.zeros(3)
    if origin == "commoncenter":
        if group == "mixed":
            raise ValueError("CST Mixed transforms do not support CommonCenter")
        boxes = np.array([_bounds(model, *target) for target in selected])
        midpoint = (boxes[:, 0].min(axis=0) + boxes[:, 1].max(axis=0)) / 2
        return centres, model.frame.axes @ midpoint
    # Individual solids use their global bounding boxes, even in a local WCS.
    for i, (kind, name, items) in enumerate(selected):
        if kind == "shape":
            centres[i] = np.asarray(items[name].centre) * 1000
        else:
            centres[i] = model.frame.axes @ _bounds(model, kind, name, items).mean(axis=0)
    return centres, np.zeros(3)


def transform(model, p):
    group, op = _operation(p)
    copy = p.flag("multipleobjects")
    unite = copy and p.flag("groupobjects")
    count = int(np.floor(p.scalar("repetitions", 1) + 0.5))
    if not 1 <= count <= 10000:
        raise ValueError("Invalid CST transformation repetition count")
    history = model.history
    selected = _targets(model, p, group)
    if not selected:
        return
    if len(selected) * count > 100000:
        raise ValueError("Excessive CST transform expansion")
    inventory = history.project.geometry_source == "step"
    centres, common = _centres(model, p, group, op, selected)
    travel = None
    if p.flag("touch"):
        if group != "shape" or op not in ("translate", "rotate") or count != 1:
            raise ValueError("CST touch needs a single shape translation or rotation")
        travel = _touch(model, p, op, [n for _, n, _ in selected], centres, common)
    # Automatic copies of a component keep the child names and duplicate
    # the folder once per repetition, including its nested components.
    copies = {}
    if copy and not unite and p.flag("autodestination") and group in ("shape", "mixed"):
        folders = {key.rsplit(":", 1)[0] for key in history.solids}
        for path in tuple(folders):
            folders.update(path[:i] for i, ch in enumerate(path) if ch == "/")
        for key, args in p.calls:
            if key not in ("name", "addname"):
                continue
            label = args[0].split("$", 1)[-1]
            if label not in folders:
                continue
            destinations = []
            for _ in range(count):
                dest = free_name(label, folders)
                folders.add(dest)
                destinations.append(dest)
            for kind, name, _ in selected:
                if kind == "shape" and name.startswith((label + ":", label + "/")):
                    copies[name] = (label, destinations)
    for (kind, name, items), pivot in zip(selected, centres):
        matrix, offset = (
            (np.eye(3), np.zeros(3))
            if inventory
            else affine(model, p, op, pivot, common, travel, uniform=kind == "wire")
        )
        original = items[name]
        body = model.body(name) if kind == "shape" else original
        # Material and component describe newly created copies only. CST
        # retains the original assignment and name for an in-place move.
        target = (p.text("destination") or p.text("component")) if copy else ""
        base = target + ":" + name.rsplit(":", 1)[-1] if target else name
        for i in range(count):
            body = body.transformed(matrix, offset)
            if kind == "shape" and original.frame:
                original = replace(original, frame=original.frame.transformed(matrix, offset))
            if not copy and i + 1 < count:
                continue
            if kind == "shape" and name in copies:
                label, destinations = copies[name]
                result = destinations[i] + name[len(label):]
            else:
                result = free_name(base, items) if copy and base in items else base
            if kind == "wire":
                items[result] = replace(body, material=p.text("material") or body.material) if copy else body
            elif kind in ("curve", "face", "anchorpoint"):
                if unite:
                    raise ValueError(f"CST {kind} copies cannot be united as solids")
                items[result] = body
            else:
                material = p.text("material") if copy else None
                model.put(result, material or original.material, body, source=original)
                if unite and items[result].material == original.material:
                    model.solid("add", (name, result))
    if p.flag("usepickedpoints") and not p.flag("multipleselection"):
        history.clear()
