"""Resolve CST selections in the frame and topology in which they were made."""

from collections import defaultdict

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Sphere

from gprMax.cad import occ

from .coordinates import BRICK_EDGES, BRICK_LOOPS, EdgePick
from .topology import centre, circle, endpoints, midpoint, nearest, normal


def _entity(model, method, args, kind):
    """CST FromPoint uses global coordinates, even when a WCS is active."""
    key = model.history.key(args[0])
    body = model.body(key)
    table = getattr(body, {"Face": "faces", "Edge": "edges", "Vertex": "vertices"}[kind])
    if method.endswith("frompoint"):
        position = model.history.point(args[1:4], local=False)
        entity = nearest(occ.parts(body.shape, kind), position)
        index = next((i for i, item in table.items() if entity.IsSame(item)), None)
        if index is None:
            # Negative numbers cannot collide with real ACIS IDs.
            index = min(0, *table) - 1 if table else -1
            table[index] = entity
    else:
        index = int(args[1])
        model.recover(key, kind, index)
        entity = body.find(kind, index)
    return key, index, entity


def _picked_edge(model, method, args):
    key, index, edge = _entity(model, method, args, "Edge")
    points = endpoints(edge)
    if index in model.body(key).rims:
        points[:] = model.body(key).rims[index][1]
    if method.endswith("fromid") and len(args) > 2 and int(args[2]) > 0:
        model.recover(key, "Vertex", int(args[2]))
        start = centre(model.body(key).find("Vertex", int(args[2])))
        if np.linalg.norm(points[1] - start) <= occ.TOL:
            points = points[::-1]
        elif np.linalg.norm(points[0] - start) > occ.TOL:
            raise ValueError("CST picked start vertex is not on the edge")
    model.history.edges.append(EdgePick(points, key, index))


def _connected(items, seed, shared):
    """Find the edge-connected faces or vertex-connected boundary edges."""
    owners = defaultdict(list)
    for i, item in enumerate(items):
        for side in occ.parts(item, shared):
            owners[hash(side)].append(i)
    todo = [i for i, item in enumerate(items) if item.IsSame(seed)]
    if not todo:
        raise ValueError("Picked CST entity is not in the requested chain")
    seen = set(todo)
    while todo:
        item = items[todo.pop()]
        yield item
        for side in occ.parts(item, shared):
            for i in owners.pop(hash(side), ()):
                if i not in seen:
                    seen.add(i)
                    todo.append(i)


def _numbered(table, entities):
    """Use the stored IDs when available and temporary negative IDs otherwise."""
    ids = defaultdict(list)
    for num, entity in table.items():
        ids[hash(entity)].append(num)
    negative = min(0, min(table, default=0))
    numbers = []
    for entity in entities:
        num = next((i for i in ids[hash(entity)] if entity.IsSame(table[i])), None)
        if num is None:
            negative -= 1
            num = negative
            table[num] = entity
        numbers.append(num)
    return sorted(numbers, reverse=True)


def _chain(model, method, args):
    key = model.history.key(args[0])
    body = model.body(key)
    faces = list(occ.parts(body.shape, "Face"))
    if method == "pickfacechainfromid":
        _, _, seed = _entity(model, method, args, "Face")
        connected = _connected(faces, seed, "Edge")
        model.history.faces.extend((key, i) for i in _numbered(body.faces, connected))
        return
    _, _, seed = _entity(model, method, args, "Edge")
    if method == "pickdanglingedgechainfromid":
        adjacent = defaultdict(list)
        for face in faces:
            for edge in occ.parts(face, "Edge"):
                if not occ.BRep_Tool.IsClosed_s(edge, face):
                    adjacent[hash(edge)].append(edge)
        boundary = [edges[0] for edges in adjacent.values() if len(edges) == 1]
        edges = _connected(boundary, seed, "Vertex")
    else:
        face_id = int(args[2])
        if face_id:
            model.recover(key, "Face", face_id)
            faces = [body.find("Face", face_id)]
        else:
            faces = [body.faces[i] for i in sorted(body.faces)] or faces
        # Only the selected loop participates, including on an annular face.
        for wire in (wire for face in faces for wire in occ.parts(face, "Wire")):
            edges = list(occ.parts(wire, "Edge"))
            if any(edge.IsSame(seed) for edge in edges):
                break
        else:
            raise ValueError("CST chain edge does not lie on the picked face")
    brick = body.loops == dict(enumerate(BRICK_LOOPS, 1))
    for i in _numbered(body.edges, edges):
        vertex = BRICK_EDGES[i - 1][0] if brick and 1 <= i <= len(BRICK_EDGES) else 0
        _picked_edge(model, "pickedgefromid", (key, i, vertex))


def _wire_endpoint(model, method, args):
    item = model.wires.items[args[0]]
    ends = item.curve.ends()
    if method.endswith("frompoint"):
        point = model.history.point(args[1:4], local=False)
        index = np.argmin(np.linalg.norm(np.asarray(ends) - point, axis=1))
    else:
        index = int(args[1])
        if index not in (0, 1):
            raise ValueError("A CST wire endpoint ID must be 0 or 1")
    model.history._new_point(ends[index])


def _curve_point(model, method, args, kind):
    curve = model.curves.items[args[0]]
    if method.endswith("frompoint"):
        selection = occ.compound(part.wire() for part in curve.sections())
        return nearest(occ.parts(selection, kind), model.history.point(args[1:4], local=False))
    index = int(args[1])
    if index <= 0:
        raise ValueError("Expected a positive CST curve ID")
    if curve.edited and curve.edge_ids is None:
        if curve.source in ("wrap", "projection"):
            raise ValueError("Ambiguous IDs on this projected CST curve. Use a coordinate pick or a final STEP export.")
        raise ValueError("CST picks on trimmed curve items require coordinates")
    if curve.source in ("spline", "spline3d"):
        # CST treats the joined quadratic spans as one curve edge.
        if kind == "Vertex" and index <= 2:
            return curve.ends()[index - 1]
        if kind == "Edge" and index == 1:
            i = len(curve.edges) // 2
            if len(curve.edges) % 2:
                return midpoint(curve.edges[i])
            return endpoints(curve.edges[i])[0]
    elif kind == "Vertex":
        return curve.vertex(index)
    else:
        i = curve.edge_index(index)
        edge = curve.edges[i]
        if "midpoint" in method and curve.mid_parameters and i in curve.mid_parameters:
            from OCP.BRepAdaptor import BRepAdaptor_Curve

            c = BRepAdaptor_Curve(edge)
            t = c.FirstParameter() + curve.mid_parameters[i] * (c.LastParameter() - c.FirstParameter())
            return np.array(c.Value(t).Coord())
        return edge
    raise ValueError(f"Missing CST curve {kind} {index} on {args[0]}")


def _circle_point(model, method, args, edge, seam=None):
    ring = circle(edge)
    origin = np.asarray(ring.Location().Coord())
    if "circlecenter" in method:
        return origin
    start, end = endpoints(edge)
    if seam is not None:
        start = seam
    if method.startswith("pickcurve"):
        phase = int(args[-1])
        if phase not in range(4):
            raise ValueError("CST curve circle pick index must be 0 to 3")
        if np.linalg.norm(start - end) > occ.TOL:
            return start
        direction = np.asarray(ring.Axis().Direction().Coord())
    elif method == "pickextracirclepointfromid":
        phase = int(args[-1]) + 1
        if phase not in range(1, 4):
            raise ValueError("CST extra circle pick index must be 0 to 2")
        # Lower and upper cap points progress in opposite directions. A
        # curved adjacent face may be supplied instead of the cap ID.
        body = model.body(args[0])
        for face in occ.parts(body.shape, "Face"):
            if any(item.IsSame(edge) for item in occ.parts(face, "Edge")):
                try:
                    direction = normal(face)
                    break
                except ValueError:
                    continue
        else:
            raise ValueError("An extra circle pick needs an adjacent planar cap")
    else:
        return start
    return origin + occ.rotation(direction, 90 * phase) @ (start - origin)


def _point(model, method, args):
    # Circle picks are indexed by rim edge, including both rims on each
    # cap of a tube. A primitive's face ID can differ from its edge ID.
    kind = "Vertex" if "endpoint" in method else "Edge" if "midpoint" in method or "circle" in method else "Face"
    seam = None
    if method.startswith("pickcurve"):
        entity = _curve_point(model, method, args, kind)
        if isinstance(entity, np.ndarray):
            return entity
        if "midpoint" in method and model.curves.items[args[0]].edited:
            return midpoint(entity, by_length=True)
    else:
        key, index, entity = _entity(model, method, args, kind)
        if kind == "Edge" and index in model.body(key).rims:
            seam = model.body(key).rims[index][1]
    if "circle" in method:
        return _circle_point(model, method, args, entity, seam)
    if method == "pickextraspherepointfromid":
        surface = BRepAdaptor_Surface(occ.cast(entity, "Face"))
        index = int(args[2])
        if surface.GetType() != GeomAbs_Sphere or index not in range(6):
            raise ValueError("Expected a spherical face and a CST pick index from 0 to 5")
        sphere = surface.Sphere()
        direction = np.eye(3)[index // 2] * (1 if index % 2 else -1)
        return np.asarray(sphere.Location().Coord()) + direction * sphere.Radius()
    if kind == "Edge":
        return midpoint(entity) if seam is None else 2 * centre(entity) - seam
    return centre(entity)


def pick(model, method, args):
    history = model.history
    if method in ("pickedgefromid", "pickedgefrompoint"):
        _picked_edge(model, method, args)
    elif method in ("pickwireendpointfromid", "pickwireendpointfrompoint"):
        _wire_endpoint(model, method, args)
    elif method in ("picksolidedgechainfromid", "pickdanglingedgechainfromid", "pickfacechainfromid"):
        _chain(model, method, args)
    elif method == "pickfacefrompoint":
        key, index, _ = _entity(model, method, args, "Face")
        history.faces.append((key, index))
    elif method == "pickedgefrompickedpoints":
        history.edges.append(EdgePick(np.asarray([history.points[int(i)] for i in args])))
    elif method == "snaplastpointtodrawplane":
        if not history.points:
            return
        point = model.frame.relative(history.points[-1])
        point[2] = 0
        history.points[-1] = model.frame.point(point)
    elif method == "meanlasttwopoints":
        a, b = history.points[-2:]
        del history.points[-2:]
        history._new_point((a + b) / 2)
    elif method in ("meanpoint", "meanedge"):
        indices = [int(i) for i in args[0].split(",")]
        if method == "meanpoint":
            history._new_point(np.mean([history.points[i] for i in indices], axis=0))
        else:
            # A CST mean edge starts at the average upper corner of the
            # per-edge bounds. Oppositely picked parallel edges do not cancel.
            mean = np.mean([np.sort(history.edges[i].points, axis=0)[::-1] for i in indices], axis=0)
            history.edges.append(EdgePick(mean))
    elif method == "moveedgeinplane":
        index = int(args[0])
        points = history.edges[index].points
        direction = occ.unit(np.cross(points[1] - points[0], normal(model.selected_faces()[-1])))
        value = EdgePick(points + direction * model.length(args[1]))
        if args[2].lower() in ("true", "1"):
            history.edges.append(value)
        else:
            history.edges[index] = value
    elif method in ("movepoint", "moveedge"):
        items = history.points if method == "movepoint" else history.edges
        index = int(args[0])
        delta = model.frame.axes @ history.point(args[1:4], local=False)
        value = items[index] + delta if method == "movepoint" else EdgePick(items[index].points + delta)
        if args[4].lower() in ("true", "1"):
            items.append(value)
        else:
            items[index] = value
    elif method in ("deletepoint", "deleteface", "deleteedge"):
        items = {"deletepoint": history.points, "deleteface": history.faces, "deleteedge": history.edges}
        del items[method][int(args[0])]
    elif method == "forcenextpick":
        # Interactive selection flag, with no effect on a recorded pick.
        return
    elif method in ("changefaceid", "changeedgeid", "changevertexid"):
        # Version-specific CST migration records apply only in that modeler version.
        if history.project.version.startswith(args[2]):
            kind = method[6:-2] + ("s" if method != "changevertexid" else "")
            table = getattr(model.body(args[0]), kind if kind != "vertex" else "vertices")
            for pair in args[1].split(","):
                old, new = map(int, pair.split("-"))
                if new in table:
                    table[old] = table[new]
    elif any(
        token in method
        for token in ("endpoint", "midpoint", "centerpoint", "circlecenter", "circlepoint", "spherepoint")
    ):
        history._new_point(_point(model, method, args))
    else:
        raise ValueError(f"Unsupported CST pick command {method}")
