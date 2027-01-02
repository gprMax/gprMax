"""CST sheet repairs using selected faces and the free edges of an opening."""

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCP.GeomAbs import GeomAbs_Line

from gprMax.cad import occ

from .coordinates import BRICK_EDGES
from .edge_picks import BlendedSheet
from .topology import Body, centre, distance, endpoints


def _incident(face, edge):
    return any(edge.IsSame(e) for e in occ.parts(face, "Edge"))


def _combine_faces(shape, parents):
    """Reserve each parent's full ID range in the order it was picked."""
    result = Body(shape)
    df = de = dv = 0
    for parent in parents:
        part = parent.subset(shape)
        result.faces.update((i + df, f) for i, f in part.faces.items())
        result.edges.update((i + de, e) for i, e in part.edges.items())
        limit = parent.id_limit("vertices")
        result.vertices.update((i + dv, v) for i, v in part.vertices.items() if i <= limit)
        result.align_u.update((i + df, u) for i, u in part.align_u.items())
        result.loops.update((i + df, tuple(j + dv for j in loop)) for i, loop in part.loops.items())
        result.rims.update((i + de, (j + dv, point)) for i, (j, point) in part.rims.items())
        result.edge_faces.update((i + de, j + df) for i, j in part.edge_faces.items())
        df += parent.id_limit("faces")
        de += parent.id_limit("edges")
        dv += limit
    return result


def copy_faces(model):
    """Keep complete volume boundaries, including cavities, in a face copy."""
    faces = model.selected_faces()
    parents = [model.body(key) for key in dict(model.history.faces)]
    remaining = {hash(f): f for f in faces}
    solids = []
    for parent in parents:
        for solid in occ.parts(parent.shape, "Solid"):
            boundary = list(occ.parts(solid, "Face"))
            if all(hash(f) in remaining and remaining[hash(f)].IsSame(f) for f in boundary):
                solids.append(solid)
                for f in boundary:
                    del remaining[hash(f)]
    shape = occ.compound([*solids, *remaining.values()])
    if len(parents) != 1:
        return _combine_faces(shape, parents)
    # Even an isolated copy of face 6 keeps face 6 and its original edge
    # and vertex IDs. The order of the picks does not renumber the copy.
    parent = parents[0]
    result = parent.subset(shape)
    if not solids:
        result.blended_sheet = BlendedSheet.selection(parent, faces)
        result.sheet = parent.sheet
    elif len(faces) == sum(1 for _ in occ.parts(parent.shape, "Face")):
        result.block = parent.block
        result.brick_order = parent.brick_order
        result.edge_feature = parent.edge_feature
        result.local_edits = parent.local_edits
        result.mirrored_odd_edit = parent.mirrored_odd_edit
    return result


def _selection(model, name=None):
    picks = model.history.edges
    if not picks or not picks[0].solid:
        raise ValueError("Expected picked CST solid edges")
    key = model.history.key(name) if name else picks[0].solid
    if any(pick.solid != key for pick in picks):
        raise ValueError("Pick edges of a single CST body for repair")
    body = model.body(key)
    edges = [body.find("Edge", pick.index) for pick in picks]
    return key, body, edges


def split_edge(model, args):
    """Split a free edge. A selected start vertex does not reverse CST's numbering."""
    if len(args) > 1 or len(model.history.points) != 1 or len(model.history.edges) != 1:
        raise ValueError("CST edge split needs one picked edge and one point")
    key, body, (edge,) = _selection(model, args[0] if args else None)
    if sum(_incident(f, edge) for f in occ.parts(body.shape, "Face")) != 1:
        raise ValueError("Only free CST edges can be split")
    point = model.history.points[0]
    if distance(edge, point) > occ.TOL or np.min(np.linalg.norm(endpoints(edge) - point, axis=1)) <= occ.TOL:
        raise ValueError("The picked point must be in the interior of the selected edge")
    builder = occ.boolean("split", body.shape, [BRepBuilderAPI_MakeVertex(occ.point(point)).Vertex()])
    result = body.modified(builder)
    modified = list(builder.Modified(edge))
    pieces = [e for e in occ.parts(result.shape, "Edge") if any(e.IsSame(item) for item in modified)]
    if len(pieces) != 2:
        raise ValueError("The point did not split the selected edge")
    vid = body.id_limit("vertices") + 1
    eid = body.id_limit("edges") + 1
    if body.sheet_axis is not None:
        result.vertices = {i: v for i, v in result.vertices.items() if i < vid}
    result.vertices[vid] = next(v for v in occ.parts(pieces[0], "Vertex") if distance(v, point) <= occ.TOL)
    # On a rectangular sheet or a brick opening, the first segment
    # retains the edge number. The other follows the last reserved ID.
    index = model.history.edges[0].index
    if 1 <= index <= len(BRICK_EDGES):
        a, b = BRICK_EDGES[index - 1]
        if a in body.vertices and b in body.vertices:
            start, end = centre(body.vertices[a]), centre(body.vertices[b])
            for first, second in (pieces, pieces[::-1]):
                if distance(first, start) <= occ.TOL and distance(second, end) <= occ.TOL:
                    result.edges[index], result.edges[eid] = first, second
                    break
    model.update(key, result)
    model.history.clear()


def open_faces(model, method, args):
    """Unhook opens a volume, unlike RemoveSelectedFaces which heals it."""
    selected = {}
    if method == "deletefacesforselectededge":
        (name,) = args
        key, body, edges = _selection(model, name)
        selected[key] = [f for f in occ.parts(body.shape, "Face") if any(_incident(f, e) for e in edges)]
    elif args or not model.history.faces:
        raise ValueError(f"CST {method} requires picked faces")
    else:
        for key in dict(model.history.faces):
            selected[key] = model.selected_faces(key)

    for key, picks in selected.items():
        body = model.body(key)
        faces = []
        for face in occ.parts(body.shape, "Face"):
            if not any(face.IsSame(pick) for pick in picks):
                faces.append(face)
            elif method == "reverseselectedfaces":
                faces.append(face.Reversed())
        if faces:
            result = body.subset(occ.compound(faces))
            if method != "reverseselectedfaces":
                result.blended_sheet = BlendedSheet.selection(body, faces)
            else:
                result.sheet = body.sheet
            model.update(key, result)
        else:
            model.history.delete(key)
    model.history.clear()


def _patch(edges, method):
    if method == "coverselectededges" and len(edges) != 2:
        loop = BRepBuilderAPI_MakeWire()
        loop.Add(occ.shape_list(edges))
        if not loop.IsDone() or len(list(occ.parts(loop.Wire(), "Edge"))) != len(edges):
            raise ValueError("CoverSelectedEdges needs one connected boundary")
        return occ.face(loop.Wire())
    if len(edges) != 2:
        raise ValueError(f"CST {method} needs two edges")
    first, second = edges
    a, b = endpoints(first), endpoints(second)
    distances = np.linalg.norm(a[:, None] - b, axis=2)
    i, j = np.unravel_index(distances.argmin(), (2, 2))
    connected = distances[i, j] <= occ.TOL
    if method == "sweepselectedconnectededges":
        if not connected:
            raise ValueError("CST edge sweep needs two connected edges")
        if BRepAdaptor_Curve(second).GetType() == GeomAbs_Line:
            return occ.extrude(first, b[1 - j] - b[j])
        path = occ.cast(second.Reversed(), "Edge") if j else second
        return occ.sweep(first, occ.wire([path]))
    if method == "coverselectededges" and not connected:
        # Cover on two disjoint open sides of a hole has no effect in CST.
        return None
    if method == "loftselectededges" and connected:
        raise ValueError("CST edge loft needs distinct sections")
    if all(BRepAdaptor_Curve(edge).GetType() == GeomAbs_Line for edge in edges):
        if connected:
            return occ.face(occ.polygon([a[1 - i], a[i], b[1 - j]]))
        if distances.trace() > np.fliplr(distances).trace():
            b = b[::-1]
        if abs(np.cross(a[1] - a[0], b[0] - a[0]) @ (b[1] - a[0])) <= occ.TOL:
            return occ.face(occ.polygon([a[0], a[1], b[1], b[0]]))
    return occ.loft([occ.wire([edge]) for edge in edges], solid=False, ruled=True)


def close_edges(model, method, args):
    """Fill an opening, making a volume only when the boundary closes."""
    key, body, edges = _selection(model)
    if method == "loftselectededges":
        if len(args) != 6 or any(args[i].lower() != "none" for i in (0, 3)):
            raise ValueError("CST edge loft currently requires unconstrained sections")
    elif args:
        raise ValueError(f"Unexpected arguments for CST {method}")
    faces = list(occ.parts(body.shape, "Face"))
    if method == "coverselectededges" and any(all(_incident(f, e) for e in edges) for f in faces):
        model.history.clear()
        return
    if occ.dimension(body.shape) != 2 or any(sum(_incident(f, e) for f in faces) != 1 for e in edges):
        raise ValueError("CST repair needs free boundary edges of a sheet")
    patch = _patch(edges, method)
    if patch is not None:
        sewing = BRepBuilderAPI_Sewing()
        shape = occ.sew_faces([*faces, *occ.parts(patch, "Face")], allow_open=True, sewing=sewing)
        result = body.subset(shape, sewing.ModifiedSubShape)
        new = [f for f in occ.parts(shape, "Face") if not any(f.IsSame(old) for old in result.faces.values())]
        if len(new) == 1:
            result.faces[body.id_limit("faces") + 1] = new[0]
        model.update(key, result)
    model.history.clear()
