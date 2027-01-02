"""Edit CST curve items while retaining their identities for later commands."""

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAbs import GeomAbs_Line
from scipy.spatial import cKDTree

from gprMax.cad import occ

from .coordinates import BRICK_EDGES, BRICK_LOOPS
from .topology import centre, endpoints


def _segment(items, p, suffix):
    key = p.text("curve") + ":" + p.text("curveitem" + suffix)
    item = items[key]
    edge = p.integer("edgeid" + suffix)
    vertex = p.integer("vertexid" + suffix)
    if item.edited and item.edge_ids is None:
        raise ValueError(f"Unresolved IDs on trimmed CST curve {key}. Use a final STEP export.")
    index = item.edge_index(edge)
    segment = item.edges[index]
    if BRepAdaptor_Curve(segment).GetType() != GeomAbs_Line:
        raise ValueError("A CST blend or chamfer between curved segments needs a STEP export")
    points = endpoints(segment)
    delta = np.linalg.norm(points - item.vertex(vertex), axis=1)
    if delta.min() > occ.TOL:
        raise ValueError(f"Vertex {vertex} does not belong to CST curve edge {key} {edge}")
    return item, index, int(delta.argmin()), points


def _renumber(item, selected):
    """After a closed loop is opened, CST starts at the first untouched edge."""
    item.edge_ids = item.vertex_ids = None
    if item.edited or any(part is not item for part, *_ in selected):
        return
    n = len(item.edges)
    by_side = {side: i for _, i, side, _ in selected}
    if len(by_side) != 2 or by_side[0] != (by_side[1] + 1) % n:
        return
    a, b = by_side[1], by_side[0]
    if np.linalg.norm(np.subtract(*item.ends())) <= occ.TOL:
        order = [(b + 1 + i) % n for i in range(n)]
        vertices = [(i, 0) for i in order[:-1]] + [(a, 1), (b, 0)]
    elif a == 0 and n == 3:
        order = [0, 2, 1]
        vertices = [(0, 0), (0, 1), (2, 1), (2, 0), (1, 0)]
    elif a + 1 <= n // 2 and n - b >= 3:
        order = [*range(b), *range(b + 1, n), b]
        vertices = [(i, 0) for i in order[:-1]]
        vertices.insert(b, (a, 1))
        vertices.extend([(n - 1, 1), (b, 0)])
    else:
        return
    item.edge_ids = dict(enumerate(order, 1))
    item.vertex_ids = dict(enumerate(vertices, 1))


def corner(items, method, p):
    """Trim two adjacent segments and insert their common line or circular arc."""
    radius = p.length("width" if method == "chamfercurve" else "radius")
    selected = [_segment(items, p, suffix) for suffix in ("1", "2")]
    vertices = np.array([points[side] for _, _, side, points in selected])
    if np.linalg.norm(vertices[0] - vertices[1]) > occ.TOL or radius <= occ.TOL:
        raise ValueError("CST curve corners need connected edges and a positive width or radius")
    origin = vertices.mean(axis=0)
    rays = np.array([points[1 - side] - origin for _, _, side, points in selected])
    lengths = np.linalg.norm(rays, axis=1)
    u, v = rays / lengths[:, None]
    if np.linalg.norm(np.cross(u, v)) < 1e-10:
        raise ValueError("CST curve corner requires two non-collinear segments")
    # CST Width and Radius give the same tangent points even at an
    # oblique corner. A chamfer joins them with a straight chord.
    half = np.arccos(np.clip(u @ v, -1, 1)) / 2
    trim = radius / np.tan(half)
    if trim <= occ.TOL or (lengths - trim <= occ.TOL).any():
        raise ValueError("CST curve corner would erase an entire edge")
    a, b = origin + np.array([u, v]) * trim
    _renumber(selected[0][0], selected)
    if selected[1][0] is not selected[0][0]:
        _renumber(selected[1][0], selected)
    for (item, index, side, points), point in zip(selected, (a, b)):
        points[side] = point
        item.edges[index] = occ.line(*points)
        item.edited = True
    if method == "chamfercurve":
        return occ.line(a, b)
    bisector = occ.unit(u + v)
    mid = origin + bisector * radius * (1 / np.sin(half) - 1)
    arc = GC_MakeArcOfCircle(occ.point(a), occ.point(mid), occ.point(b))
    return BRepBuilderAPI_MakeEdge(arc.Value()).Edge()


def from_edges(model, p, key):
    """Copy the selected model edges without consuming their source solids."""
    from .profiles import Curve, _join

    refs = [(model.history.key(args[0]), int(args[1])) for key, args in p.calls if key == "addedge"]
    picks = {(e.solid, e.index): e for e in model.history.edges if e.solid is not None}
    if not refs:
        refs = list(picks)
    if not refs or len(set(refs)) != len(refs):
        raise ValueError("CST EdgeCurve needs distinct selected edges")
    edges = []
    for name, index in refs:
        body = model.body(name)
        model.recover(name, "Edge", index)
        edge = occ.cast(body.find("Edge", index), "Edge")
        # Copy the source edge's own sense. The vertex the user happened
        # to pick first does not reverse a brick's underlying edge.
        if body.loops == dict(enumerate(BRICK_LOOPS, 1)) and 1 <= index <= len(BRICK_EDGES):
            first = centre(body.vertices[BRICK_EDGES[index - 1][0]])
        else:
            first = endpoints(edge)[0]
        if np.linalg.norm(first - endpoints(edge)[0]) > occ.TOL:
            edge = occ.cast(edge.Reversed(), "Edge")
        edges.append(edge)
    model.history.clear()
    curve = _join(key, [(key, Curve([edge])) for edge in edges])[0]
    curve.source = "edgecurve"
    curve.edge_ids, curve.vertex_ids = {}, {}
    # Each addition shifts incoming IDs by the preceding maximum. The
    # first occurrence owns a shared vertex even when the chain is reversed.
    positions = {hash(edge): i for i, edge in enumerate(curve.edges)}
    joined = cKDTree(np.array([endpoints(edge) for edge in curve.edges]).reshape(-1, 3))
    sources, used = {}, set()
    last_edge = last_vertex = 0
    for (name, index), edge in zip(refs, edges):
        if index <= 0:
            # A coordinate-only pick has no known CST identifier. Do not
            # infer subsequent IDs from an internal negative placeholder.
            break
        last_edge += index
        curve.edge_ids[last_edge] = positions[hash(edge)]
        if name not in sources:
            vertices = {n: centre(v) for n, v in model.body(name).vertices.items() if n > 0}
            sources[name] = list(vertices), cKDTree(np.array(list(vertices.values())).reshape(-1, 3))
        numbers, tree = sources[name]
        offset = last_vertex
        for pt in endpoints(edge):
            vertex = min(joined.query_ball_point(pt, occ.TOL))
            if vertex in used:
                continue
            hits = tree.query_ball_point(pt, occ.TOL)
            if hits:
                used.add(vertex)
                num = offset + numbers[min(hits)]
                curve.vertex_ids[num] = divmod(vertex, 2)
                last_vertex = max(last_vertex, num)
    return curve
