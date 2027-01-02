"""Split the two selected curve items and retain CST's sparse pick IDs."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Ellipse
from OCP.TopAbs import TopAbs_REVERSED

from gprMax.cad import occ

from .profiles import Curve
from .topology import distance, endpoints


def _as_item(item):
    """The quadratic B-spline spans have a single CST edge ID before the first cut."""
    if item.source not in ("spline", "spline3d") or len(item.edges) == 1:
        return item
    from OCP.GeomConvert import GeomConvert_CompCurveToBSplineCurve

    spline = GeomConvert_CompCurveToBSplineCurve()
    for edge in item.edges:
        data = occ.BRep_Tool.Curve_s(edge, 0.0, 0.0)
        if edge.Orientation() == TopAbs_REVERSED:
            data = data.Reversed()
        if not spline.Add(data, occ.TOL, True, False):
            raise ValueError("Could not join the spans of a CST spline for trimming")
    return Curve([BRepBuilderAPI_MakeEdge(spline.BSplineCurve()).Edge()])


def _split_edges(item, other):
    shape = occ.compound(item.edges)
    tool = occ.compound(other.edges)
    split = occ.boolean("split", shape, [tool])
    pieces = []
    for edge in item.edges:
        parts = [occ.cast(p, "Edge") for p in split.Modified(edge)]
        if not parts:
            pieces.append([edge])
            continue
        parts.sort(key=lambda part: BRepAdaptor_Curve(part).FirstParameter())
        if edge.Orientation() == TopAbs_REVERSED:
            parts.reverse()
        pieces.append([occ.cast(p.Oriented(edge.Orientation()), "Edge") for p in parts])
    return pieces, tool


def _conic(edge, parts, tool):
    """A closed circle or ellipse has no persistent vertex at its CAD seam."""
    data = occ.BRep_Tool.Curve_s(edge, 0.0, 0.0)
    angles = [BRepAdaptor_Curve(part).FirstParameter() for part in parts]
    if distance(tool, endpoints(edge)[0]) > occ.TOL:
        angles = angles[1:]
    if not angles:
        return Curve([edge])
    arcs = []
    for a, b in zip(angles, angles[1:] + [angles[0] + 2 * math.pi]):
        arcs.append(BRepBuilderAPI_MakeEdge(data, a, b).Edge())
    return Curve(
        arcs,
        edited=True,
        edge_ids={i + 1: i for i in range(len(arcs))},
        vertex_ids={i + 1: (i, 0) for i in range(len(arcs))},
    )


def _split(item, other):
    if item.edited and item.edge_ids is None:
        raise ValueError("CST trim needs known segment IDs")
    pieces, tool = _split_edges(item, other)
    closed = np.linalg.norm(np.subtract(*item.ends())) <= occ.TOL
    if (
        closed
        and len(item.edges) == 1
        and BRepAdaptor_Curve(item.edges[0]).GetType() in (GeomAbs_Circle, GeomAbs_Ellipse)
    ):
        return _conic(item.edges[0], pieces[0], tool)
    offsets = np.cumsum([0] + list(map(len, pieces))).tolist()
    if item.edge_ids is None:
        edges = {i + 1: i for i in range(len(pieces))}
        vertices = {eid: (index, 0) for eid, index in edges.items()}
        if not closed:
            vertices[len(pieces) + 1] = (len(pieces) - 1, 1)
    else:
        edges, vertices = item.edge_ids, item.vertex_ids
    # The original ID stays with the leading portion and the original
    # endpoint IDs continue to identify the two outermost vertices.
    edge_ids = {key: offsets[i] for key, i in edges.items()}
    vertex_ids = {key: (offsets[i + side] - side, side) for key, (i, side) in vertices.items()}
    next_edge = max(edge_ids) + 1
    next_vertex = max(vertex_ids) + 1
    order = [i for i, part in enumerate(pieces) if len(part) > 1]
    # On an open item CST allocates the new IDs from the last cut back
    # to the first. Closed loops start on the side nearest their seam.
    if not closed or (order and order[0] > len(pieces) - order[-1]):
        order.reverse()
    for i in order:
        ids = range(offsets[i] + 1, offsets[i + 1])
        for j in ids if closed else reversed(ids):
            edge_ids[next_edge] = j
            vertex_ids[next_vertex] = (j, 0)
            next_edge += 1
            next_vertex += 1
    return Curve([e for group in pieces for e in group], edited=True, edge_ids=edge_ids, vertex_ids=vertex_ids)


def trim(items, p):
    """Split both items before deleting any segments from either one."""
    folder = p.text("curve") + ":"
    keys = [folder + p.text("curveitem" + suffix) for suffix in ("1", "2")]
    if "trim" not in p.fields or keys[0] == keys[1] or not all(key in items for key in keys):
        raise ValueError("TrimCurves requires two distinct items from the same curve and a Trim command")
    a, b = (_as_item(items[key]) for key in keys)
    parts = [_split(a, b), _split(b, a)]
    for i, part in enumerate(parts, 1):
        ids = p.text("deleteedges" + str(i)).strip()
        if ids:
            numbers = [int(token) for token in ids.split(",")]
            if any(num < 1 for num in numbers) or len(set(numbers)) != len(numbers):
                raise ValueError("TrimCurves requires distinct positive edge IDs for each curve item")
            for number in numbers:
                part.remove_segment(number)
    for key, part in zip(keys, parts):
        if part.edges:
            items[key] = part
        else:
            del items[key]
