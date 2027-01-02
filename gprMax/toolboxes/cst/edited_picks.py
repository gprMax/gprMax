"""CST 2024.5 vertex and circle references after a local face modification.

The legacy Solid commands keep the vertex IDs. LocalModification rebuilds
the vertex list even if no faces or edges have disappeared. A subsequent
modification can traverse the same shell from the opposite side.
"""

from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Circle

from gprMax.cad import occ

from .topology import centre, circle

_FIRST = (1, 6, 5, 2, 8, 3, 7, 4)
_MIRRORED_FIRST = (6, 1, 2, 5, 3, 8, 4, 7)
# An odd-numbered local edit of a reflected brick changes the starting
# loop for subsequent even edits. The traversal direction on that loop
# depends on handedness at the current edit. Measured through six edits.
_EVEN = {
    (False, False): (5, 6, 7, 8, 1, 2, 3, 4),
    (False, True): (6, 5, 8, 7, 2, 1, 4, 3),
    (True, False): (1, 2, 3, 4, 7, 6, 5, 8),
    (True, True): (2, 1, 4, 3, 7, 6, 5, 8),
}


def _renumber(body, order):
    ids = {old: i for i, old in enumerate(order, 1)}
    body.vertices = {new: body.vertices[old] for old, new in ids.items()}
    body.loops = {n: tuple(ids[v] for v in loop) for n, loop in body.loops.items() if all(v in ids for v in loop)}
    body.rims = {edge: (ids[v], point) for edge, (v, point) in body.rims.items() if v in ids}


def _round(body, before, selected):
    """The new seam on a rebuilt intersection is opposite the original u direction."""
    count = len(body.edges)
    if count not in (2, 4) or 3 not in before.align_u or set(body.edges) != set(range(1, count + 1)):
        return False
    if set(body.faces) != ({1, 2, 3, 4} if count == 4 else {1, 2, 3}):
        return False
    curves = [BRepAdaptor_Curve(occ.cast(edge, "Edge")) for edge in body.edges.values()]
    if any(c.GetType() != GeomAbs_Circle or not c.IsClosed() for c in curves):
        return False
    original = occ.unit(before.align_u[3])
    flipped = body.local_edits % 2
    ids = ((4, 1, 3, 2) if count == 4 else (2, 1)) if flipped else range(1, count + 1)
    body.vertices = {}
    body.rims = {}
    for i, vid in enumerate(ids, 1):
        edge = body.edges[i]
        cap = 1 if i <= count // 2 else 3
        side = 2 if count == 2 or i % 2 else 4
        if cap in selected or side in selected:
            direction = -original
        elif i in before.rims:
            direction = occ.unit(before.rims[i][1] - centre(before.edges[i]))
        else:
            direction = original
        body.vertices[vid] = next(occ.parts(edge, "Vertex"))
        body.rims[i] = (vid, centre(edge) + circle(edge).Radius() * direction)
    return True


def _bore(body, before):
    """Straight through hole cut by a cylinder longer than the original brick."""
    if set(body.faces) != set(range(4, 11)) or set(body.rims) != {15, 16} or len(body.vertices) != 10:
        return
    if before.local_edits == 0:
        # Two IDs were reserved for the two vertices of the cutting cylinder.
        if set(body.vertices) != set(range(3, 13)):
            return
        order = tuple(i + 2 for i in _FIRST) + (11, 12)
    elif before.local_edits % 2:
        order = (9, 10) + tuple(_FIRST.index(i) + 1 for i in range(1, 9))
    else:
        order = tuple(i + 2 for i in _FIRST) + (1, 2)
    _renumber(body, order)


def apply(body, before, selected, local):
    body.local_edits = before.local_edits + int(local)
    if body.block and not body.block.edits:
        body.brick_order = before.brick_order
        body.mirrored_odd_edit = before.mirrored_odd_edit
        if local:
            mirrored = before.block.mirrored
            if body.local_edits % 2:
                body.mirrored_odd_edit |= mirrored
                body.brick_order = _MIRRORED_FIRST if mirrored else _FIRST
            else:
                body.brick_order = _EVEN[body.mirrored_odd_edit, mirrored]
        if body.brick_order:
            _renumber(body, body.brick_order)
    elif not _round(body, before, selected) and local:
        _bore(body, before)
