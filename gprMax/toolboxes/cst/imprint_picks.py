"""CST references on complete footprints and bands produced by Solid.Imprint."""

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Ellipse

from gprMax.cad import occ

from .axial import section_seam
from .topology import centre, normal

_TOL = 10 * occ.TOL


def _cylinder(body):
    return (
        body.faces.keys() == {1, 2, 3}
        and body.edges.keys() == {1, 2}
        and 1 in body.vertices
        and BRepAdaptor_Surface(body.faces[2]).GetType() == GeomAbs_Cylinder
    )


def _rim(result, edge, cylinder, plane, eid, vid):
    """A coincident cap retains its seam. Cutting the barrel creates a new one."""
    origin = centre(edge)
    radial = centre(cylinder.vertices[1]) - centre(cylinder.edges[1])
    if not any(np.linalg.norm(origin - centre(e)) < _TOL for e in cylinder.edges.values()):
        direction = occ.unit(centre(cylinder.faces[3]) - centre(cylinder.faces[1]))
        if abs(direction @ normal(plane)) < 1e-10:
            return
        radial = section_seam(radial, direction, normal(plane))
    result.edges[eid] = edge
    result.vertices[vid] = next(occ.parts(edge, "Vertex"))
    result.rims[eid] = (vid, origin + radial)


def _closed_rim(edge):
    curve = BRepAdaptor_Curve(edge)
    return curve.IsClosed() and curve.GetType() in (GeomAbs_Circle, GeomAbs_Ellipse)


def _bands(result, target, tool, pieces):
    """CST visits outside bands in cutter face order and numbers rims in reverse."""
    if len(pieces) not in (2, 3):
        return
    outside, inside = {}, []
    rings = {}
    for band in pieces:
        external = None
        for edge in occ.parts(band, "Edge"):
            if not _closed_rim(edge) or any(edge.IsSame(old) for old in result.edges.values()):
                continue
            delta = centre(edge)
            planes = [i for i, f in tool.faces.items() if abs((delta - centre(f)) @ normal(f)) < _TOL]
            if len(planes) != 1:
                return
            i = planes[0]
            rings[i] = edge
            if (centre(band) - delta) @ normal(tool.faces[i]) > _TOL:
                external = i
        if external is None:
            inside.append(band)
        else:
            outside[external] = band
    if len(inside) != 1 or len(outside) + 1 != len(pieces) or outside.keys() != rings.keys():
        return
    numbers = (8, 10, 11)
    for fid, band in zip(numbers, [outside[i] for i in sorted(outside)] + inside):
        result.faces[fid] = band
    for j, i in enumerate(sorted(rings, reverse=True)):
        _rim(result, rings[i], target, tool.faces[i], 15 + j, 11 + j)


def _rectangle(result, face, tool, eid, vid):
    """Match the oriented section of a brick or a rectangular sheet."""
    edges = list(occ.parts(face, "Edge"))
    vertices = list(occ.parts(face, "Vertex"))
    if len(edges) != 4 or len(vertices) != 4:
        return
    if tool.sheet_axis is not None:
        points = [centre(tool.vertices[i]) for i in range(1, 5)]
    elif tool.block is not None:
        base = tool.block
        # Start along the lower-numbered transverse axis on the low
        # side of the other. The clipped corners must form a full loop.
        axis = int(np.argmax(abs(normal(face) @ base.basis)))
        u, v = np.delete(np.eye(3), axis, axis=0)
        corners = base.local(np.array([centre(vertex) for vertex in vertices]))
        points = []
        for corner in (0 * u, u, u + v, v):
            residual = np.delete(corners - corner * base.size, axis, axis=1)
            matches = corners[np.linalg.norm(residual, axis=1) < _TOL]
            if len(matches) != 1:
                return
            points.append(base.world(matches[0]))
    else:
        return
    if np.cross(points[1] - points[0], points[3] - points[0]) @ normal(face) < 0:
        points = [points[1], points[0], points[3], points[2]]
    for j, point in enumerate(points):
        mid = (point + points[(j + 1) % 4]) / 2
        result.vertices[vid + j] = min(vertices, key=lambda v: np.linalg.norm(centre(v) - point))
        result.edges[eid + j] = min(edges, key=lambda e: np.linalg.norm(centre(e) - mid))


def assign(result, target, tool, builder):
    """Only assign new IDs after matching the complete subdivision pattern."""
    present = list(occ.parts(result.shape, "Face"))
    divided = {}
    for i, old in target.faces.items():
        changed = list(builder.Modified(old))
        if len(changed) > 1:
            faces = [f for f in present if any(f.IsSame(piece) for piece in changed)]
            if len(faces) != len(changed):
                return
            divided[i] = faces
    if not divided:
        return
    if _cylinder(target) and tool.block and not tool.block.edits and divided.keys() == {2}:
        _bands(result, target, tool, divided[2])
        return
    if target.sheet_axis is None and (not target.block or target.block.edits):
        return
    disk = tool.faces.keys() == {3} and tool.edges.keys() == {1} and 1 in tool.vertices
    circular = disk or _cylinder(tool)
    if not circular and tool.sheet_axis is None and not (target.sheet_axis is not None and tool.block):
        return
    pairs = {}
    for i, faces in divided.items():
        # Identify the surrounding face by its hole, even when the stamp
        # occupies most of the original face.
        loops = {len(list(occ.parts(f, "Wire"))): f for f in faces}
        if len(faces) != 2 or loops.keys() != {1, 2}:
            return
        patch = loops[1]
        edges = list(occ.parts(patch, "Edge"))
        if circular and (len(edges) != 1 or not _closed_rim(edges[0])):
            return
        pairs[i] = loops[2], patch, edges[0]
    df = tool.id_limit("faces")
    first = target.id_limit("faces") + df + 1
    eid = target.id_limit("edges") + tool.id_limit("edges") + 1
    vid = target.id_limit("vertices") + tool.id_limit("vertices") + 1
    for j, i in enumerate(sorted(pairs)):
        outer, patch, edge = pairs[i]
        result.faces[i + df] = outer
        result.faces[first + j] = patch
        if i in target.align_u:
            result.align_u[i + df] = result.align_u[first + j] = target.align_u[i]
        if circular:
            _rim(result, edge, tool, patch, eid + j, vid + j)
        elif len(pairs) == 1:
            _rectangle(result, patch, tool, eid, vid)
