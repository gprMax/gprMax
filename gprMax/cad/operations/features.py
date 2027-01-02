"""Local modelling operations with OCCT history for subsequent selections."""

import math

import numpy as np
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
from OCP.GeomAbs import GeomAbs_Intersection

from .. import occ
from ..topology import centre, endpoints


def _corner_cut(shape, edge, face, distance, angle, fillet):
    """Trim a rectangular prism when the edge treatment consumes a whole face."""

    faces = list(occ.parts(shape, "Face"))
    if len(faces) != 6 or len(list(occ.parts(shape, "Vertex"))) != 8:
        return None
    adjacent = [f for f in faces if any(e.IsSame(edge) for e in occ.parts(f, "Edge"))]
    if len(adjacent) != 2:
        return None
    if face is not None and face.IsSame(adjacent[1]):
        adjacent.reverse()
    try:
        u, v = [-occ.plane_normal(f) for f in adjacent]
        a, b = endpoints(edge)
        w = occ.unit(b - a)
        basis = np.array([u, v, w])
        if not np.allclose(basis @ basis.T, np.eye(3), atol=1e-10):
            return None
        if any(np.max(np.abs(basis @ occ.plane_normal(f))) < 1 - 1e-10 for f in faces):
            return None
    except ValueError:
        return None
    # Distance lies on the reference face, along the other inward normal.
    x = distance if fillet else distance * math.tan(math.radians(angle))
    y = distance
    vertices = np.array([centre(vertex) for vertex in occ.parts(shape, "Vertex")])
    spans = (vertices - a) @ basis.T
    if np.min(spans) < -occ.TOL:
        return None
    # Allow for rounded input angles at the limiting chamfer.
    if fillet and np.any(spans.max(axis=0)[:2] < distance - occ.TOL):
        return None
    end = a + x * u + y * v
    points = [a, a + x * u, end, a + y * v] if fillet else [a, a + x * u, a + y * v]
    cutter = occ.extrude(occ.face(occ.polygon(points)), b - a)
    if fillet:
        cylinder = occ.cylinder(end, end + (b - a), distance)
        cutter = occ.boolean("subtract", cutter, [cylinder]).Shape()
        # Only the piece touching the selected corner belongs to the fillet.
        if len(list(occ.parts(cutter, "Solid"))) != 1:
            return None
    return occ.boolean("subtract", shape, [cutter])


def rounded(shape, edges, distance, *, fillet=True, angle=45.0, reference=None, switch=False):
    """Apply an entire set of picked edges in one kernel operation."""

    builder = (BRepFilletAPI_MakeFillet if fillet else BRepFilletAPI_MakeChamfer)(shape)
    face = None
    if not edges or not np.isfinite(distance) or distance <= 0:
        raise ValueError("Expected edges and a positive distance")
    for edge in edges:
        edge = occ.cast(edge, "Edge")
        if fillet:
            builder.Add(distance, edge)
        elif angle == 45:
            builder.Add(distance, edge)
        else:
            face = reference
            adjacent = [f for f in occ.parts(shape, "Face") if any(e.IsSame(edge) for e in occ.parts(f, "Edge"))]
            if face is None or len(adjacent) != 2 or not any(face.IsSame(f) for f in adjacent):
                raise ValueError("An angled chamfer needs an adjacent reference face")
            if switch:
                face = next(f for f in adjacent if not f.IsSame(face))
            builder.AddDA(distance, math.radians(angle), edge, occ.cast(face, "Face"))
    builder.Build()
    if not builder.IsDone() and len(edges) == 1:
        fallback = _corner_cut(shape, edge, face, distance, angle, fillet)
        if fallback is not None:
            builder = fallback
    if not builder.IsDone():
        operation = "blend" if fillet else "chamfer"
        raise ValueError(f"Open CASCADE could not construct the {operation} on the selected edges")
    occ.built(builder, "blend" if fillet else "chamfer")
    return builder


def shell(shape, faces, thickness):
    """Hollow a solid while keeping any selected openings in their own planes."""
    offset = None
    if len(faces) == 2:
        # At a change of slope each pair of walls can acquire a different
        # mitre position. The general offset builder can lose a corner even
        # when the resulting topology passes the kernel's validity check.
        from .sections import planar_wall_offset

        offset = planar_wall_offset(shape, faces, thickness)
    if offset is None:
        builder = BRepOffsetAPI_MakeThickSolid()
        builder.MakeThickSolidByJoin(shape, occ.shape_list(faces), thickness, occ.TOL, Join=GeomAbs_Intersection)
        if not builder.IsDone():
            raise ValueError("CAD shell failed to offset the selected walls")
        offset = occ.check(builder.Shape(), "shell", (3,))
        if faces:
            return offset
    # A closed OCCT offset and the section construction both give the
    # offset solid. Subtraction leaves the wall and the requested openings.
    if occ.properties(offset)[0] < 0:
        offset = offset.Reversed()
    outer, inner = (shape, offset) if thickness < 0 else (offset, shape)
    return occ.boolean("subtract", outer, [inner]).Shape()


def remove_faces(shape, faces):
    """Remove a feature only when all picked faces can be healed."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing

    builder = BRepAlgoAPI_Defeaturing()
    builder.SetShape(shape)
    builder.SetToFillHistory(True)
    for face in faces:
        builder.AddFaceToRemove(face)
    builder.Build()
    if not builder.IsDone() or not all(builder.IsDeleted(face) for face in faces):
        raise ValueError("Cannot close the solid after removing selected faces")
    occ.check(builder.Shape(), "face removal", dimensions=(3,))
    return builder
