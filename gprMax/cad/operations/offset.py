"""Move selected supporting surfaces and trim disappearing faces."""

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Intersection, GeomAbs_Plane

from .. import occ
from ..topology import centre, normal


def _trim_planes(shape, offsets):
    """Intersect moved supporting planes of a convex polyhedron.

    A redundant plane contributes no face. Keep the original OCCT edit
    path for unchanged topology, curved faces and nonconvex solids.
    """
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

    faces = list(occ.parts(shape, "Face"))
    if len(list(occ.parts(shape, "Solid"))) != 1 or any(occ.free_faces(shape)):
        return None
    if any(BRepAdaptor_Surface(f).GetType() != GeomAbs_Plane for f in faces):
        return None
    normals = np.array([normal(f) for f in faces])
    origin = occ.bounds(shape).mean(axis=0)
    levels = np.array([(centre(f) - origin) @ n for f, n in zip(faces, normals)])
    vertices = np.array([centre(v) for v in occ.parts(shape, "Vertex")]) - origin
    if any(np.max(vertices @ n) > d + occ.TOL for n, d in zip(normals, levels)):
        return None
    # Distinct patches on the same plane cannot be edited as one wall.
    for i, n in enumerate(normals):
        if np.any(np.linalg.norm(normals[:i] - n, axis=1) < 1e-10):
            return None
    indices = {hash(f): i for i, f in enumerate(faces)}
    for face, delta in offsets:
        levels[indices[hash(face)]] += delta

    # The centre of the largest inscribed ball is strictly interior even
    # when the old centre lies outside the edited body.
    fit = linprog(
        [0, 0, 0, -1],
        A_ub=np.column_stack((normals, np.ones(len(faces)))),
        b_ub=levels,
        bounds=(None, None),
        method="highs",
    )
    if not fit.success and fit.status != 2:
        raise ValueError(f"Could not locate the interior of the offset solid ({fit.message})")
    if not fit.success or fit.x[3] <= occ.TOL:
        raise ValueError("Removing inverted faces would leave no solid")
    try:
        points = HalfspaceIntersection(np.column_stack((normals, -levels)), fit.x[:3]).intersections
        rings = []
        for n, d in zip(normals, levels):
            wall = points[np.abs(points @ n - d) <= occ.TOL]
            if len(wall) < 3:
                continue
            u = occ.unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n))]))
            xy = wall @ np.column_stack((u, np.cross(n, u)))
            if np.linalg.matrix_rank(xy - xy[0], tol=occ.TOL) < 2:
                continue
            rings.append(wall[ConvexHull(xy).vertices] + origin)
    except QhullError as exc:
        raise ValueError("Could not intersect the offset faces") from exc
    if len(rings) == len(faces):
        return None
    shape = occ.sew_faces([occ.face(occ.polygon(ring)) for ring in rings])
    occ.check(shape, "inverted face removal", (3,))
    survivors = []
    # Surviving planes retain their IDs. Never assign deleted faces or
    # newly intersected edges by the order returned by the kernel.
    for f in occ.parts(shape, "Face"):
        n = normal(f)
        matches = np.flatnonzero(np.linalg.norm(normals - n, axis=1) < 1e-10)
        if len(matches) != 1:
            continue
        i = matches[0]
        if abs((centre(f) - origin) @ normals[i] - levels[i]) > occ.TOL:
            continue
        survivors.append((faces[i], f))
    return shape, None, survivors


def _trim_step(shape, cap, delta):
    """Stop a collapsing prismatic boss or pocket at its surrounding plane."""
    if BRepAdaptor_Surface(cap).GetType() != GeomAbs_Plane:
        return None
    n = normal(cap)
    origin = centre(cap)
    owners = {}
    for f in occ.parts(shape, "Face"):
        for edge in occ.parts(f, "Edge"):
            owners.setdefault(hash(edge), []).append(f)

    # Every side must run straight to the same surrounding plane. A wall
    # opposite the cap on a solid prism has the wrong normal for a step.
    depth = None
    for edge in occ.parts(cap, "Edge"):
        sides = [f for f in owners[hash(edge)] if not f.IsSame(cap)]
        if len(sides) != 1:
            return None
        side = sides[0]
        surface = BRepAdaptor_Surface(side)
        if surface.GetType() == GeomAbs_Plane:
            if abs(normal(side) @ n) > 1e-10:
                return None
        elif surface.GetType() == GeomAbs_Cylinder:
            axis = np.array(surface.Cylinder().Axis().Direction().Coord())
            if np.linalg.norm(np.cross(axis, n)) > 1e-10:
                return None
        else:
            return None
        rim = [
            e
            for e in occ.parts(side, "Edge")
            if all(abs((centre(v) - origin) @ n) > occ.TOL for v in occ.parts(e, "Vertex"))
        ]
        if len(rim) != 1:
            return None
        adjacent = [f for f in owners[hash(rim[0])] if not f.IsSame(side)]
        if len(adjacent) != 1:
            return None
        base = adjacent[0]
        if BRepAdaptor_Surface(base).GetType() != GeomAbs_Plane or np.linalg.norm(normal(base) - n) > 1e-10:
            return None
        level = (centre(base) - origin) @ n
        if depth is not None and abs(level - depth) > occ.TOL:
            return None
        depth = level
    if depth is None or abs(depth) <= occ.TOL or delta * np.sign(depth) < abs(depth) - occ.TOL:
        return None
    tool = occ.extrude(cap, depth * n)
    builder = occ.boolean("subtract" if depth < 0 else "add", shape, [tool])
    result = occ.check(builder.Shape(), "step removal", (3,))
    return result, builder, None


def offset_faces(shape, offsets, *, remove_inverted=False):
    """Move (face, distance) pairs in mm and return shape, builder and surviving plane pairs.

    A trimmed polyhedron has no builder history. The returned face pairs
    then identify exactly which original support planes still bound it.
    """
    from OCP.BRepOffset import BRepOffset_MakeOffset

    if remove_inverted:
        if len(offsets) == 1 and occ.dimension(shape) == 3:
            step = _trim_step(shape, *offsets[0])
            if step is not None:
                return step
        trimmed = _trim_planes(shape, offsets)
        if trimmed is not None:
            return trimmed
    # The OCCT builder returns a shell for a compound containing a
    # single solid. Booleans (including a bore) often leave that wrapper.
    solids = list(occ.parts(shape, "Solid"))
    source = solids[0] if len(solids) == 1 and not any(occ.free_faces(shape)) else shape
    builder = BRepOffset_MakeOffset()
    builder.Initialize(source, 0.0, occ.TOL, Join=GeomAbs_Intersection)
    for face, amount in offsets:
        builder.SetOffsetOnFace(occ.cast(face, "Face"), amount)
    builder.MakeOffsetShape()
    if not builder.IsDone():
        raise ValueError(f"Face offset could not extend the adjoining surfaces ({builder.Error()})")
    shape = occ.check(builder.Shape(), "Face offset", dimensions=(occ.dimension(shape),))
    if occ.dimension(shape) == 3 and occ.properties(shape)[0] <= 0:
        raise ValueError("Face offset inverted or collapsed the solid")
    return shape, builder, None
