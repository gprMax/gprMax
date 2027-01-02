"""Compare the importer with CST's saved, independent HF tetrahedral mesh."""

import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


def _mesh(path):
    """Read linear corner coordinates, connectivity and group IDs from a CST SLIM 1.4 file."""
    with path.open("rb") as stream:
        header, end, _ = stream.read(65536).partition(b"\nend\n")
        if not header.startswith(b"SLIM\nformat binary_little_endian 1.4:") or not end:
            raise ValueError("Expected a little-endian CST SLIM 1.4 file")
        # A curved mesh appends independent high-order coefficient tables
        # after the four linear connectivity blocks. Their properties do
        # not change the stride of the corner records.
        layout_header = header.partition(b"\nEdgeCurvatureDataSets ")[0].partition(b"\nelement list ")[0]
        elements = re.findall(rb"^element (\w+) (\d+)$", layout_header, re.M)
        if [k for k, _ in elements] != [b"node", b"edge", b"triangle", b"tetrahedron"]:
            raise ValueError("Unknown SLIM record layout")
        n, e, f, t = [int(count) for _, count in elements]
        fields = re.findall(rb"^property (\w+) (\w+)$", layout_header, re.M)
        types = [t for t, _ in fields]
        layout = [b"float64"] * 3 + [b"int32"]
        for size in (2, 3, 4):
            layout += [b"uint32"] * size + [b"int32"]
        if types != layout:
            raise ValueError("Unsupported SLIM field types")
        start = len(header) + len(end)
        if start + 28 * n + 12 * e + 16 * f + 20 * t > path.stat().st_size:
            raise ValueError("Truncated CST mesh data")
        stream.seek(start)
        vertices = np.fromfile(stream, dtype=[("xyz", "<f8", 3), ("uid", "<i4")], count=n)["xyz"]
        stream.seek(12 * e, 1)
        faces = np.fromfile(stream, dtype="<i4", count=4 * f).reshape(f, 4)
        cells = np.fromfile(stream, dtype="<i4", count=5 * t).reshape(t, 5)
    if not np.isfinite(vertices).all() or not t:
        raise ValueError("Expected finite CST tetrahedra")
    for array in (faces, cells):
        if np.any((array[:, :-1] < 0) | (array[:, :-1] >= n)):
            raise ValueError("Invalid SLIM vertex index")
    return vertices, faces, cells


def _owners(project, path):
    """A cut between two parts of the same solid has both signs on one group."""
    volumes = {}
    walls = defaultdict(set)
    root = ElementTree.parse(path)
    if root.getroot().get("creator") != "TetMesher":
        raise ValueError("Expected model.gex from CST's tetrahedral mesher")
    for shape in root.findall(".//Shape"):
        path_name = shape.get("name", "")
        name = path_name.split("\\")[-1]
        if path_name.startswith("Wires\\"):
            folder, _, local = path_name[len("Wires\\") :].replace(":", "\\").rpartition("\\")
            wire = project.wires.get(":".join(filter(None, (folder.replace("\\", "/"), local))))
            if wire and not wire["solid"] and not shape.find("MeshGroup3D").get("list"):
                continue  # One-dimensional mesh edges have no tetrahedra or wall triangles.
            name = wire["solid_name"] if wire else path_name
        if name not in project.solids:
            if shape.get("material") != "air_0":
                raise ValueError(f"Unknown CST mesh body {name}")
            name = None
        elif shape.get("material") != project.solids[name].material:
            raise ValueError(f"CST mesh material mismatch for {name}")
        for uid in shape.find("MeshGroup3D").get("list", "").split():
            if int(uid) in volumes:
                raise ValueError(f"Duplicate CST mesh volume group {uid}")
            volumes[int(uid)] = name
        if name is None:
            continue
        solid = project.solids[name]
        if solid.dimension == 3 and project.material_types.get(solid.material) not in ("pec", "pmc", "lossy metal"):
            continue
        pos, neg, sheets = [
            set(map(int, shape.find("MeshGroup2D/" + k).get("list").split())) for k in ("Pos", "Neg", "DS")
        ]
        for uid in (pos ^ neg) | sheets:
            walls[uid].add(name)
    return volumes, {k: next(iter(v)) for k, v in walls.items() if len(v) == 1}


def _curved_walls(project):
    """Collect potential walls without using the CST mesh's group assignments."""
    from .priority import _wall

    for solid in project.ordered_solids():
        if solid.kind == "brick" or not (solid.dimension == 2 or _wall(project, solid)):
            continue
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Plane

        from gprMax.cad import occ

        for face in occ.parts(solid.cad().shape(), "Face"):
            if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
                yield (solid.name, solid.dimension), face, occ.bounds(face) * 1e-3


def _wall_centres(vertices, triangles, points, walls):
    """Project a chord centre only when all three corners share the same curved CAD face."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape, BRepExtrema_IsInFace

    from gprMax.cad import occ
    from gprMax.cad.query import distances

    tol = 10 * occ.TOL * 1e-3
    corners = vertices[triangles]
    lower, upper = corners.min(axis=1), corners.max(axis=1)
    # A valid projection must be nearer than any of the three vertices.
    best = np.linalg.norm(corners - points[:, None, :], axis=2).min(axis=1)
    projected = points.copy()
    support = {}
    for key, face, (lo, hi) in walls:
        candidates = np.flatnonzero(np.all((lower >= lo - tol) & (upper <= hi + tol), axis=1))
        if not len(candidates):
            continue
        ids, inverse = np.unique(triangles[candidates], return_inverse=True)
        on = np.fromiter(distances(face, vertices[ids]), float) <= tol
        matches = candidates[on[inverse].reshape(-1, 3).all(axis=1)]
        measure = BRepExtrema_DistShapeShape()
        measure.LoadS2(face)
        for i in matches:
            measure.LoadS1(BRepBuilderAPI_MakeVertex(occ.point(points[i] * 1000)).Vertex())
            if not measure.Perform() or measure.NbSolution() != 1:
                continue
            gap = measure.Value() * 1e-3
            if gap >= best[i] or gap <= tol or measure.SupportTypeShape2(1) != BRepExtrema_IsInFace:
                continue
            projected[i] = np.asarray(measure.PointOnShape2(1).Coord()) * 1e-3
            best[i] = gap
            support[i] = key
    boundaries = {k: np.zeros(len(points), bool) for k in set(support.values())}
    for i, key in support.items():
        boundaries[key][i] = True
    return projected, boundaries, list(support)


def compare_mesh(project, directory):
    """Compare ownership with a CST HF tetrahedral Result directory.

    Sample linear element centres. Reproject wall centres supported by
    curved faces and report the unprojected discrepancy count as well.
    Include up to three mismatching points per category in global metres.
    """
    directory = Path(directory)
    vertices, faces, cells = _mesh(directory / "3d.slim")
    vertices = vertices * project.length_scale
    try:
        volumes, walls = _owners(project, directory / "model.gex")
    except (AttributeError, ElementTree.ParseError) as exc:
        raise ValueError("Invalid CST mesh group data in model.gex") from exc
    result = {}
    for group, items, labels in (("tetrahedra", cells, volumes), ("wall_triangles", faces, walls)):
        surfaces = []
        if group == "wall_triangles":
            items = items[np.isin(items[:, -1], list(labels))]
            if len(items):
                surfaces = list(_curved_walls(project))
        elif missing := set(np.unique(items[:, -1])) - labels.keys():
            raise ValueError(f"Unknown CST volume groups {missing}")
        mismatches = 0
        projected, raw_mismatches, max_offset = 0, 0, 0.0
        examples = []
        for i in range(0, len(items), 50000):
            chunk = items[i : i + 50000]
            points = vertices[chunk[:, :-1]].mean(axis=1)
            actual = project.owners_at(points)
            expected = np.array([labels[tag] for tag in chunk[:, -1]], dtype=object)
            if surfaces:
                from .priority import owners_at

                raw_mismatches += int(np.count_nonzero(actual != expected))
                centres, boundaries, ids = _wall_centres(vertices, chunk[:, :-1], points, surfaces)
                if ids:
                    projected += len(ids)
                    max_offset = max(max_offset, float(np.linalg.norm(centres[ids] - points[ids], axis=1).max()))
                    points = centres
                    actual[ids] = owners_at(project, points[ids], boundaries={k: v[ids] for k, v in boundaries.items()})
            wrong = np.flatnonzero(actual != expected)
            mismatches += len(wrong)
            for j in wrong[: 3 - len(examples)]:
                examples.append(dict(point_m=points[j].tolist(), cst=expected[j], importer=actual[j]))
        result[group] = dict(samples=len(items), mismatches=mismatches, examples=examples)
        if projected:
            result[group].update(projected=projected, linear_mismatches=raw_mismatches, max_offset_m=max_offset)
    return result
