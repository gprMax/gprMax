"""Match CST's saved selection geometry to entities in a rebuilt solid.

Model.bwc is a small ACIS text representation of selected subshapes.
The subshapes carry their original solid names, history steps and IDs.
Read only the records needed to recognise a selection. Never construct
the actual solid from this optional cache, which can be incomplete.
"""

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Selection:
    boundary: np.ndarray
    plane_u: np.ndarray | None = None
    number: int = 0


def _segment(a, mid, b):
    # Compare both senses of an edge. An open curve's two ends can be
    # shared by several candidates, e.g. the two halves of a lens.
    return [(0, *a, *mid, *b), (0, *b, *mid, *a)]


def _ellipse(centre, u, v):
    # Invariant under swapping the axes or moving a circular seam.
    size = max(np.linalg.norm(u), np.linalg.norm(v))
    if size == 0:
        raise ValueError("Degenerate conic")
    form = (np.outer(u, u) + np.outer(v, v)) / size
    return [(1, *centre, *form[np.triu_indices(3)])]


def _pointer(field):
    if not field.startswith("$") or not field[1:].isdigit():
        raise ValueError("Missing ACIS reference")
    return int(field[1:])


def _vector(record, i):
    return np.array([float(record[j]) for j in range(i, i + 3)])


class _Records:
    def __init__(self, lines, scale):
        self.items = [line.split() for line in lines]
        self.scale = scale
        self.tags = defaultdict(dict)
        self.edges = defaultdict(list)
        for row, line in zip(self.items, lines):
            if not row:
                continue
            if row[0] == "coedge":
                loop = self.get(row[10], "loop")
                self.edges[_pointer(loop[7])].append(_pointer(row[8]))
            elif row[0] in ("name_attrib-gen-attrib", "named_attribute-st-attrib"):
                match = re.search(r" @(\d+) n(.+) #\s*$", line)
                if match and len(match[2]) + 1 == int(match[1]):
                    self.tags[_pointer(row[5])]["name"] = match[2]
            elif row[0] == "integer_attrib-name_attrib-gen-attrib" and row[-3] in (
                "backwd_id",
                "backwd_blockNumber",
                "backwd_pickNumber",
            ):
                self.tags[_pointer(row[5])][row[-3]] = int(row[-2])

    def get(self, field, kind):
        item = self.items[_pointer(field)]
        if item[0] != kind:
            raise ValueError("Unexpected ACIS record")
        return item

    def vertex(self, item):
        return self.scale * _vector(self.get(item[6], "point"), 5)

    def edge(self, item):
        if item[0] != "edge":
            raise ValueError("Unsupported saved edge")
        a, b = (self.vertex(self.get(item[i], "vertex")) for i in (5, 7))
        curve = self.items[_pointer(item[10])]
        if curve[0] == "straight-curve":
            return _segment(a, (a + b) / 2, b)
        if curve[0] != "ellipse-curve":
            raise ValueError("Unsupported saved curve")
        c = self.scale * _vector(curve, 5)
        u = self.scale * _vector(curve, 11)
        v = np.cross(_vector(curve, 8), u) * float(curve[14])
        t0, t1 = float(item[6]), float(item[8])
        if math.isclose(abs(t1 - t0), math.tau, abs_tol=1e-10):
            return _ellipse(c, u, v)
        t = (t0 + t1) / 2 * (-1 if item[11] == "reversed" else 1)
        return _segment(a, c + u * math.cos(t) + v * math.sin(t), b)

    def selection(self, index):
        item = self.items[index]
        if item[0] == "vertex":
            return Selection(self.vertex(item)[None, :])
        if item[0] == "edge":
            return Selection(np.array(self.edge(item)))
        if item[0] != "face" or not self.edges[index]:
            raise ValueError("Unsupported saved selection")
        surface = self.items[_pointer(item[9])]
        u = _vector(surface, 11) if surface[0] == "plane-surface" else None
        return Selection(np.array([p for i in self.edges[index] for p in self.edge(self.items[i])]), u)


_INVALID = (ArithmeticError, ValueError, IndexError, KeyError)


def _records(lines):
    """ACIS references count #-terminated records, including multiline curves."""
    start = 0
    for i, line in enumerate(lines):
        if line.rstrip().endswith("#"):
            yield line if start == i else " ".join(lines[start : i + 1])
            start = i + 1


def read_picks(data, *, model_length=None):
    """Return selections indexed by step, solid, entity kind and positive ID."""
    result = {}
    legacy = data.startswith((b"2300 ", b"2400 "))
    modern = data.startswith((b"2900 ", b"3000 ", b"3100 ", b"3200 ", b"3300 ", b"3400 ", b"3500 "))
    if not (legacy or modern) or b"backwd_id" not in data:
        return result
    try:
        lines = data.decode("cp1252" if legacy else "utf-8").splitlines()
        if legacy:
            # ACIS 23/24 selection coordinates are in document units.
            # The length field in the old SAT header can say 1000 even
            # for a project in mm. There is no fourth header line.
            if model_length is None:
                return result
            scale = model_length * 1000
        else:
            scale = float(lines[2].split()[0])
        if not 0 < scale < math.inf or len(lines) > 200_000:
            return result
        records = _Records(list(_records(lines[3 if legacy else 4 :])), scale)
    except _INVALID:
        return result
    for index, attr in records.tags.items():
        try:
            step = attr["backwd_blockNumber"]
            key = (attr["name"], records.items[index][0].capitalize(), attr["backwd_id"])
            selection = records.selection(index)
            selection.number = attr.get("backwd_pickNumber", 0)
        except _INVALID:
            continue
        if np.isfinite(selection.boundary).all():
            result.setdefault(step, {}).setdefault(key, []).append(selection)
    return result


def split_order(pieces, key, references):
    """CST saves one vertex per disconnected component, in its naming order."""
    from scipy.spatial import cKDTree

    from gprMax.cad import occ

    picks = [
        p
        for (name, kind, _), items in references.items()
        if name == key and kind == "Vertex"
        for p in items
        if p.number > 0
    ]
    if len(picks) != len(pieces) or len({p.number for p in picks}) != len(pieces):
        return None
    points = [p.boundary[0] for p in sorted(picks, key=lambda p: p.number)]
    positions, owners = [], []
    for i, piece in enumerate(pieces):
        for vertex in occ.parts(piece, "Vertex"):
            positions.append(occ.properties(vertex)[1])
            owners.append(i)
    if not positions:
        return None
    hits = cKDTree(positions).query_ball_point(points, 10 * occ.TOL)
    order = []
    for group in hits:
        matches = {owners[i] for i in group}
        if len(matches) != 1:
            return None
        order.append(matches.pop())
    if len(set(order)) == len(pieces):
        return order
    return None


def _edge(item):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Line

    from .topology import endpoints, midpoint

    curve = BRepAdaptor_Curve(item)
    kind = curve.GetType()
    if kind not in (GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse):
        return []
    if not curve.IsClosed():
        a, b = endpoints(item)
        return _segment(a, midpoint(item), b)
    if kind == GeomAbs_Circle:
        conic = curve.Circle()
        major = minor = conic.Radius()
    elif kind == GeomAbs_Ellipse:
        conic = curve.Ellipse()
        major, minor = conic.MajorRadius(), conic.MinorRadius()
    else:
        return []
    return _ellipse(
        np.array(conic.Location().Coord()),
        major * np.array(conic.XAxis().Direction().Coord()),
        minor * np.array(conic.YAxis().Direction().Coord()),
    )


def _boundary(entity, kind):
    from gprMax.cad import occ

    if kind == "Vertex":
        return occ.properties(entity)[1][None, :]
    if kind == "Edge":
        return np.array(_edge(entity))
    samples = []
    for edge in occ.parts(entity, "Edge"):
        if occ.BRep_Tool.IsClosed_s(edge, entity):
            continue  # A parameter seam in the OCCT surface.
        group = _edge(edge)
        if not group:
            return None
        samples.extend(group)
    return np.array(samples)


def _matches_boundary(entity, kind, choices):
    """Try the original boundary, then join collinear or co-circular edges."""
    from scipy.spatial import cKDTree

    from gprMax.cad import occ

    points = _boundary(entity, kind)
    if points is None or not len(points):
        return None

    def match(samples):
        tree = cKDTree(samples)
        for choice in choices:
            if samples.shape != choice.boundary.shape:
                continue
            distances, ids = tree.query(choice.boundary)
            if np.max(distances) <= 10 * occ.TOL and len(set(ids)) == len(samples):
                return choice
        return None

    found = match(points)
    if found or kind != "Face" or all(len(c.boundary) >= len(points) for c in choices):
        return found

    # A Boolean can leave an extra vertex where the parameter seam of a
    # cylinder crosses a cap. Unify just the detached face for comparison.
    # The original body and all of its edge IDs must remain untouched.
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    builder = ShapeUpgrade_UnifySameDomain(entity, True, False, False)
    builder.SetSafeInputMode(True)
    builder.Build()
    faces = list(occ.parts(builder.Shape(), "Face"))
    if len(faces) == 1:
        merged = _boundary(faces[0], kind)
        if merged is not None and 0 < len(merged) < len(points):
            return match(merged)
    return None


def recover(body, kind, index, choices):
    """Accept one complete, unambiguous match, independent of topology traversal order."""
    from gprMax.cad import occ

    table = {"Face": body.faces, "Edge": body.edges, "Vertex": body.vertices}[kind]
    if index in table:
        return
    found = None
    for entity in occ.parts(body.shape, kind):
        choice = _matches_boundary(entity, kind, choices)
        if choice is not None:
            if found is not None:
                return
            found = (entity, choice.plane_u)
    if found is None and kind == "Face":
        # CST can select a single plane where extrusion of a segmented
        # outline produced several adjacent coplanar faces. Join on a
        # detached shape only. Keep all original subshape IDs intact.
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Plane
        from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

        builder = ShapeUpgrade_UnifySameDomain(body.shape, True, True, False)
        builder.SetSafeInputMode(True)
        builder.Build()
        for face in occ.parts(builder.Shape(), "Face"):
            if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
                continue
            choice = _matches_boundary(face, kind, choices)
            if choice is not None:
                if found is not None:
                    return
                found = (face, choice.plane_u)
        table = body.profiles
    if found:
        table[index], u = found
        if u is not None and np.isfinite(u).all() and np.linalg.norm(u) > 0:
            body.align_u[index] = u
