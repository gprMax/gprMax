"""Match the result of a constant-radius blend or chamfer on a brick."""

import csv
from dataclasses import dataclass, replace
from functools import cache
from importlib.resources import files

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Plane

from gprMax.cad import occ

from .axial import Block
from .brick_picks import ordered_entities
from .coordinates import BRICK_FACES


def incidence(shape, block):
    """Label vertices by their order along each of the original brick axes.

    Measurements on different brick sizes and radii can then be compared
    without depending on the order of faces returned by a CAD kernel.
    """
    vertices = list(occ.parts(shape, "Vertex"))
    if not vertices:
        return None
    xyz = block.local(np.array([occ.properties(v)[1] for v in vertices]))
    ranks = np.zeros(xyz.shape, dtype=int)
    for i, values in enumerate(xyz.T):
        order = np.argsort(values)
        ranks[order[1:], i] = np.cumsum(np.diff(values[order]) > 10 * occ.TOL)
    codes = {hash(v): tuple(map(int, row)) for v, row in zip(vertices, ranks)}
    if len(set(codes.values())) != len(vertices):
        return None
    # A spherical corner includes a degenerate edge at a parameter pole.
    # Its position depends on the order of construction and it has no CST ID.
    return ordered_entities(shape, codes, ignore_poles=True)


@cache
def _records(name="edge_ids.csv"):
    table = files(__package__).joinpath(name)
    if not table.is_file():
        # During calibration the geometry must work before any IDs are known.
        return {}
    with table.open(encoding="ascii", newline="") as source:
        rows = csv.reader(source)
        next(rows)
        return {(op, selection): tuple(row) for op, selection, *row in rows}


@dataclass(frozen=True)
class EdgeFeature:
    """A constant edge treatment on a rectangular parent, before further cuts."""

    block: Block
    indices: tuple
    radius: float
    fillet: bool
    mirrored_at_creation: bool

    def transformed(self, matrix, offset):
        block = self.block.transformed(matrix, offset)
        if block is None:
            return None
        scale = block.size / self.block.size
        # After stretching, the rounded profile may be elliptic.
        if not np.allclose(scale, scale[0], rtol=1e-12, atol=0):
            return None
        return replace(self, block=block, radius=self.radius * scale[0])

    def original_face(self, face):
        """Find the original supporting plane for a trimmed face."""
        from .topology import centre, normal

        if BRepAdaptor_Surface(occ.cast(face, "Face")).GetType() != GeomAbs_Plane:
            return None
        axis = int(np.argmax(abs(normal(face) @ self.block.basis)))
        x = self.block.local(centre(face))[axis]
        for side, plane in enumerate((0, self.block.size[axis])):
            if abs(x - plane) <= 10 * occ.TOL:
                return BRICK_FACES.index((axis, side)) + 1
        return None


def assign(body, parent, indices, distance, fillet):
    """Apply only stable, independently measured IDs on matching geometry."""
    if not parent.block or parent.block.edits or any(i < 1 or i > 12 for i in indices):
        return
    feature = EdgeFeature(parent.block, tuple(indices), distance, fillet, parent.block.mirrored)
    body.edge_feature = feature
    op = "blend" if fillet else "chamfer"
    table = "mirror_edge_ids.csv" if feature.mirrored_at_creation else "edge_ids.csv"
    record = _records(table).get((op, " ".join(map(str, sorted(indices)))))
    if not _apply(body, feature.block, record):
        # Unmodified entities can retain their original IDs. A trimmed
        # surface, edge or corner can acquire a new ID even though OCCT
        # reports exactly one descendant. A saved pick may recover it.
        for attr in ("faces", "edges", "vertices"):
            old = getattr(parent, attr)
            table = getattr(body, attr)
            for i in list(table):
                if i not in old or not table[i].IsSame(old[i]):
                    del table[i]
        body.align_u = {i: u for i, u in body.align_u.items() if i in body.faces}
        return
    body.align_u = {}
    for index, face in body.faces.items():
        original = feature.original_face(face)
        if original in parent.align_u:
            body.align_u[index] = parent.align_u[original]


@dataclass(frozen=True)
class BlendedSheet:
    """Supporting planes and tangent blends retained by a sheet selection."""

    feature: EdgeFeature
    planes: tuple
    reversed: bool = False

    @classmethod
    def selection(cls, parent, faces):
        from .coordinates import BRICK_EDGES, BRICK_LOOPS

        feature = parent.edge_feature
        if not feature or not feature.fillet:
            return None
        planes = []
        for f in occ.parts(parent.shape, "Face"):
            selected = any(f.IsSame(face) for face in faces)
            index = feature.original_face(f)
            if index is None:
                if not selected:
                    return None
            elif selected:
                planes.append(index)
        # Every blend must be present with both of its supporting faces.
        # Otherwise the wall ends on a trimmed curve, not a support plane.
        for i in feature.indices:
            ends = set(BRICK_EDGES[i - 1])
            if sum(ends <= set(BRICK_LOOPS[j - 1]) for j in planes) != 2:
                return None
        return cls(feature, tuple(planes))

    def transformed(self, matrix, offset):
        feature = self.feature.transformed(matrix, offset)
        return replace(self, feature=feature) if feature else None

    def reverse(self):
        return replace(self, reversed=not self.reversed)

    def wall(self, thickness, side):
        """Rebuild tangent surfaces at their parallel radii before subtraction."""
        from .face_edits import _offset_box
        from .modifications import rounded

        def envelope(delta):
            radius = self.feature.radius + delta
            if radius <= occ.TOL:
                raise ValueError("CST wall thickness collapses the blend")
            parent = _offset_box(self.feature.block, dict.fromkeys(self.planes, delta))
            return rounded(parent, self.feature.indices, radius).shape

        if side == "centered":
            lo, hi = -thickness / 2, thickness / 2
        elif (side == "inside") != self.reversed:
            lo, hi = -thickness, 0
        else:
            lo, hi = 0, thickness
        return occ.boolean("subtract", envelope(hi), [envelope(lo)]).Shape()


def _apply(body, block, record):
    if not record:
        return False
    match = incidence(body.shape, block)
    if not match or record[0] != match[0]:
        return False
    groups = [list(map(int, ids.split())) for ids in record[1:]]
    directions = {hash(body.faces[i]): u for i, u in body.align_u.items() if i in body.faces}
    for table, entities, ids in zip((body.faces, body.edges, body.vertices), match[1], groups, strict=True):
        table.clear()
        table.update(zip(ids, entities, strict=True))
    body.align_u = {i: directions[hash(f)] for i, f in body.faces.items() if hash(f) in directions}
    return True


def edit_name(feature, face, index, mode, amount):
    """CST can refit a blend only for faces adjacent to the fillet."""
    from .coordinates import BRICK_EDGES, BRICK_LOOPS

    op = "blend" if feature.fillet else "chamfer"
    if mode == "refit":
        plane = feature.original_face(face)
        endpoints = BRICK_EDGES[feature.indices[0] - 1]
        if not feature.fillet or not plane or not set(endpoints) <= set(BRICK_LOOPS[plane - 1]):
            mode = "local"
    return f"{op}-{mode}-{index}{'+' if amount > 0 else '-'}"


def after_offset(body, parent, offsets, options):
    """Update references to the trimmed or refitted boundary of a single edge."""
    feature = parent.edge_feature
    if len(offsets) != 1 or len(feature.indices) != 1:
        return
    mode = "solid" if options is None else "refit" if options.flag("setconsiderblends") else "local"
    index, amount = next(iter(offsets.items()))
    label = edit_name(feature, parent.find("Face", index), index, mode, amount)
    if feature.mirrored_at_creation:
        table = "mirror_edge_edit_ids.csv" if feature.block.mirrored else "mirror_edge_mirror_edit_ids.csv"
    else:
        table = "edge_mirror_edit_ids.csv" if feature.block.mirrored else "edge_edit_ids.csv"
    record = _records(table).get((label, str(feature.indices[0])))
    if not _apply(body, feature.block, record) and options is not None:
        # A local operation recreates the vertex list. An unverified
        # previous ID must not select a different corner on the new shape.
        body.vertices.clear()
        body.loops.clear()
