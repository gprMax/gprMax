"""CST reference numbers when a tool crosses one pair of faces of a block.

The CAD kernel constructs the actual shape. Here the cutter's trimmed
sections provide geometric landmarks for looking up the ACIS identifiers
that a saved CST history can use in later operations.
"""

from dataclasses import dataclass, replace

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder

from gprMax.cad import occ

from .axial_ids import BRICK_SECTIONS, CYLINDER_SECTIONS, MIRRORED_BRICK_SECTIONS
from .coordinates import BRICK_EDGES, BRICK_FACES, BRICK_LOOPS, BRICK_VERTICES

_TOL = 10 * occ.TOL


@dataclass
class Block:
    """Keep the original working axes across rigid placement and independent cuts."""

    origin: np.ndarray
    basis: np.ndarray
    size: np.ndarray
    edits: tuple = ()

    @property
    def mirrored(self):
        """A reflected block has the opposite traversal order around each face."""
        return np.linalg.det(self.basis) < 0

    def transformed(self, matrix, offset):
        basis = matrix @ self.basis
        scale = np.linalg.norm(basis, axis=0)
        if not np.all(scale > 0):
            return None
        basis = basis / scale
        if not np.allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-10):
            return None
        edits = tuple((lo * scale, hi * scale) for lo, hi in self.edits)
        return Block(matrix @ self.origin + offset, basis, self.size * scale, edits)

    def local(self, pt):
        return (pt - self.origin) @ self.basis

    def world(self, pts):
        return self.origin + np.asarray(pts) @ self.basis.T


def _span(a, b, height):
    """Classify the two tool ends against the lower and upper faces."""
    if abs(b) < _TOL:
        return "touch_bottom"
    if abs(a - height) < _TOL:
        return "touch_top"
    start = 0 if abs(a) < _TOL else int(np.sign(a))
    end = 0 if abs(b - height) < _TOL else int(np.sign(b - height))
    return {
        (-1, -1): "lower",
        (-1, 0): "lower_to_top",
        (-1, 1): "through",
        (0, -1): "from_bottom",
        (0, 0): "flush",
        (0, 1): "bottom_to_upper",
        (1, 0): "from_top",
        (1, 1): "upper",
    }.get((start, end))


def _straddles(a, b, plane):
    """Reject a cut crossing a tool end, including partial contact with it."""
    return a <= plane + _TOL and b >= plane - _TOL and max(abs(a - plane), abs(b - plane)) > _TOL


def identify(target, tool, operation):
    """Require full clearance on the sides and whole, uncut end sections."""
    from .topology import centre

    base = target.block
    if not base or (base.edits and operation == "intersect"):
        return None
    if tool.block and not tool.block.edits:
        vertices = base.local(tool.block.world(np.array(BRICK_VERTICES) * tool.block.size))
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        exposed = np.flatnonzero((lo <= _TOL) | (hi >= base.size - _TOL))
        if len(exposed) != 1:
            return None
        axis = int(exposed[0])
        direction = base.basis.T @ tool.block.basis[:, axis]
        if direction[axis] <= 0:
            return None
        ends = [vertices[np.array(BRICK_VERTICES)[:, axis] == i, axis] for i in (0, 1)]
        extents = [(min(end), max(end)) for end in ends]
        records = MIRRORED_BRICK_SECTIONS if tool.block.mirrored else BRICK_SECTIONS
    elif (
        tool.faces.keys() == {1, 2, 3}
        and tool.edges.keys() == {1, 2}
        and BRepAdaptor_Surface(occ.cast(tool.faces[2], "Face")).GetType() == GeomAbs_Cylinder
    ):
        a, b = (base.local(centre(tool.faces[i])) for i in (1, 3))
        direction = occ.unit(b - a)
        axis = int(np.argmax(abs(direction)))
        if direction[axis] <= 0 or 1 not in tool.vertices:
            return None
        radius = BRepAdaptor_Surface(occ.cast(tool.faces[2], "Face")).Cylinder().Radius()
        radial = radius * np.sqrt(np.maximum(0, 1 - direction**2))
        lo, hi = np.minimum(a, b) - radial, np.maximum(a, b) + radial
        if np.any(np.delete((lo <= _TOL) | (hi >= base.size - _TOL), axis)):
            return None
        extents = [(end[axis] - radial[axis], end[axis] + radial[axis]) for end in (a, b)]
        vertices = np.array([a, b])
        records = CYLINDER_SECTIONS
    else:
        return None
    height = base.size[axis]
    if extents[0][1] >= extents[1][0] or any(_straddles(a, b, z) for a, b in extents for z in (0, height)):
        return None
    if hi[axis] < -_TOL or lo[axis] > height + _TOL:
        return None
    if any(np.all(hi >= x - _TOL) and np.all(y >= lo - _TOL) for x, y in base.edits):
        return None
    kind = _span(lo[axis], hi[axis], height)
    records = records.get((operation, kind))
    if not records:
        return None
    return AxialSection(base, lo, hi, axis, records[axis], operation, vertices, direction)


def section_seam(radial, direction, normal):
    """CST's starting radius on a fresh section of a circular cylinder."""
    projected = direction - (direction @ normal) * normal
    if np.linalg.norm(projected) < 1e-10:
        return -radial
    # The ellipse starts at the major-axis endpoint farthest from the
    # original seam. For a tie CST uses the negative tangent direction.
    offset = occ.unit(projected) * np.linalg.norm(radial) / (direction @ normal)
    alignment = offset @ radial
    tolerance = 1e-12 * (radial @ radial)
    tangent = np.cross(direction, radial)
    if alignment > tolerance or (abs(alignment) <= tolerance and offset @ tangent > 0):
        return -offset
    return offset


def _centroid(points):
    # Oblique cuts turn the side faces into trapezoids. Weight the two
    # triangles by their areas to locate the centroid of the trimmed face.
    a, b, c, d = points
    first = np.linalg.norm(np.cross(b - a, c - a))
    second = np.linalg.norm(np.cross(c - a, d - a))
    return (a + c + (first * b + second * d) / (first + second)) / 3


@dataclass
class AxialSection:
    base: Block
    lo: np.ndarray
    hi: np.ndarray
    axis: int
    records: tuple
    operation: str
    vertices: np.ndarray
    direction: np.ndarray

    def _pieces(self):
        axis = self.axis
        lower, upper = self.lo[axis], self.hi[axis]
        height = self.base.size[axis]
        inside = (max(0, lower), min(height, upper))
        spans = [(lower, 0), (height, upper)] if self.operation == "add" else [inside]
        for a, b in spans:
            if b - a > _TOL:
                lo, hi = self.lo.copy(), self.hi.copy()
                lo[axis], hi[axis] = a, b
                yield lo, hi

    def _landmarks(self, lo, hi):
        axis = self.axis
        vertices = self.vertices.copy()
        circular = len(vertices) == 2
        sides = np.arange(2) if circular else np.array(BRICK_VERTICES)[:, axis]
        # Project the original corners, or the two cap centres, along
        # their generators onto each of the new clipping planes.
        for side, (z, end) in enumerate(((lo[axis], self.lo[axis]), (hi[axis], self.hi[axis]))):
            if abs(z - end) > _TOL:
                mask = sides == side
                delta = (z - vertices[mask, axis]) / self.direction[axis]
                vertices[mask] += delta[:, None] * self.direction
        if circular:
            return ([vertices[0], vertices.mean(axis=0), vertices[1]], vertices, [])
        edges = [(vertices[i - 1] + vertices[j - 1]) / 2 for i, j in BRICK_EDGES]
        faces = [_centroid(vertices[np.array(loop) - 1]) for loop in BRICK_LOOPS]
        return faces, edges, vertices

    def _wall(self, result, lo, hi, tool):
        """Identify the shortened barrel even when an oblique rim shifts its centroid."""
        from .topology import centre

        matches = []
        for face in occ.parts(result.shape, "Face"):
            surface = BRepAdaptor_Surface(face)
            if surface.GetType() != GeomAbs_Cylinder:
                continue
            p = self.base.local(centre(face))
            if not lo[self.axis] < p[self.axis] < hi[self.axis]:
                continue
            cylinder = surface.Cylinder()
            direction = np.asarray(cylinder.Axis().Direction().Coord())
            origin = np.asarray(cylinder.Location().Coord())
            if (
                np.linalg.norm(np.cross(direction, self.base.basis @ self.direction)) < 1e-9
                and np.linalg.norm(np.cross(direction, centre(tool.faces[1]) - origin)) < _TOL
            ):
                matches.append(face)
        return matches[0] if len(matches) == 1 else None

    def assign(self, result, target, tool):
        from .topology import _at_centres

        circular = tool.block is None
        for (lo, hi), record in zip(self._pieces(), self.records, strict=True):
            positions = self._landmarks(lo, hi)
            for kind, name, standard, ids, points in zip(
                ("Face", "Edge", "Vertex"), ("faces", "edges", "vertices"), (6, 12, 8), record, positions
            ):
                if not ids:
                    continue
                found = _at_centres(result.shape, kind, self.base.world(points))
                if circular and kind == "Face" and 2 not in found:
                    wall = self._wall(result, lo, hi, tool)
                    if wall is not None:
                        found[2] = wall
                table = getattr(result, name)
                previous = max(getattr(target, name), default=0)
                for i, entity in found.items():
                    n = ids[i - 1]
                    if not n:
                        continue
                    if self.operation != "intersect" and n > standard + max(getattr(tool, name), default=0):
                        n += previous - standard
                    if n in table and not table[n].IsSame(entity):
                        raise ValueError(f"Conflicting CST {kind} numbers after axial edit")
                    table[n] = entity
                    if kind == "Face":
                        self._orient(result, n, target, tool, i, points[i - 1])
                    elif kind == "Edge" and circular:
                        self._rim(result, n, target, tool, entity, points[i - 1])
        if self.operation in ("add", "subtract"):
            result.block = replace(self.base, edits=(*self.base.edits, (self.lo, self.hi)))

    def _orient(self, result, n, target, tool, i, point):
        u = tool.align_u.get(i)
        if self.operation == "intersect":
            for side, x in enumerate((0, self.base.size[self.axis])):
                if abs(point[self.axis] - x) < _TOL:
                    u = target.align_u.get(BRICK_FACES.index((self.axis, side)) + 1)
        if u is not None:
            result.align_u[n] = u

    def _rim(self, result, n, target, tool, edge, point):
        from .topology import centre

        # A new circular cut starts halfway around the original tool
        # circle. A pre-existing or coincident end retains the tool seam.
        original = any(np.linalg.norm(point - x) < _TOL for x in self.vertices)
        radial = centre(tool.vertices[1]) - centre(tool.faces[1])
        direction = self.base.basis @ self.direction
        offset = radial if original else section_seam(radial, direction, self.base.basis[:, self.axis])
        start = self.base.world(point) + offset
        vid = n
        if self.operation != "intersect" and n > 2:
            vid += max(target.vertices) - max(target.edges)
        result.vertices[vid] = next(occ.parts(edge, "Vertex"))
        result.rims[n] = (vid, start)
