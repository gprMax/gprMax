"""Carry CST face, edge and vertex identities through OpenCASCADE operations."""

from dataclasses import dataclass, field

import numpy as np

from gprMax.cad import occ
from gprMax.cad.topology import (
    centre, distance, endpoints, half_length_parameter, midpoint, normal, principal_axis,
)

# Import the optional binding through the CAD adapter for its installation hint.
# isort: split
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Plane
from OCP.gp import gp_Ax2, gp_Dir
from scipy.spatial import cKDTree

from . import brick_picks
from .axial import Block, identify
from .coordinates import BRICK_EDGES, BRICK_FACES, BRICK_LOOPS, BRICK_VERTICES
from .edge_picks import BlendedSheet, EdgeFeature


def circle(edge):
    curve = BRepAdaptor_Curve(occ.cast(edge, "Edge"))
    if curve.GetType() != GeomAbs_Circle:
        raise ValueError("CST pick requires a circular edge")
    return curve.Circle()


def nearest(entities, point, metric=distance):
    values = [(metric(item, point), item) for item in entities]
    values.sort(key=lambda pair: pair[0])
    if not values or len(values) > 1 and abs(values[0][0] - values[1][0]) < occ.TOL:
        raise ValueError(f"Ambiguous CST pick at {point} mm")
    return values[0][1]


@dataclass
class Body:
    """IDs are CST references. An OCC traversal index is not a CST ID."""

    shape: object
    faces: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    vertices: dict = field(default_factory=dict)

    loops: dict = field(default_factory=dict)
    # Face alignment uses the original plane's parameter direction, which
    # follows rotations of its parent shape. A normal alone is insufficient.
    align_u: dict = field(default_factory=dict)
    block: Block | None = None
    # A zero-thickness brick still reserves the opposite face number.
    sheet: Block | None = None
    # OCC and CST can choose opposite starting points on a circular cut.
    rims: dict = field(default_factory=dict)
    # Adjacent face selected by CST for EdgeCenter on a primitive rim.
    edge_faces: dict = field(default_factory=dict)
    local_edits: int = 0
    edge_feature: EdgeFeature | None = None
    blended_sheet: BlendedSheet | None = None
    brick_order: tuple = ()
    mirrored_odd_edit: bool = False
    # Boolean operations reserve the entire input ID range, even when
    # the highest-numbered entity disappears during unification.
    reserved: dict = field(default_factory=dict)
    # A saved planar profile can span several faces. It may drive a sketch
    # or workplane, but is not itself a subshape for in-place topology edits.
    profiles: dict = field(default_factory=dict)

    def profile(self, index):
        if index in self.profiles:
            return self.profiles[index]
        return self.find("Face", index)

    @property
    def sheet_axis(self):
        return int(np.argmin(self.sheet.size)) if self.sheet is not None else None

    def id_limit(self, name):
        """Largest number reserved for this set of CST subshapes."""
        if self.sheet_axis is not None:
            return (6, 5, 2)[self.sheet_axis] if name == "faces" else 4
        return max(self.reserved.get(name, 0), max(getattr(self, name), default=0))

    def contour(self, face):
        """Return the recorded starting vertex and order when known."""
        if face in self.loops:
            return np.array([centre(self.find("Vertex", i)) for i in self.loops[face]])
        return None

    def shelled(self, shape):
        """Keep unchanged ACIS references on the original skin of a shell.

        A shell builder can copy the rim of an opening, losing OCCT object
        identity. Match only unique vertices and complete unchanged edges.
        Offset edges and new connecting edges receive no inferred IDs.
        """
        from .saved_picks import _edge

        result = self.subset(shape)
        for kind, source, target in (
            ("Vertex", self.vertices, result.vertices),
            ("Edge", self.edges, result.edges),
        ):
            missing = [i for i in source if i not in target]
            matches = _at_centres(shape, kind, [centre(source[i]) for i in missing])
            for position, candidate in matches.items():
                index = missing[position - 1]
                if kind == "Edge":
                    old, new = _edge(source[index]), _edge(candidate)
                    if not old or not any(
                        np.allclose(old[0], row, atol=occ.TOL, rtol=0.0) for row in new
                    ):
                        continue
                target[index] = candidate
        return result

    def subset(self, shape, mapped=None):
        """Keep references on unchanged parts after separating or opening a body."""
        result = Body(shape)
        for kind, table in (("Face", "faces"), ("Edge", "edges"), ("Vertex", "vertices")):
            present = {hash(item): item for item in occ.parts(shape, kind)}
            for i, original in getattr(self, table).items():
                if mapped is not None:
                    original = mapped(original)
                item = present.get(hash(original))
                if item is not None and item.IsSame(original):
                    getattr(result, table)[i] = item
        result.align_u = {i: u for i, u in self.align_u.items() if i in result.faces}
        result.loops = {
            i: loop for i, loop in self.loops.items() if i in result.faces and set(loop) <= result.vertices.keys()
        }
        result.rims = {i: rim for i, rim in self.rims.items() if i in result.edges and rim[0] in result.vertices}
        result.edge_faces = {i: f for i, f in self.edge_faces.items() if i in result.edges and f in result.faces}
        return result

    def find(self, kind, index):
        entries = {"Face": self.faces, "Edge": self.edges, "Vertex": self.vertices}[kind]
        if index not in entries:
            raise ValueError(
                f"Unresolved CST {kind.lower()} ID {index} after modelling. "
                "Use a coordinate pick or import the final STEP assembly."
            )
        if kind == "Vertex":
            for vid, start in self.rims.values():
                if vid == index:
                    return BRepBuilderAPI_MakeVertex(occ.point(start)).Vertex()
        return entries[index]

    def transformed(self, matrix, offset):
        shape, mapped = occ.transformation(self.shape, matrix, offset)
        result = Body(
            shape,
            reserved=self.reserved.copy(),
            loops=self.loops.copy(),
            align_u={i: matrix @ u for i, u in self.align_u.items()},
            block=self.block.transformed(matrix, offset) if self.block else None,
            sheet=self.sheet.transformed(matrix, offset) if self.sheet else None,
            rims={n: (i, matrix @ start + offset) for n, (i, start) in self.rims.items()},
            edge_faces=self.edge_faces.copy(),
            local_edits=self.local_edits,
            brick_order=self.brick_order,
            mirrored_odd_edit=self.mirrored_odd_edit,
            edge_feature=self.edge_feature.transformed(matrix, offset) if self.edge_feature else None,
            blended_sheet=self.blended_sheet.transformed(matrix, offset) if self.blended_sheet else None,
        )
        # ModifiedShape can return a forward copy of a reversed face.
        # Take orientation from the transformed solid, including after mirrors.
        for kind, name in (("Face", "faces"), ("Edge", "edges"), ("Vertex", "vertices")):
            present = {hash(item): item for item in occ.parts(shape, kind)}
            for i, old in getattr(self, name).items():
                updated = mapped(old)
                if not updated.IsNull():
                    item = present.get(hash(updated))
                    if item is not None and item.IsSame(updated):
                        getattr(result, name)[i] = item
        return result

    def _inherit_edge_faces(self, parent, edge_offset=0, face_offset=0):
        """Preserve EdgeCenter's adjacent face when Boolean IDs are offset."""
        # Match the ordering in edge_axes *before* the operation. A merged
        # neighbour can acquire a higher ID from the other operand.
        preferences = parent.edge_faces.copy()
        indices = {hash(edge): i for i, edge in parent.edges.items()}
        for i in sorted(parent.faces, reverse=True):
            for edge in occ.parts(parent.faces[i], "Edge"):
                old = indices.get(hash(edge))
                if old is not None and edge.IsSame(parent.edges[old]):
                    preferences.setdefault(old, i)
        for old, i in preferences.items():
            edge, face = old + edge_offset, i + face_offset
            if edge in self.edges and face in self.faces and any(
                e.IsSame(self.edges[edge]) for e in occ.parts(self.faces[face], "Edge")
            ):
                self.edge_faces[edge] = face

    def modified(self, builder, tool=None, operation=None, *, face_offset=False, shape=None):
        """Recover unambiguous descendants with their final orientation.

        CST puts the tool's identifiers before the target's. This happens
        even for subtraction of a disjoint solid. OpenCASCADE instead keeps
        references to original subshapes and supplies a modification history.
        """
        result = Body(builder.Shape() if shape is None else shape)
        axial = identify(self, tool, operation) if tool and operation != "imprint" else None
        if tool and not axial and brick_picks.assign(result, self, tool, operation):
            return result
        if axial and operation == "intersect":
            axial.assign(result, self, tool)
            return result
        for kind, name in (("Face", "faces"), ("Edge", "edges"), ("Vertex", "vertices")):
            table = getattr(result, name)
            present = {hash(item): item for item in occ.parts(result.shape, kind)}
            source = getattr(self, name)
            tools = getattr(tool, name) if tool else {}
            offset = tool.id_limit(name) if tool else 0
            if operation == "imprint" and self.sheet_axis is not None:
                # The collapsed XY brick has extra vertex aliases for the
                # original volume. They do not survive an imprint.
                source = {i: item for i, item in source.items() if i <= self.id_limit(name)}
            if tool and not offset:
                offset = sum(1 for _ in occ.parts(tool.shape, kind))
            if tool:
                result.reserved[name] = offset + self.id_limit(name)

            def descendants(entries):
                for index, original in entries.items():
                    # The OCCT offset builder reports the new surface and
                    # each trimmed neighbour through Generated.
                    changed = list(builder.Generated(original) if face_offset else builder.Modified(original))
                    if not changed and not builder.IsDeleted(original):
                        changed = [original]
                    if len(changed) == 1:
                        entity = present.get(hash(changed[0]))
                        if entity is not None and entity.IsSame(changed[0]):
                            yield index, entity, not original.IsSame(entity)

            for index, entity, _ in descendants(source):
                if index > 0:
                    table[index + offset] = entity
                    if kind == "Face" and index in self.align_u:
                        result.align_u[index + offset] = self.align_u[index]
            if tool and not axial and operation != "imprint":
                # Newly cut edges in the second body can be renumbered by
                # ACIS. Never infer a reference from OCC's traversal order.
                for index, entity, changed in descendants(tools):
                    if index <= 0 or any(entity.IsSame(item) for item in table.values()):
                        continue
                    if (
                        changed
                        and operation != "intersect"
                        and not np.allclose(occ.bounds(entity), occ.bounds(tools[index]), atol=occ.TOL, rtol=0)
                    ):
                        continue
                    table[index] = entity
                    if kind == "Face" and index in tool.align_u:
                        result.align_u[index] = tool.align_u[index]
        if self.rims:
            de = tool.id_limit("edges") if tool else 0
            dv = tool.id_limit("vertices") if tool else 0
            result.rims = {
                n + de: (i + dv, start)
                for n, (i, start) in self.rims.items()
                if n + de in result.edges and i + dv in result.vertices
            }
        if face_offset:
            result.loops = {
                i: loop
                for i, loop in self.loops.items()
                if i in result.faces and all(v in result.vertices for v in loop)
            }
            result.edge_faces = {i: f for i, f in self.edge_faces.items() if i in result.edges and f in result.faces}
            for n, (vid, start) in list(result.rims.items()):
                old, new = self.edges[n], result.edges[n]
                # Carry the CST seam in the same radial direction when
                # either the radius or the cap elevation changes.
                if all(BRepAdaptor_Curve(edge).GetType() == GeomAbs_Circle for edge in (old, new)):
                    radius = circle(new).Radius()
                    result.rims[n] = (vid, centre(new) + radius * occ.unit(start - centre(old)))
                else:
                    del result.rims[n]
        if axial:
            axial.assign(result, self, tool)
        if tool and operation == "add" and not axial:
            result._inherit_edge_faces(self, tool.id_limit("edges"), tool.id_limit("faces"))
            result._inherit_edge_faces(tool)
        if tool and operation == "imprint":
            from . import imprint_picks

            imprint_picks.assign(result, self, tool, builder)
        return result


def _at_centres(shape, kind, positions):
    elements = list(occ.parts(shape, kind))
    if not elements or not len(positions):
        return {}
    # A polygon can have thousands of sides. Require a unique match even
    # for small separations, without scanning every side for every ID.
    tree = cKDTree([centre(item) for item in elements])
    matches = tree.query_ball_point(positions, 10 * occ.TOL)
    return {index: elements[ids[0]] for index, ids in enumerate(matches, 1) if len(ids) == 1}


def box(lo, hi):
    """Number the six faces and the rings on the top and bottom caps."""
    shape = occ.box(lo, hi)
    vertices = np.where(BRICK_VERTICES, hi, lo)
    edges = np.array([vertices[[i - 1, j - 1]].mean(axis=0) for i, j in BRICK_EDGES])
    faces = np.tile((lo + hi) * 0.5, (6, 1))
    for i, (axis, side) in enumerate(BRICK_FACES):
        faces[i, axis] = (lo, hi)[side][axis]
    x, _, z = np.eye(3)
    axes = dict(enumerate((x, x, z, -z, -z, z), 1))
    return Body(
        shape,
        _at_centres(shape, "Face", faces),
        _at_centres(shape, "Edge", edges),
        _at_centres(shape, "Vertex", vertices),
        dict(enumerate(BRICK_LOOPS, 1)),
        axes,
        Block(lo, np.eye(3), hi - lo),
    )


def plane_u(w, *, oriented=False):
    """Initial direction of a fitted sketch plane or an oriented wall."""
    x, y, _ = np.eye(3)
    if not oriented:
        w = w * np.sign(w[np.argmax(abs(w))])
    return np.cross(x, w) if abs(w[1]) >= np.sqrt(3) / 2 - 1e-12 else np.cross(y, w)


def thickened_rectangle(source, shape, side):
    """Recover the picks of a CST wall made from a zero-thickness Brick."""
    # In the wall's own frame each vertex on the back has the next ID
    # on the front. CST uses the same order for all three offset modes.
    # The second in-plane direction flips on reversal or reflection.
    n = occ.plane_normal(source.shape)
    x, _, z = source.sheet.basis.T
    u = (z, x, -x)[source.sheet_axis]
    v = np.cross(u, n)
    basis = np.array([n, u, v])
    local = (np.array([centre(item) for item in occ.parts(shape, "Vertex")]) - source.sheet.origin) @ basis.T
    bits = (np.arange(8)[:, None] & np.array([1, 2, 4])) != 0
    points = source.sheet.origin + np.where(bits, local.max(axis=0), local.min(axis=0)) @ basis
    edges = ((1, 2), (1, 3), (1, 5), (2, 4), (3, 4), (2, 6), (3, 7), (5, 6), (5, 7), (4, 8), (6, 8), (7, 8))
    # Extruding one of the four side faces starts at the diagonally
    # opposite corner if the offset extends behind the original sheet.
    faces = [(2, 4, 3, 1), (6, 2, 1, 5), (5, 1, 3, 7), (2, 6, 8, 4), (4, 8, 7, 3), (8, 6, 5, 7)]
    if side != "outside":
        for i in (0, 1, 4, 5):
            faces[i] = faces[i][2:] + faces[i][:2]
    # The two parallel caps share the original plane's parameter axis.
    cap = next(iter(source.align_u.values()))
    a, b = plane_u(-v, oriented=True), plane_u(-u, oriented=True)
    return Body(
        shape,
        _at_centres(shape, "Face", points[np.array(faces) - 1].mean(axis=1)),
        _at_centres(shape, "Edge", points[np.array(edges) - 1].mean(axis=1)),
        _at_centres(shape, "Vertex", points),
        dict(enumerate(faces, 1)),
        dict(enumerate((a, b, cap, cap, -b, -a), 1)),
    )


def polygonal_extrusion(shape, points, delta, cap_u):
    """Number an extrusion by the contour's ordered edges and profile normal."""
    axis = occ.unit(delta)
    relative = points - points[0]
    if np.sum(np.cross(relative, np.roll(relative, -1, axis=0)), axis=0) @ axis < 0:
        # CST reverses the first segment too. The initial vertex then
        # becomes its other endpoint, including for negative extrusions.
        points = np.roll(points[::-1], 2, axis=0)
    # Point-list extrusions number the side faces starting with the closing
    # segment, then the top and bottom caps.
    n = len(points)
    mid = (points + np.roll(points, -1, axis=0)) / 2
    faces = _at_centres(shape, "Face", mid[::-1] + delta / 2)
    for f in occ.parts(shape, "Face"):
        direction = normal(f) @ axis
        if abs(direction) > 1 - 1e-10:
            faces[n + (1 if direction > 0 else 2)] = f
    # The first side contributes a complete loop. Successive sides share
    # a vertical edge with the previous one, and the final side shares two.
    edges = [mid[-1] + delta, points[-1] + delta / 2, mid[-1], points[0] + delta / 2]
    vertices = [points[0] + delta, points[-1] + delta, points[-1], points[0]]
    for i in range(n - 2, 0, -1):
        edges.extend([mid[i] + delta, points[i] + delta / 2, mid[i]])
        vertices.extend([points[i] + delta, points[i]])
    edges.extend([mid[0] + delta, mid[0]])
    # Store each oriented face loop too. The two cap loops start at
    # different vertices, which matters when a second extrusion uses one.
    top = [1, 2, *range(5, 2 * n, 2)]
    base = [4, 3, *range(6, 2 * n + 1, 2)]
    loops = {i + 1: (top[i], top[(i + 1) % n], base[(i + 1) % n], base[i]) for i in range(n)}
    loops[n + 1] = (top[1], top[0], *top[:1:-1])
    loops[n + 2] = (base[-1], *base[:-1])
    axes = dict(enumerate((np.roll(points, -1, axis=0) - points)[::-1], 1))
    if cap_u is not None:
        axes[n + 1] = axes[n + 2] = cap_u
    return Body(shape, faces, _at_centres(shape, "Edge", edges), _at_centres(shape, "Vertex", vertices), loops, axes)


def faceted_cylinder(shape, start, end, radial, bottom, top):
    """Track side, rim and axial picks on a single faceted barrel.

    The first side closes the polygon. Its lower cap, side and upper cap
    are numbered 1, 2 and 3, as for CST's smooth cylinder. The remaining
    sides and the associated edges are visited in reverse angular order.
    """
    body = capped(shape, start, end, radial[1])
    if min(bottom, top) <= occ.TOL:
        return body
    lower = (start + bottom * radial)[::-1]
    upper = (end + top * radial)[::-1]
    low_mids = (lower + np.roll(lower, 1, axis=0)) / 2
    high_mids = (upper + np.roll(upper, 1, axis=0)) / 2
    # Centroid of each straight sided trapezoid along its median.
    t = (bottom + 2 * top) / (3 * (bottom + top))
    centres = low_mids + t * (high_mids - low_mids)
    for i, side in _at_centres(shape, "Face", centres).items():
        number = 2 if i == 1 else i + 2
        body.faces[number] = side
        if bottom == top:
            body.align_u[number] = start - end
    vertical = (lower + upper) / 2
    vertices = [lower[-1], upper[-1]]
    edges = [vertical[-1]]
    for i in range(len(radial) - 1):
        vertices.extend((upper[i], lower[i]))
        edges.extend((high_mids[i], vertical[i], low_mids[i]))
    edges.extend((high_mids[-1], low_mids[-1]))
    if top != bottom:
        # The last two edges of the closing cone facet are traversed
        # in the opposite direction from a constant-radius barrel.
        vertices[-2:] = reversed(vertices[-2:])
        edges[-5:] = [low_mids[-2], low_mids[-1], high_mids[-2], vertical[-2], high_mids[-1]]
    body.vertices = _at_centres(shape, "Vertex", vertices)
    body.edges = _at_centres(shape, "Edge", edges)
    return body


def faceted_tube(shape, start, end, radial, outer, inner):
    """CST interleaves the two barrels in pairs of successive sectors.

    Each sector contributes an inner and an outer face. The first closing
    walls each introduce a vertical seam. The other walls reuse one edge,
    except at the final closure where both vertical edges already exist.
    """
    body = capped(shape, start, end, radial[1])
    n = len(radial)
    outside = np.array([start, end])[:, None, :] + outer * radial
    inside = np.array([end, start])[:, None, :] + inner * radial
    side_centres, edges, vertices, directions = [], [], [], []
    for i in reversed(range(n)):
        j = (i + 1) % n
        order = (outside, inside) if i % 4 < 2 else (inside, outside)
        for ring in order:
            a, b = ring
            side_centres.append((a[i] + b[i] + a[j] + b[j]) / 4)
            directions.append(a[i] - b[i])
            if j == 0:
                edges.append((a[0] + b[0]) / 2)
                vertices.extend((a[0], b[0]))
            if i > 1 or (i == 1 and ring is outside):
                edges.extend(((b[i] + b[j]) / 2, (b[i] + a[i]) / 2, (a[i] + a[j]) / 2))
                vertices.extend((b[i], a[i]))
    # At the seam CST finishes the upper rim before the lower one.
    low, high = outside
    inner_high, inner_low = inside
    vertices.extend((inner_high[1], inner_low[1]))
    edges.extend(
        (
            (inner_high[1] + inner_high[2]) / 2,
            (inner_high[0] + inner_high[1]) / 2,
            (high[0] + high[1]) / 2,
            (inner_low[1] + inner_low[2]) / 2,
            (inner_low[1] + inner_high[1]) / 2,
            (low[0] + low[1]) / 2,
            (inner_low[0] + inner_low[1]) / 2,
        )
    )
    for i, face in _at_centres(shape, "Face", side_centres).items():
        number = 2 if i == 1 else i + 2
        body.faces[number] = face
        body.align_u[number] = directions[i - 1]
    body.vertices = _at_centres(shape, "Vertex", vertices)
    body.edges = _at_centres(shape, "Edge", edges)
    return body


def capped(shape, start, end, seam=None):
    """CST sweeps a cylinder from the lower cap, including any bore."""
    body = Body(shape)
    axis = occ.unit(end - start)
    sides = []
    for face in occ.parts(shape, "Face"):
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() == GeomAbs_Plane and abs(normal(face) @ axis) > 1 - 1e-10:
            upper = normal(face) @ axis > 0
            index = 3 if upper else 1
            body.faces[index] = face
            if seam is not None:
                body.align_u[index] = seam if upper else -seam
        else:
            sides.append(face)
    if len(sides) in (1, 2):
        if len(sides) == 1 and len(body.faces) == 1:
            body.vertices.update(_at_centres(shape, "Vertex", (start, end)))
        for i, face in enumerate(sorted(sides, key=lambda f: -occ.properties(f)[0])):
            body.faces[2 * (i + 1)] = face
        for index in (1, 3):
            if index in body.faces:
                edges = occ.parts(body.faces[index], "Edge")
                for edge in sorted(edges, key=lambda e: -occ.properties(e)[0]):
                    number = len(body.edges) + 1
                    body.edges[number] = edge
                    vertex, *others = occ.parts(edge, "Vertex")
                    if not others:
                        body.vertices[number] = vertex
        # A bored cylinder and a frustum use a common sense on all
        # circumferences. A plain cylinder uses the two cap senses.
        if len(sides) == 2:
            body.edge_faces = {1: 2, 2: 1, 3: 3, 4: 4}
        elif len(body.edges) == 2:
            from OCP.GeomAbs import GeomAbs_Cone

            body.edge_faces = {1: 2 if BRepAdaptor_Surface(sides[0]).GetType() == GeomAbs_Cone else 1, 2: 3}
    return body


def primitive(solid):
    """Rebuild the same analytic primitive in model millimetres for history edits."""
    lo, hi = np.array([solid.lo, solid.hi]) * 1000
    if solid.kind == "brick":
        body = box(lo, hi)
        if solid.extrusion_face:
            axis, side = BRICK_FACES[solid.extrusion_face - 1]
            delta = np.eye(3)[axis] * (hi[axis] - lo[axis]) * (1 if side else -1)
            points = body.contour(solid.extrusion_face) - delta
            return polygonal_extrusion(body.shape, points, delta, body.align_u[solid.extrusion_face])
        return body
    centre = (lo + hi) / 2
    if solid.kind == "sphere":
        shape = BRepPrimAPI_MakeSphere(occ.point(centre), solid.radius * 1000).Shape()
        return Body(shape, {1: next(occ.parts(shape, "Face"))})
    if solid.kind != "cylinder":
        raise ValueError(f"Unsupported CAD primitive {solid.kind}")
    axis = solid.axis
    a, b = centre.copy(), centre.copy()
    a[axis], b[axis] = lo[axis], hi[axis]
    # A smooth cylinder uses a different seam when it has a bore. The
    # seam is exposed by PickCirclepointFromId and by the rim vertex IDs.
    seam = ((0, 0, -1), (1, 0, 0), (1, 0, 0))[axis]
    if solid.inner_radius and axis != 2:
        seam = (0, 0, 1)
    frame = gp_Ax2(occ.point(a), gp_Dir(*np.eye(3)[axis]), gp_Dir(*seam))

    def cylinder(radius):
        return BRepPrimAPI_MakeCylinder(frame, radius * 1000, hi[axis] - lo[axis]).Shape()

    shape = cylinder(solid.radius)
    if solid.inner_radius:
        shape = occ.boolean("subtract", shape, [cylinder(solid.inner_radius)]).Shape()
    return capped(shape, a, b, np.array(seam))
