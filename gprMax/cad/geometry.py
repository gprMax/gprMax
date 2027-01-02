"""Construct exact CAD sheets and solids.

Lengths in this API are metres, angles are degrees. The optional OpenCASCADE
binding is loaded on first construction. Geometry is immutable and can be
reused across domains without keeping a file or a CAD session alive.
"""

import zlib
from base64 import b64decode, b64encode
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .sketch import Sketch as _Sketch
from .transforms import Placement
from .wcs import WCS as _WCS
from .wcs import coordinates


def decode_shape(brep):
    from . import occ

    return occ.load(zlib.decompress(b64decode(brep)))


@dataclass(frozen=True)
class CADCurve:
    """An exact, directed edge. Query its length or sample its position in metres."""

    brep: str = field(repr=False)

    @classmethod
    def from_edge(cls, edge):
        from . import occ

        return cls(b64encode(zlib.compress(occ.dump(edge))).decode("ascii"))

    def shape(self):
        from . import occ

        return occ.cast(decode_shape(self.brep), "Edge")

    @property
    def length(self):
        from . import occ

        return occ.properties(self.shape(), 1)[0] * 1e-3

    def sample(self, count=50):
        """Return xyz points spaced uniformly in curve parameter."""
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.TopAbs import TopAbs_REVERSED

        edge = self.shape()
        curve = BRepAdaptor_Curve(edge)
        parameter = np.linspace(curve.FirstParameter(), curve.LastParameter(), count)
        if edge.Orientation() == TopAbs_REVERSED:
            parameter = parameter[::-1]
        return np.array([curve.Value(t).Coord() for t in parameter]) / 1000


@dataclass(frozen=True)
class CADGeometry(Placement):
    """A placed sheet or solid, including disjoint pieces with the same material.

    Construct with the factories below or from an OpenCASCADE shape. Add to
    a bounded 3D DGTD domain or subgrid. Sheets require a wall material.
    The portable BRep is kept in millimetres until the final mesh conversion.
    """

    WCS = _WCS
    Sketch = _Sketch

    dimension: int
    bounds: tuple
    centroid: tuple
    area: float
    volume: float
    brep: str = field(repr=False)
    material_id: str | None = None
    material_ids: tuple | None = None
    sheet_area: float = 0.0

    @classmethod
    def from_shape(cls, shape, *, material_id=None, material_ids=None):
        """Take a copy of an OCP TopoDS shape expressed in millimetres."""
        from . import occ

        occ.check(shape, "CAD construction")
        dim = occ.dimension(shape)
        mass, centre = occ.properties(shape, dim)
        if mass <= 0 or not np.isfinite(mass):
            raise ValueError("CAD geometry must have positive finite measure")
        area = mass if dim == 2 else occ.properties(shape, 2)[0]
        sheets = list(occ.free_faces(shape)) if dim == 3 else []
        sheet_area = occ.properties(occ.compound(sheets), 2)[0] if sheets else 0
        return cls(
            dim,
            tuple(map(tuple, occ.bounds(shape) / 1000)),
            tuple(centre / 1000),
            area * 1e-6,
            mass * 1e-9 if dim == 3 else 0.0,
            b64encode(zlib.compress(occ.dump(shape))).decode("ascii"),
            material_id,
            tuple(material_ids) if material_ids is not None else None,
            (sheet_area if dim == 3 else area) * 1e-6,
        )

    @classmethod
    def _reference(cls, shape):
        """Carry a point or a wire through placement, without inventing volume."""
        from . import occ

        occ.check(shape, "CAD marker", dimensions=(0, 1))
        bounds = occ.bounds(shape) / 1000
        return cls(
            occ.dimension(shape),
            tuple(map(tuple, bounds)),
            tuple(bounds.mean(axis=0)),
            0.0,
            0.0,
            b64encode(zlib.compress(occ.dump(shape))).decode("ascii"),
        )

    @property
    def hybrid(self):
        """True for a single named object with both volume and sheet portions."""
        return self.dimension == 3 and self.sheet_area > 0

    def parts(self):
        """Yield homogeneous pieces for assigning volume and sheet mesh groups."""
        if not self.hybrid:
            yield self
            return
        from . import occ

        for part in occ.components(self.shape()):
            yield CADGeometry.from_shape(part, material_id=self.material_id, material_ids=self.material_ids)

    def shape(self):
        """Return a new OCP boundary representation in millimetres."""
        return decode_shape(self.brep)

    def tessellate(self, deflection=None, angle=0.14):
        """Return oriented triangles for display, with an optional chord error in metres."""
        from .query import tessellate

        return tessellate(self.shape(), deflection, angle)

    def contains(self, points, *, surface=False, tolerance=1e-10):
        """Classify an array of xyz points in metres against this body or its boundary."""
        from .query import contains

        if self.hybrid:
            return np.logical_or.reduce(
                [part.contains(points, surface=surface, tolerance=tolerance) for part in self.parts()]
            )
        return contains(self.shape(), points, surface=surface, tolerance=tolerance)

    def face_at(self, point, *, wcs=None, tolerance=1e-10):
        """Select one face as a sheet by a point in global or working coordinates."""
        from .query import face_at

        position = point if wcs is None else wcs.point(point)
        return self._derived(face_at(self.shape(), position, tolerance), None, None)

    def extremal_face(self, side):
        """Select a unique outermost planar face on a Cartesian side."""
        from . import occ

        if side not in ("x-", "x+", "y-", "y+", "z-", "z+"):
            raise ValueError("sheet_faces must specify x-, x+, y-, y+, z- or z+")
        axis = "xyz".index(side[0])
        level = self.bounds[int(side[1] == "+")][axis] * 1000
        candidates = [
            f for f in occ.parts(self.shape(), "Face") if np.max(np.abs(occ.bounds(f)[:, axis] - level)) <= occ.TOL
        ]
        if self.dimension != 3 or len(candidates) != 1:
            raise ValueError(f"Expected one extremal planar face at {side}")
        return self._derived(candidates[0], None, None)

    def workplane(self, *, u=None):
        """Centre a right-handed working frame on a single planar face."""
        from . import occ

        faces = list(occ.parts(self.shape(), "Face"))
        if len(faces) != 1 or self.dimension != 2:
            raise ValueError("Select one planar face with face_at() before creating a workplane")
        return self.WCS(self.centroid, normal=occ.plane_normal(faces[0]), u=u)

    def assigned(self, *, material_id=None, material_ids=None):
        """Assign a scalar material or global Cartesian diagonal material IDs."""
        return replace(
            self, material_id=material_id, material_ids=tuple(material_ids) if material_ids is not None else None
        )

    @property
    def kwargs(self):
        record = dict(brep=self.brep, dimension=self.dimension)
        if self.material_id is not None:
            record["material_id"] = self.material_id
        if self.material_ids is not None:
            record["material_ids"] = self.material_ids
        return record

    @classmethod
    def box(cls, p1, p2, *, wcs=None, material_id=None, material_ids=None):
        """Construct a rectangular solid between opposite corners."""
        from . import occ

        lo, hi = np.sort([occ.xyz(p1), occ.xyz(p2)], axis=0) * 1000
        shape = occ.box(lo, hi)
        if wcs is not None:
            shape = occ.transform(shape, wcs.basis, np.asarray(wcs.origin) * 1000)
        return cls.from_shape(shape, material_id=material_id, material_ids=material_ids)

    @classmethod
    def cylinder(cls, p1, p2, radius, *, inner_radius=0, wcs=None, material_id=None, material_ids=None):
        """Construct a cylinder or tube between cap centres."""
        from . import occ

        if wcs is not None:
            p1, p2 = wcs.point(p1), wcs.point(p2)
        start, end = occ.xyz(p1), occ.xyz(p2)
        if inner_radius:
            from .profiles import disk

            frame = _WCS(start, normal=end - start)
            profile = disk(start * 1000, frame.u, frame.v, radius * 1000, inner_radius * 1000)
            shape = occ.extrude(profile, (end - start) * 1000)
        else:
            shape = occ.cylinder(start * 1000, end * 1000, radius * 1000)
        return cls.from_shape(shape, material_id=material_id, material_ids=material_ids)

    @classmethod
    def disk(cls, centre, radius, *, inner_radius=0, wcs=None, material_id=None, material_ids=None):
        """Create a circular or annular sheet parallel to the working uv plane."""
        from . import occ
        from .profiles import disk

        frame = _WCS() if wcs is None else wcs
        origin = occ.xyz(frame.point(centre)) * 1000
        shape = disk(origin, frame.u, frame.v, radius * 1000, inner_radius * 1000)
        return cls.from_shape(shape, material_id=material_id, material_ids=material_ids)

    def write_brep(self, path):
        """Export this shape to an OpenCASCADE boundary representation."""
        from .io.exchange import write_brep

        return write_brep(self, path)

    def write_step(self, path):
        """Export this shape for inspection without replacing an existing file."""
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        writer = STEPControl_Writer()
        if writer.Transfer(self.shape(), STEPControl_AsIs) != IFSelect_RetDone:
            raise ValueError("Could not transfer CAD geometry to STEP")
        if writer.Write(str(path)) != IFSelect_RetDone:
            raise OSError(f"Could not write {path}")
        return path

    @classmethod
    def polygon(cls, points, *, holes=(), wcs=None, material_id=None, material_ids=None):
        """Make a sheet from planar vertices. Pairs lie on the working uv plane."""
        from . import occ

        def loop(vertices):
            if isinstance(vertices, _Sketch):
                return vertices._wire(wcs, close=True)
            pts = coordinates(vertices, planar=True)
            if wcs is not None:
                pts = wcs.point(pts)
            return occ.polygon(pts * 1000)

        shape = occ.face(loop(points), [loop(h) for h in holes])
        return cls.from_shape(shape, material_id=material_id, material_ids=material_ids)

    def _derived(self, shape, material_id, material_ids):
        if self.dimension < 2:
            return CADGeometry._reference(shape)
        if material_id is None and material_ids is None:
            material_id, material_ids = self.material_id, self.material_ids
        return CADGeometry.from_shape(shape, material_id=material_id, material_ids=material_ids)

    def extrude(self, vector, *, wcs=None, material_id=None, material_ids=None):
        """Extrude a sheet by a displacement or a signed height along working w."""
        from . import occ

        if self.dimension != 2:
            raise ValueError("Extrusion needs a sheet")
        if np.ndim(vector) == 0:
            vector = (0, 0, vector)
        if wcs is not None:
            vector = wcs.vector(vector)
        shape = occ.extrude(self.shape(), occ.xyz(vector) * 1000)
        return self._derived(shape, material_id, material_ids)

    def thicken(self, thickness, *, side="outside", material_id=None, material_ids=None):
        """Give a sheet a positive thickness in metres along its local normals.

        Outside follows the oriented normal, inside goes against it, and
        centered puts half the thickness on each side of the sheet.
        """
        from . import occ

        shape = occ.thicken(self.shape(), 1000 * float(thickness), side)
        return self._derived(shape, material_id, material_ids)

    def revolve(self, origin, axis, angle=360, *, wcs=None, material_id=None, material_ids=None):
        """Revolve a sheet about an axis through origin by an angle in degrees."""
        from . import occ

        if self.dimension != 2:
            raise ValueError("Revolution needs a sheet")
        if wcs is not None:
            origin, axis = wcs.point(origin), wcs.vector(axis)
        shape = occ.revolve(self.shape(), occ.xyz(origin) * 1000, axis, angle)
        return self._derived(shape, material_id, material_ids)

    def sweep(self, path, *, wcs=None, material_id=None, material_ids=None):
        """Sweep a sheet along a line or a smooth path through the supplied points."""
        from . import occ
        from .profiles import spline

        if self.dimension != 2:
            raise ValueError("Sweep needs a sheet")
        if isinstance(path, _Sketch):
            wire = path._wire(wcs, close=False)
        else:
            points = (wcs.point(path) if wcs is not None else coordinates(path)) * 1000
            if points.ndim != 2 or len(points) < 2:
                raise ValueError("A sweep path needs at least two points")
            edge = occ.line(*points) if len(points) == 2 else spline(points)
            wire = occ.wire([edge])
        shape = occ.sweep(self.shape(), wire)
        return self._derived(shape, material_id, material_ids)

    @staticmethod
    def loft(profiles, *, ruled=False, material_id=None, material_ids=None):
        """Join simple, closed sheet sections in global space to form one solid."""
        from . import occ

        profiles = tuple(profiles)
        if len(profiles) < 2:
            raise ValueError("A loft needs at least two profiles")
        wires = []
        for profile in profiles:
            loops = list(occ.parts(profile.shape(), "Wire"))
            if profile.dimension != 2 or len(loops) != 1:
                raise ValueError("Loft sections must each have one closed contour")
            wires.append(loops[0])
        return profiles[0]._derived(occ.loft(wires, ruled=ruled), material_id, material_ids)

    def boolean(self, operation, other, *, material_id=None, material_ids=None):
        """Add, subtract, intersect or imprint bodies, inheriting this body's material."""
        from . import occ

        operation = operation.lower()
        if operation == "imprint":
            _, result = occ.imprint(self.shape(), other.shape())
        elif operation not in ("add", "subtract", "intersect"):
            raise ValueError("Expected add, subtract, intersect or imprint")
        elif self.hybrid or other.hybrid or self.dimension != other.dimension:
            result = occ.mixed_boolean(operation, self.shape(), other.shape())
        else:
            result = occ.boolean(operation, self.shape(), [other.shape()]).Shape()
        return self._derived(result, material_id, material_ids)

    def add(self, other):
        """Return the union with another body."""
        return self.boolean("add", other)

    def subtract(self, other):
        """Cut the other body out of this one."""
        return self.boolean("subtract", other)

    def intersect(self, other):
        """Return the region common to both bodies."""
        return self.boolean("intersect", other)

    __add__ = add
    __sub__ = subtract
    __and__ = intersect

    def imprint(self, other):
        """Divide this body's boundary where it meets the other body."""
        return self.boolean("imprint", other)

    def fillet(self, edges, radius):
        """Round edges picked by points, axis, 'vertical' or 'all'. Radius is in metres."""
        from . import topology
        from .operations.features import rounded

        shape = self.shape()
        edit = rounded(shape, topology.edges(shape, edges), 1000 * radius)
        return self._derived(edit.Shape(), None, None)

    def chamfer(self, edges, distance, *, angle=45, reference=None):
        """Bevel picked edges. For an angled cut, pick the reference face by a point."""
        from . import topology
        from .operations.features import rounded

        if not 0 < angle < 90:
            raise ValueError("Expected a chamfer angle between 0 and 90 degrees")
        shape = self.shape()
        face = topology.select(shape, "Face", reference)[0] if reference is not None else None
        edit = rounded(
            shape,
            topology.edges(shape, edges),
            1000 * distance,
            fillet=False,
            angle=angle,
            reference=face,
        )
        return self._derived(edit.Shape(), None, None)

    def offset_faces(self, points, distance, *, remove_inverted=False):
        """Offset picked faces together, positive outwards, in metres."""
        from .operations.offset import offset_faces
        from .topology import select

        if not np.isfinite(distance):
            raise ValueError("Expected a finite offset in metres")
        if distance == 0:
            return self
        shape = self.shape()
        selected = [(face, distance * 1000) for face in select(shape, "Face", points)]
        moved, _, _ = offset_faces(shape, selected, remove_inverted=remove_inverted)
        return self._derived(moved, None, None)

    def remove_faces(self, points):
        """Remove a feature and extend adjacent faces to heal the solid."""
        from .operations.features import remove_faces
        from .topology import select

        shape = self.shape()
        edit = remove_faces(shape, select(shape, "Face", points))
        return self._derived(edit.Shape(), None, None)

    def shell(self, thickness, *, openings=None):
        """Hollow a solid, opening the picked faces. Negative thickness grows inward."""
        from .operations.features import shell
        from .topology import select

        if not np.isfinite(thickness) or thickness == 0 or self.dimension != 3:
            raise ValueError("A shell needs a solid and a finite nonzero thickness")
        shape = self.shape()
        faces = [] if openings is None else select(shape, "Face", openings)
        return self._derived(shell(shape, faces, thickness * 1000), None, None)

    def bend(self, radius, *, interval=None, wcs=None):
        """Bend a sheet, layer or uniform rail along u about the v axis. Lengths are in metres."""
        from . import occ
        from .operations.bending import bend_layer

        frame = _WCS() if wcs is None else wcs
        axes, origin = np.array(frame.basis), np.array(frame.origin) * 1000
        local = occ.transform(self.shape(), axes.T, -axes.T @ origin)
        u0, u1 = occ.bounds(local)[:, 0] if interval is None else np.asarray(interval) * 1000
        r = radius * 1000
        if not np.isfinite([u0, u1, r]).all() or u1 <= u0 or u1 - u0 >= 2 * np.pi * abs(r):
            raise ValueError("Expected a finite, positive bend extent shorter than a full turn")
        result = bend_layer(local, r, u0, u1)
        return self._derived(occ.transform(result, axes, origin), None, None)

    def project_onto(self, face):
        """Project a sheet outline onto a selected plane or cylinder and return the curves."""
        from . import occ
        from .operations.projection import project_edges
        from .topology import wire_edges

        targets = list(occ.parts(face.shape(), "Face"))
        if self.dimension != 2 or len(targets) != 1:
            raise ValueError("Project a sheet onto a single target face")
        return [
            CADCurve.from_edge(edge)
            for wire in occ.parts(self.shape(), "Wire")
            for edge in project_edges(wire_edges(wire), targets[0])[0]
        ]

    def transformed(
        self, *, matrix=None, origin=(0, 0, 0), translation=(0, 0, 0), wcs=None, material_id=None, material_ids=None
    ):
        """Apply a matrix about a pivot, then translate in the same coordinate system."""
        from . import occ

        matrix = np.eye(3) if matrix is None else np.asarray(matrix, dtype=float)
        if wcs is not None:
            axes = np.asarray(wcs.basis)
            matrix = axes @ matrix @ axes.T
            origin, translation = wcs.point(origin), wcs.vector(translation)
        centre = occ.xyz(origin) * 1000
        offset = centre - matrix @ centre + occ.xyz(translation) * 1000
        return self._derived(occ.transform(self.shape(), matrix, offset), material_id, material_ids)

    def translated(self, vector, *, wcs=None):
        """Displace a copy by a vector in metres."""
        return self.transformed(translation=vector, wcs=wcs)

    def rotated(self, axis, angle, *, origin=(0, 0, 0), wcs=None):
        """Rotate a copy by a right-handed angle in degrees about an axis through origin."""
        from . import occ

        return self.transformed(matrix=occ.rotation(axis, angle), origin=origin, wcs=wcs)

    def mirrored(self, normal, *, origin=(0, 0, 0), wcs=None):
        """Reflect a copy across the plane through origin with the given normal."""
        from . import occ

        return self.transformed(matrix=occ.reflection(normal), origin=origin, wcs=wcs)

    def scaled(self, factors, *, origin=(0, 0, 0), wcs=None):
        """Scale a copy about origin by a single factor or three working-axis factors."""
        from . import occ

        factors = np.asarray(factors, dtype=float)
        if factors.ndim == 0:
            factors = np.repeat(factors, 3)
        return self.transformed(matrix=np.diag(occ.xyz(factors)), origin=origin, wcs=wcs)
