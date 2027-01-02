"""OpenCASCADE construction in millimetres. No Gmsh state lives in this process."""

import io
import math

import numpy as np

try:
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAlgoAPI import (
        BRepAlgoAPI_Common,
        BRepAlgoAPI_Cut,
        BRepAlgoAPI_Fuse,
        BRepAlgoAPI_Splitter,
    )
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_Transform,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipe, BRepOffsetAPI_ThruSections
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
    from OCP.BRepTools import BRepTools
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import (
        TopAbs_EDGE,
        TopAbs_FACE,
        TopAbs_SHELL,
        TopAbs_SOLID,
        TopAbs_VERTEX,
        TopAbs_WIRE,
    )
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
    from OCP.TopTools import TopTools_FormatVersion

    try:
        from OCP.TopTools import TopTools_ListOfShape
    except ImportError:  # OCCT 8
        from OCP.collections import List_TopoDS_Shape as TopTools_ListOfShape
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
except ImportError as exc:
    raise ImportError(
        "CAD construction needs cadquery-ocp-novtk. Install gprMax[cad] or gprMax[cst]."
    ) from exc

# OpenCASCADE's standard linear confusion tolerance, in its model units.
TOL = 1e-7


def xyz(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected three finite coordinates")
    return vector


def unit(values):
    vector = xyz(values)
    length = np.linalg.norm(vector)
    if not length:
        raise ValueError("A direction cannot have zero length")
    return vector / length


def point(values):
    return gp_Pnt(*xyz(values))


def box(lo, hi):
    """Build a rectangular solid from ordered opposite corners in mm."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    if np.any(np.subtract(hi, lo) <= TOL):
        raise ValueError("CAD box needs three nonzero dimensions")
    return BRepPrimAPI_MakeBox(point(lo), point(hi)).Shape()


def cylinder(start, end, radius):
    """Build a cylinder from cap centres and radius in mm."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2

    vector = np.subtract(end, start)
    axis = gp_Ax2(point(start), gp_Dir(*unit(vector)))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("CAD cylinder needs a positive radius")
    return BRepPrimAPI_MakeCylinder(axis, radius, np.linalg.norm(vector)).Shape()


def rotation(axis, angle):
    """Right-handed rotation through angle in degrees about a direction."""
    x, y, z = unit(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = math.radians(angle)
    return np.eye(3) + math.sin(a) * skew + (1 - math.cos(a)) * (skew @ skew)


def reflection(normal):
    """Reflect in a plane perpendicular to the supplied direction."""
    direction = unit(normal)
    return np.eye(3) - 2 * np.outer(direction, direction)


def transform(shape, linear, offset=(0, 0, 0)):
    return transformation(shape, linear, offset)[0]


def transformation(shape, linear, offset):
    """Return the transformed shape and a function mapping old to new subshapes."""
    linear = np.asarray(linear, dtype=float)
    if linear.shape != (3, 3) or not np.isfinite(linear).all() or not np.linalg.det(linear):
        raise ValueError("Expected a finite nonsingular 3 by 3 transformation")
    matrix = np.column_stack((linear, xyz(offset)))
    gram = linear.T @ linear
    if np.allclose(gram / gram[0, 0], np.eye(3), rtol=1e-12, atol=1e-12):
        trsf = gp_Trsf()
        trsf.SetValues(*matrix.ravel())
        # For a reflected standalone face OCCT returns the surface in
        # FORWARD orientation regardless of the original face sense.
        # Inside a parent it applies the orientation change correctly.
        if trsf.IsNegative() and shape.ShapeType() == TopAbs_FACE:
            parent = TopoDS_Compound()
            make = BRep_Builder()
            make.MakeCompound(parent)
            make.Add(parent, shape)
            builder = BRepBuilderAPI_Transform(parent, trsf, True)
            transformed = next(parts(built(builder, "transformation"), "Face"))
            return transformed, builder.ModifiedShape
        builder = BRepBuilderAPI_Transform(shape, trsf, True)
    else:
        from .affine import transform as stretch

        return stretch(shape, matrix)
    return built(builder, "transformation"), builder.ModifiedShape


def plane_normal(item):
    """Return the outward normal, including reflections and reversed faces."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_REVERSED

    surface = BRepAdaptor_Surface(cast(item, "Face"))
    if surface.GetType() != GeomAbs_Plane:
        raise ValueError("Operation needs a planar face")
    plane = surface.Plane()
    value = np.asarray(plane.Axis().Direction().Coord())
    # A mirrored plane can have a left-handed parametrisation.
    reverse = (item.Orientation() == TopAbs_REVERSED) != (not plane.Direct())
    return -value if reverse else value


def built(builder, name):
    # Some primitive builders perform their work on the first Shape call.
    shape = builder.Shape()
    if not builder.IsDone() or shape.IsNull():
        raise ValueError(f"CAD {name} failed")
    return shape


def cast(shape, kind):
    method = getattr(TopoDS, kind + "_s", None) or getattr(TopoDS, kind)
    return method(shape)


def parts(shape, kind):
    """Enumerate each topological entity once, retaining its first orientation."""
    level = {
        "Solid": TopAbs_SOLID,
        "Shell": TopAbs_SHELL,
        "Face": TopAbs_FACE,
        "Edge": TopAbs_EDGE,
        "Vertex": TopAbs_VERTEX,
        "Wire": TopAbs_WIRE,
    }[kind]
    explorer = TopExp_Explorer(shape, level)
    seen = {}
    while explorer.More():
        item = explorer.Current()
        group = seen.setdefault(hash(item), [])
        if not any(item.IsSame(previous) for previous in group):
            group.append(item)
            yield cast(item, kind)
        explorer.Next()


def dimension(shape):
    if shape is None or shape.IsNull():
        return -1
    for dim, kind in enumerate(("Solid", "Face", "Edge", "Vertex")):
        if next(parts(shape, kind), None) is not None:
            return 3 - dim
    return -1


def check(shape, name, dimensions=(2, 3)):
    dim = dimension(shape)
    if dim not in dimensions:
        raise ValueError(f"{name} produced empty geometry or unexpected dimension {dim}")
    if not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError(f"Invalid CAD topology after {name}")
    return shape


def compound(shapes):
    shapes = list(shapes)
    if len(shapes) == 1:
        return shapes[0]
    builder = BRep_Builder()
    value = TopoDS_Compound()
    builder.MakeCompound(value)
    for shape in shapes:
        builder.Add(value, shape)
    return value


def free_faces(shape):
    """Find sheet faces outside the solid hierarchy, including internal slits."""
    explorer = TopExp_Explorer(shape, TopAbs_FACE, TopAbs_SOLID)
    while explorer.More():
        yield cast(explorer.Current(), "Face")
        explorer.Next()


def components(shape):
    """Separate any volumes and free sheets without changing their placement."""
    volumes = list(parts(shape, "Solid"))
    sheets = list(free_faces(shape))
    return (compound(volumes) if volumes else None, compound(sheets) if sheets else None)


def bounds(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid() or box.IsOpen():
        raise ValueError("A finite, nonempty CAD shape is required")
    return np.array([box.CornerMin().Coord(), box.CornerMax().Coord()])


def _integration_shape(shape):
    """Keep quadrature changes separate from topology and face references.

    A single full-period extrusion can fool OCCT's integration along the
    seam, especially for an ellipse or a periodic interpolated curve. Split
    conics into quadrants for the integral and expose the knot spans of
    extruded splines to the adaptive integrator.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import (
        GeomAbs_BezierSurface,
        GeomAbs_BSplineCurve,
        GeomAbs_BSplineSurface,
        GeomAbs_Cylinder,
        GeomAbs_Ellipse,
        GeomAbs_SurfaceOfExtrusion,
    )

    ellipse = spline = convert = False
    for face in parts(shape, "Face"):
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() == GeomAbs_SurfaceOfExtrusion:
            if surface.BasisCurve().GetType() == GeomAbs_Ellipse:
                ellipse = True
            else:
                convert = True
        elif surface.GetType() in (GeomAbs_BSplineSurface, GeomAbs_BezierSurface):
            spline = True
        elif not spline and surface.GetType() == GeomAbs_Cylinder:
            # A bent sheet can have an analytic cylinder with spline-trimmed
            # holes. Fixed-order surface integration misses parts of the rim.
            spline = any(BRepAdaptor_Curve(edge).GetType() == GeomAbs_BSplineCurve for edge in parts(face, "Edge"))
    if ellipse:
        from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed

        divider = ShapeUpgrade_ShapeDivideClosed(shape)
        divider.SetNbSplitPoints(3)
        if divider.Perform():
            shape = divider.Result()
    if convert:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

        shape = built(BRepBuilderAPI_NurbsConvert(shape, True), "spline integration")
    return shape, spline or convert


def properties(shape, dim=None):
    """Return length, area or volume and corresponding centroid in model units."""
    dim = dimension(shape) if dim is None else dim
    if dim == 0:
        return 0, np.array(BRep_Tool.Pnt_s(cast(shape, "Vertex")).Coord())
    if dim == 3 and next(free_faces(shape), None) is not None:
        # Open faces have no signed volume. Including them in a surface
        # integral makes volume and centroid depend on the model origin.
        shape = compound(parts(shape, "Solid"))
    props = GProp_GProps()
    method = {3: BRepGProp.VolumeProperties_s, 2: BRepGProp.SurfaceProperties_s, 1: BRepGProp.LinearProperties_s}[dim]
    if dim > 1:
        shape, adaptive = _integration_shape(shape)
    if dim > 1 and adaptive:
        method(shape, props, Eps=1e-12)
    else:
        method(shape, props)
    return props.Mass(), np.array(props.CentreOfMass().Coord())


def dump(shape):
    """Version 1 BRep without triangulations also loads in older Gmsh workers."""
    stream = io.BytesIO()
    BRepTools.Write_s(shape, stream, False, False, TopTools_FormatVersion.TopTools_FormatVersion_VERSION_1)
    return stream.getvalue()


def load(data):
    shape = TopoDS_Shape()
    BRepTools.Read_s(shape, io.BytesIO(data), BRep_Builder())
    if shape.IsNull():
        raise ValueError("Empty CAD boundary representation")
    return shape


def shape_list(items):
    shapes = TopTools_ListOfShape()
    for item in items:
        shapes.Append(item)
    return shapes


def boolean(operation, shape, tools, *, simplify=True, tolerance=0):
    """Apply one operation to all tools. Return the builder for face lineage queries."""
    algorithms = {
        "add": BRepAlgoAPI_Fuse,
        "subtract": BRepAlgoAPI_Cut,
        "intersect": BRepAlgoAPI_Common,
        "split": BRepAlgoAPI_Splitter,
    }
    tools = tuple(tools)
    if operation not in algorithms or not tools:
        raise ValueError(f"Expected a CAD Boolean operation and tools, got {operation!r}")

    def build(source, cutters, merge):
        builder = algorithms[operation]()
        builder.SetArguments(shape_list([source]))
        builder.SetTools(shape_list(cutters))
        builder.SetNonDestructive(True)
        if tolerance:
            builder.SetFuzzyValue(float(tolerance))
        builder.Build()
        if not builder.IsDone():
            raise ValueError(f"CAD {operation} failed")
        if merge:
            builder.SimplifyResult(True, True)
        return builder

    builder = build(shape, tools, simplify and operation != "split")
    if operation == "split" or BRepCheck_Analyzer(builder.Shape()).IsValid():
        return builder
    # Unification can remove a required seam. Keep a valid partition
    # when joining coplanar or coaxial faces would open a wire.
    if simplify:
        builder = build(shape, tools, False)
        if BRepCheck_Analyzer(builder.Shape()).IsValid():
            return builder
    # Coincident periodic faces can produce a spurious solid consisting
    # of two unclosed faces, even when the kernel reports success. Split
    # full periods and repeat the operation at the original tolerance.
    from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed

    def divide(item):
        divider = ShapeUpgrade_ShapeDivideClosed(item)
        divider.SetNbSplitPoints(1)
        return divider.Result() if divider.Perform() else item

    source, cutters = divide(shape), [divide(tool) for tool in tools]
    if source is not shape or any(a is not b for a, b in zip(tools, cutters)):
        builder = build(source, cutters, False)
        if BRepCheck_Analyzer(builder.Shape()).IsValid():
            return builder
    raise ValueError(f"Invalid CAD topology after {operation}")


def imprint(shape, tool):
    """Split a body's boundary and keep its volumes and cavities intact.

    A section through the solid misses coplanar contact. Splitting the
    entire volume instead would introduce internal partitions. Ask OCCT
    for the subdivisions of the boundary, then put the resulting faces
    back into the original shells. Return the builder for pick lineage.
    """
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.TopAbs import TopAbs_INTERNAL

    sheet = dimension(shape) == 2
    boundary = shape if sheet else compound((*parts(shape, "Shell"), *free_faces(shape)))
    builder = boolean("split", boundary, [tool])
    subdivisions = [(face, list(builder.Modified(face))) for face in parts(shape, "Face")]
    if not any(len(pieces) > 1 for _, pieces in subdivisions):
        other = compound((*parts(tool, "Shell"), *free_faces(tool)))
        gap = BRepExtrema_DistShapeShape(boundary, other)
        if gap.IsDone() and gap.Value() > TOL:
            raise ValueError("Imprint needs contact between the two boundaries")
    if dimension(tool) == 2 and (
        not sheet or any(edge.Orientation() == TopAbs_INTERNAL for edge in parts(builder.Shape(), "Edge"))
    ):
        return _imprint_with_sheet(shape, subdivisions)
    if sheet:
        return builder, builder.Shape()
    replacement = BRepTools_ReShape()
    for face, pieces in subdivisions:
        if pieces:
            replacement.Replace(face, compound(pieces))
    return builder, check(replacement.Apply(shape), "imprint", (3,))


def _imprint_with_sheet(shape, subdivisions):
    """Keep the edges separating new faces and discard dangling sheet ends.

    One sheet can divide the top face of a box while ending halfway down
    the sides. Imprinting the raw section would leave isolated edges on
    those two sides. Only the line across the top divides a face in CST.
    """
    from OCP.BRepFeat import BRepFeat_SplitShape

    builder = BRepFeat_SplitShape(shape)
    for face, pieces in subdivisions:
        if len(pieces) < 2:
            continue
        seen = {}
        for piece in pieces:
            for edge in parts(piece, "Edge"):
                group = seen.setdefault(hash(edge), [])
                if any(edge.IsSame(previous) for previous in group):
                    builder.Add(edge, face)
                else:
                    group.append(edge)
    builder.Build()
    return builder, check(built(builder, "sheet imprint"), "sheet imprint", (dimension(shape),))


def mixed_boolean(operation, first, second):
    """Combine a volume and sheets while retaining the sheet portions of the result."""
    a, skin_a = components(first)
    b, skin_b = components(second)

    def combine(op, left, right):
        if left is None or right is None:
            if op == "intersect":
                return None
            return right if op == "add" and left is None else left
        result = boolean(op, left, [right]).Shape()
        return result if dimension(result) >= 2 else None

    volume = combine(operation, a, b)
    if operation == "add":
        sheets = combine("subtract", combine("add", skin_a, skin_b), volume)
    elif operation == "intersect":
        sheets = combine("add", combine("intersect", a, skin_b), combine("intersect", skin_a, b))
        sheets = combine("add", sheets, combine("intersect", skin_a, skin_b))
    elif operation == "subtract":
        sheets = combine("subtract", combine("subtract", skin_a, b), skin_b)
        # Subtracting a zero-thickness tool leaves the volume unchanged
        # and creates an internal cut, with a face on either side of it.
        sheets = combine("add", sheets, combine("intersect", volume, skin_b))
    else:
        raise ValueError(f"Unsupported mixed-dimension Boolean {operation}")
    return compound(s for s in (volume, sheets) if s is not None)


def polygon(points, close=True):
    vertices = []
    for p in points:
        p = xyz(p)
        if not vertices or np.linalg.norm(vertices[-1] - p) > TOL:
            vertices.append(p)
    if len(vertices) > 1 and np.linalg.norm(vertices[0] - vertices[-1]) <= TOL:
        vertices.pop()
        close = True
    if len(vertices) < (3 if close else 2):
        raise ValueError("Insufficient distinct polygon vertices")
    builder = BRepBuilderAPI_MakePolygon()
    for vertex in vertices:
        builder.Add(point(vertex))
    if close:
        builder.Close()
    return builder.Wire()


def wire(edges):
    builder = BRepBuilderAPI_MakeWire()
    for edge in edges:
        builder.Add(edge)
        if not builder.IsDone():
            raise ValueError("Disconnected curve segments")
    if not builder.IsDone():
        raise ValueError("Empty curve")
    return builder.Wire()


def line(a, b):
    return BRepBuilderAPI_MakeEdge(point(a), point(b)).Edge()


def face(outer, holes=()):
    """Bound a planar surface by one closed wire and optional inner loops."""
    if not outer.Closed():
        raise ValueError("A planar face needs a closed profile")
    builder = BRepBuilderAPI_MakeFace(outer, True)
    if not builder.IsDone():
        raise ValueError("Expected a planar profile")
    result = builder.Face()
    for hole in holes:
        if not hole.Closed():
            raise ValueError("An inner contour must be closed")
        area = properties(result)[0]
        for loop in (hole, cast(hole.Reversed(), "Wire")):
            builder = BRepBuilderAPI_MakeFace(result)
            builder.Add(loop)
            candidate = builder.Face()
            if 0 < properties(candidate)[0] < area and BRepCheck_Analyzer(candidate).IsValid():
                result = candidate
                break
        else:
            raise ValueError("Invalid inner contour")
    return check(result, "planar profile", (2,))


def extrude(profile, vector):
    vector = xyz(vector)
    if np.linalg.norm(vector) <= TOL:
        raise ValueError("Extrusion requires a nonzero vector")
    return built(BRepPrimAPI_MakePrism(profile, gp_Vec(*vector), True), "extrusion")


def _wall(shell, offset):
    """Intersect offset surfaces at creases, retaining sharp corners."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepOffset import BRepOffset_MakeOffset
    from OCP.GeomAbs import (
        GeomAbs_Cylinder,
        GeomAbs_Intersection,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )
    from OCP.TopAbs import TopAbs_REVERSED

    # Beyond the axis OCCT can return a valid solid with the absolute
    # value of the negative offset radius, silently thinning the wall.
    for face in parts(shell, "Face"):
        adaptor = BRepAdaptor_Surface(face)
        kind = adaptor.GetType()
        if kind == GeomAbs_Cylinder:
            surface = adaptor.Cylinder()
        elif kind == GeomAbs_Sphere:
            surface = adaptor.Sphere()
        elif kind == GeomAbs_Torus:
            surface = adaptor.Torus()
        else:
            continue
        radius = surface.MinorRadius() if kind == GeomAbs_Torus else surface.Radius()
        inward = (face.Orientation() == TopAbs_REVERSED) != (not surface.Direct())
        new_radius = radius - offset if inward else radius + offset
        if new_radius <= TOL or (kind == GeomAbs_Torus and new_radius >= surface.MajorRadius() - TOL):
            raise ValueError("Wall thickness collapses a curved surface")
    builder = BRepOffset_MakeOffset()
    builder.Initialize(shell, offset, TOL, Join=GeomAbs_Intersection, Thickening=True)
    builder.MakeOffsetShape()
    if not builder.IsDone():
        raise ValueError(f"Cannot thicken the sheet ({builder.Error()})")
    layer = check(builder.Shape(), "sheet thickening", (3,))
    if next(free_faces(layer), None) is not None or any(properties(s)[0] <= 0 for s in parts(layer, "Solid")):
        raise ValueError("Thickening left an open or inverted wall")
    return layer


def thicken(shape, thickness, side):
    """Offset an oriented sheet in mm. Join creases and cap free edges."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.GeomAbs import GeomAbs_Plane

    side = side.lower()
    if side not in ("inside", "outside", "centered"):
        raise ValueError("Expected inside, outside or centered for the wall side")
    if not np.isfinite(thickness) or thickness <= TOL:
        raise ValueError("Expected a positive wall thickness")
    if dimension(shape) != 2:
        raise ValueError("Thickening requires a sheet")
    faces = list(parts(shape, "Face"))
    if all(BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane for face in faces):
        direction = plane_normal(faces[0])
        if all(np.allclose(plane_normal(face), direction, atol=1e-12, rtol=0) for face in faces[1:]):
            delta = thickness * direction
            if side == "centered":
                shape = transform(shape, np.eye(3), -delta / 2)
            return extrude(shape, -delta if side == "inside" else delta)
    # Faces selected from separate bodies may coincide along an edge
    # without sharing it. Sew before offsetting to avoid overlapping walls.
    shell = shape
    if len(faces) > 1:
        sewing = BRepBuilderAPI_Sewing()
        for face in faces:
            sewing.Add(face)
        sewing.Perform()
        shell = check(sewing.SewedShape(), "sheet sewing", (2,))
    if side == "centered":
        inner = _wall(shell, -thickness / 2)
        outer = _wall(shell, thickness / 2)
        return boolean("add", inner, [outer]).Shape()
    return _wall(shell, -thickness if side == "inside" else thickness)


def revolve(profile, origin, axis, angle):
    if not 0 < abs(angle) <= 360:
        raise ValueError("A revolution requires a nonzero angle up to 360 degrees")
    pivot = gp_Ax1(point(origin), gp_Dir(*unit(axis)))
    return built(BRepPrimAPI_MakeRevol(profile, pivot, math.radians(angle), True), "revolution")


def sweep(profile, path):
    return built(BRepOffsetAPI_MakePipe(path, profile), "sweep")


def loft(wires, *, ruled=False, solid=True, align=True):
    if len(wires) < 2:
        raise ValueError("A loft requires at least two sections")
    builder = BRepOffsetAPI_ThruSections(solid, ruled)
    builder.CheckCompatibility(align)
    for section in wires:
        builder.AddWire(section)
    builder.Build()
    return built(builder, "loft")


def compatible_wires(wires, *, rotate=True):
    """Align seams and introduce corresponding breakpoints on loft sections."""
    from OCP.BRepFill import BRepFill_CompatibleWires

    # The sequence class moved in OCCT 8. An empty builder returns the
    # appropriate shape sequence for either version.
    sequence = BRepFill_CompatibleWires().Shape()
    for wire in wires:
        sequence.Append(wire)
    compatible = BRepFill_CompatibleWires(sequence)
    compatible.Perform(rotate)
    if not compatible.IsDone():
        raise ValueError("Could not match loft sections")
    return [cast(wire, "Wire") for wire in compatible.Shape()]


def sew_faces(faces, *, allow_open=False, sewing=None):
    """Assemble a positively oriented volume or retain an unfinished sheet repair."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_SHELL

    if sewing is None:
        sewing = BRepBuilderAPI_Sewing()
    for surface in faces:
        sewing.Add(surface)
    sewing.Perform()
    shell = sewing.SewedShape()
    if allow_open and sewing.NbFreeEdges():
        return check(shell, "face repair", (2,))
    if shell.ShapeType() != TopAbs_SHELL or sewing.NbFreeEdges():
        raise ValueError("Could not close the segmented shape")
    solid = BRepBuilderAPI_MakeSolid(cast(shell, "Shell")).Solid()
    return solid if properties(solid)[0] > 0 else solid.Reversed()


def sew_rings(rings, *, closed=False):
    """Sew corresponding polygon edges into a solid with planar side faces."""
    faces = []
    for a, b in zip(rings, rings[1:]):
        for j in range(len(a)):
            faces.append(face(polygon([a[j - 1], a[j], b[j], b[j - 1]])))
    for ring in () if closed else (rings[0], rings[-1]):
        if np.linalg.norm(ring[1] - ring[0]) > TOL:
            faces.append(face(polygon(ring)))
    return sew_faces(faces)
