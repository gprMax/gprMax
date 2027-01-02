"""Build an ordered Gmsh/OpenCASCADE partition for native DG geometry objects."""

from collections import defaultdict

import numpy as np


def polygon(occ, corners):
    tags = [occ.addPoint(*v) for v in corners]
    loop = occ.addCurveLoop([occ.addLine(p, tags[(i + 1) % len(tags)]) for i, p in enumerate(tags)])
    return occ.addPlaneSurface([loop])


def rectangle(occ, a, b):
    a, b = np.minimum(a, b), np.maximum(a, b)
    axes = np.flatnonzero(b > a)
    if len(axes) != 2:
        raise ValueError("A rectangular DG sheet requires two nonzero dimensions")
    d = np.eye(3)[axes[0]] * (b - a)[axes[0]]
    return polygon(occ, (a, a + d, b, b - d))


def cylindrical_sector(occ, p):
    axis = "xyz".index(p["normal"].lower())
    plane = np.delete(np.eye(3), axis, axis=0)
    start, sweep = np.deg2rad([p["start"], p["end"]])
    height = p["extent2"] - p["extent1"]
    if not (0 <= start < 2 * np.pi and 0 < sweep < 2 * np.pi and p["r"] > 0 and height >= 0):
        raise ValueError("Invalid cylindrical sector angle, radius or extents")
    center = np.array([p["ctr1"], p["ctr2"]]) @ plane + p["extent1"] * np.eye(3)[axis]
    origin = occ.addPoint(*center)
    angles = np.linspace(start, start + sweep, 1 + int(np.ceil(sweep / (np.pi / 2))))
    rim = [occ.addPoint(*(center + p["r"] * (np.cos(t) * plane[0] + np.sin(t) * plane[1]))) for t in angles]
    curves = [occ.addLine(origin, rim[0])]
    curves.extend(occ.addCircleArc(a, origin, b) for a, b in zip(rim, rim[1:]))
    curves.append(occ.addLine(rim[-1], origin))
    sheet = occ.addPlaneSurface([occ.addCurveLoop(curves)])
    if height == 0:
        return 2, sheet
    return next(entity for entity in occ.extrude([(2, sheet)], *(height * np.eye(3)[axis])) if entity[0] == 3)


def helical_wire(occ, p):
    origin = np.asarray(p["p1"], dtype=float)
    axis = np.asarray(p["p2"]) - origin
    radius, wire = p["coil_radius"], p["wire_radius"]
    pitch, turns = p["pitch"], p["turns"]
    hand = p["handedness"].lower()
    if min(radius, wire, turns, np.linalg.norm(axis)) <= 0 or pitch < 0 or hand not in ("l", "r"):
        raise ValueError("Invalid helix axis, radii, pitch, turns or handedness")
    axis /= np.linalg.norm(axis)
    # Match the zero-angle radial basis used by gprMax's helical wire.
    radial = np.cross(axis, (1, 0, 0) if abs(axis[0]) < 0.9 else (0, 1, 0))
    radial /= np.linalg.norm(radial)
    side = np.cross(axis, radial) * (1 if hand == "r" else -1)
    if pitch == 0 and turns >= 1:
        return occ.addTorus(*origin, radius, wire, zAxis=axis)
    # Loft circular profiles perpendicular to the analytic centreline. Align
    # each circle seam with the local radial direction to avoid a twisted loft.
    t = np.linspace(0, 2 * np.pi * turns, max(5, int(np.ceil(16 * turns)) + 1))[:, None]
    radii = np.cos(t) * radial + np.sin(t) * side
    centers = origin + radius * radii + pitch * t / (2 * np.pi) * axis
    tangents = radius * (-np.sin(t) * radial + np.cos(t) * side) + pitch / (2 * np.pi) * axis
    curves = [occ.addCircle(*pt, wire, zAxis=tan, xAxis=r) for pt, tan, r in zip(centers, tangents, radii)]
    swept = occ.addThruSections([occ.addWire([curve]) for curve in curves])
    caps = [(3, occ.addSphere(*pt, wire)) for pt in centers[[0, -1]]]
    solids, _ = occ.fuse(swept, caps)
    occ.remove([(1, curve) for curve in curves], recursive=True)
    if len(solids) != 1 or solids[0][0] != 3:
        raise ValueError("Could not construct a single helical conductor")
    return solids[0][1]


def step_module(name="step_cad"):
    # Worker scripts run with Python -P, with no package or user CAD directory
    # on the import path.
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_intersections(model, ancestry, declared, dimension):
    """Require a positive volume, area or sheet intersection after clipping."""
    inside = set(ancestry[0])
    faces = None
    for i, (kind, dim) in declared.items():
        if dim == dimension:
            support = inside
        else:
            if faces is None:
                faces = set(model.getBoundary(list(inside), combined=False, oriented=False))
                for entity in inside:
                    faces.update(model.mesh.getEmbedded(*entity))
            support = faces
        indices = i if isinstance(i, tuple) else (i,)
        if all(support.isdisjoint(ancestry[index]) for index in indices):
            raise ValueError(f"DGTD {kind} has no intersection with the domain")


def _brep(occ, record):
    """Load the placed boundary representation in this worker's OCC instance."""
    import base64
    import tempfile
    import zlib
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shape.brep"
        path.write_bytes(zlib.decompress(base64.b64decode(record["brep"])))
        entities = occ.importShapes(str(path))
    if not entities or any(dim != record["dimension"] for dim, _ in entities):
        raise ValueError("CADGeometry did not transfer to Gmsh at its original dimension")
    return entities


def build(gmsh, bounds, solids, planes, outer, impedance_walls=(), step=None):
    occ = gmsh.model.occ
    lo, hi = np.asarray(bounds, dtype=float)
    box = occ.addBox(*lo, *(hi - lo))
    labels = ["free_space"]
    tools = []
    declared = {}
    for kind, p in solids:
        start = np.asarray(p["p1"], dtype=float) if "p1" in p else None
        dim = 3
        if kind == "CADGeometry":
            name = p["material_id"]
            if p["dimension"] == 2 and name not in ("pec", "pmc", *impedance_walls):
                raise ValueError("A CAD sheet requires a PEC, PMC or impedance boundary")
            entities = _brep(occ, p)
            # A disconnected body may be only partly inside a subgrid.
            indices = tuple(range(len(labels), len(labels) + len(entities)))
            declared[indices] = (kind, p["dimension"])
            tools.extend(entities)
            labels.extend([name] * len(entities))
            continue
        if kind == "FractalBox":
            dim, tag = step_module("terrain_cad").build(occ, p, polygon)
        elif kind == "Grass":
            for entity in step_module("terrain_cad").grass(occ, p, polygon):
                tools.append(entity)
                labels.append("grass")
            continue
        elif kind in ("Cylinder", "Cone", "Box", "Water", "ThinWire"):
            delta = np.asarray(p["p2"]) - start
            if kind in ("Box", "Water"):
                tag = occ.addBox(*np.minimum(start, start + delta), *np.abs(delta))
            elif "axial_feed_sides" in p:
                # For a uniform axial current, every lateral facet must have
                # zero normal current, even after independent surface meshing.
                n = p["axial_feed_sides"]
                angle = 2 * np.pi * np.arange(n) / n
                axis = np.argmax(abs(delta))
                ring = np.tile(start, (n, 1))
                ring[:, (axis + 1) % 3] += p["r"] * np.cos(angle)
                ring[:, (axis + 2) % 3] += p["r"] * np.sin(angle)
                cap = polygon(occ, ring)
                tag = next(t for d, t in occ.extrude([(2, cap)], *delta) if d == 3)
            elif kind in ("Cylinder", "ThinWire"):
                tag = occ.addCylinder(*start, *delta, p["r"] if kind == "Cylinder" else p["radius"])
            else:
                tag = occ.addCone(*start, *delta, p["r1"], p["r2"])
        elif kind == "Sphere":
            tag = occ.addSphere(*start, p["r"])
        elif kind == "Ellipsoid":
            tag = occ.addSphere(*start, 1)
            occ.dilate([(3, tag)], *start, p["xr"], p["yr"], p["zr"])
        elif kind == "CylindricalSector":
            dim, tag = cylindrical_sector(occ, p)
        elif kind == "Helix":
            tag = helical_wire(occ, p)
        elif kind == "Plate":
            tag = rectangle(occ, start, p["p2"])
            dim = 2
        elif kind == "Triangle":
            corners = np.array([start, p["p2"], p["p3"]])
            tag = polygon(occ, corners)
            dim = 2
            if p["thickness"] < 0:
                raise ValueError("Triangle thickness must be nonnegative")
            if p["thickness"] > 0:
                normal = np.cross(corners[1] - start, corners[2] - start)
                normal /= np.linalg.norm(normal)
                if np.count_nonzero(abs(normal) > 1e-12) == 1:
                    normal = np.abs(normal)
                tag = next(t for d, t in occ.extrude([(2, tag)], *(normal * p["thickness"])) if d == 3)
                dim = 3
        else:
            raise ValueError(f"Unsupported DG solid {kind}")
        if kind != "Water":
            declared[len(labels)] = (kind, dim)
        tools.append((dim, tag))
        labels.append("pec" if kind == "ThinWire" else p["material_id"])
    wall_names = {"pec", "pmc", *impedance_walls}
    if step is not None:
        for entity, label in step_module().import_parts(
            gmsh.model, step, bounds, wall_names, rectangle
        ):
            tools.append(entity)
            labels.append(label)
    for a, b in planes:
        tools.append((2, rectangle(occ, a, b)))
    if tools:
        _, ancestry = occ.fragment([(3, box)], tools)
    else:
        ancestry = [[(3, box)]]
    inside = set(ancestry[0])
    media = {}
    sheets = {}
    for label, members in zip(labels, ancestry):
        for dim, face in members:
            if dim == 2:
                sheets[face] = label
        for dim, tag in inside.intersection(members):
            if dim == 3:
                media[tag] = label
    occ.synchronize()
    check_intersections(gmsh.model, ancestry, declared, 3)
    walls = {}
    for tag, name in media.items():
        if name in wall_names:
            for dim, face in gmsh.model.getBoundary([(3, tag)], oriented=False):
                walls[face] = name
    groups = defaultdict(list)
    for _, tag in gmsh.model.getEntities(3):
        name = media.get(tag)
        if name is None or name in wall_names:
            occ.remove([(3, tag)], recursive=True)
        else:
            groups[3, name].append(tag)
    occ.synchronize()
    embedded = {
        f
        for _, tag in gmsh.model.getEntities(3)
        for dim, f in gmsh.model.mesh.getEmbedded(3, tag)
        if dim == 2
    }
    termination = set()
    for _, face in gmsh.model.getEntities(2):
        owners = gmsh.model.getAdjacencies(2, face)[0]
        if face in sheets and (len(owners) or face in embedded):
            groups[2, sheets[face]].append(face)
        elif len(owners) == 0:
            occ.remove([(2, face)], recursive=True)
        elif len(owners) == 1:
            groups[2, walls.get(face, outer)].append(face)
            if face not in walls:
                termination.add(face)
    occ.synchronize()
    for (dim, name), tags in groups.items():
        gmsh.model.addPhysicalGroup(dim, tags, name=name)
    return termination
