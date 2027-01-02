"""Mesh a planar CAD partition in an isolated Gmsh process."""

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def _load(name):
    # Python -P leaves both the CAD directory and the package off sys.path.
    # Use the same geometry and grading routines as the tetrahedral worker.
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rectangle(occ, cad, a, b, axis):
    """Start every surface with its u edge, including the cyclic zx plane."""
    u, v = (axis + 1) % 3, (axis + 2) % 3
    if not (a[u] < b[u] and a[v] < b[v]):
        raise ValueError("A 2D DGTD rectangle needs two strictly ordered coordinates")
    step = np.eye(3)[u] * (b[u] - a[u])
    return cad.polygon(occ, (a, a + step, b, b - step))


def _solid(occ, cad, kind, p, axis, plane):
    """Reduce an invariant extrusion to a sheet or an opaque segment."""
    if kind == "CylindricalSector":
        if (
            p["normal"].lower() != "xyz"[axis]
            or not np.isposinf(p["extent2"])
            or not p["extent1"] > -np.inf
            or not np.all(np.isfinite([p["ctr1"], p["ctr2"], p["r"]]))
        ):
            raise ValueError("A planar sector needs finite coordinates and invariant extrusion")
        return cad.cylindrical_sector(occ, dict(p, extent1=plane, extent2=plane))
    if kind == "Ellipsoid":
        center = np.array(p["p1"], dtype=float)
        radii = np.array([p[k] for k in ("xr", "yr", "zr")], dtype=float)
        if center.shape != (3,) or np.isnan(center[axis]):
            raise ValueError("A planar ellipse requires a three-component centre")
        center[axis] = plane
        if not np.isfinite([center, radii]).all() or np.any(radii <= 0):
            raise ValueError("A planar ellipse requires finite coordinates and positive semiaxes")
        # OpenCASCADE requires the first radius to be the major one.
        major, minor = sorted((i for i in range(3) if i != axis), key=lambda i: -radii[i])
        return 2, occ.addDisk(
            *center, radii[major], radii[minor], zAxis=np.eye(3)[axis], xAxis=np.eye(3)[major]
        )
    if kind not in ("Box", "Triangle", "Cylinder", "Plate"):
        raise ValueError(f"Unsupported planar DGTD solid {kind}")
    count = 3 if kind == "Triangle" else 2
    points = np.array([p[f"p{i+1}"] for i in range(count)], dtype=float)
    if points.shape != (count, 3) or not np.isfinite(np.delete(points, axis, axis=1)).all():
        raise ValueError(f"Invalid in-plane {kind} coordinates")
    w = points[:, axis].copy()
    points[:, axis] = plane
    if kind == "Triangle":
        if not (np.isposinf(p["thickness"]) and np.all(w == w[0]) and w[0] > -np.inf):
            raise ValueError("A 2D Triangle needs an invariant-axis extrusion with thickness=inf")
        return 2, cad.polygon(occ, points)
    if not (np.isposinf(w[1]) and w[0] > -np.inf):
        raise ValueError(f"A 2D {kind} must span the invariant axis with an infinite upper extent")
    a, b = points
    if kind == "Box":
        return 2, _rectangle(occ, cad, a, b, axis)
    if kind == "Plate":
        if np.count_nonzero(a != b) != 1:
            raise ValueError("A 2D Plate must be a nonzero, axis-aligned segment")
        return 1, occ.addLine(occ.addPoint(*a), occ.addPoint(*b))
    if not np.array_equal(a, b) or not (0 < p["r"] < np.inf):
        raise ValueError("A 2D Cylinder needs an invariant axis and a positive finite radius")
    return 2, occ.addDisk(
        *a, p["r"], p["r"], zAxis=np.eye(3)[axis], xAxis=np.eye(3)[(axis + 1) % 3]
    )


def _partition(model, axis, bounds, solids, planes, outer, impedance_walls=(), step=None):
    """Keep the last material at overlaps and retain the contours of removed walls."""
    occ = model.occ
    cad = _load("solid_cad")
    lo, hi = np.array(bounds, dtype=float)
    hi[axis] = lo[axis]
    box = (2, _rectangle(occ, cad, lo, hi, axis))
    labels, tools = ["free_space"], []
    declared = {}
    opaque = {"pec", "pmc", *impedance_walls}
    for kind, p in solids:
        if kind == "Grass":
            for blade in _load("terrain_cad").grass(
                occ, p, cad.polygon, invariant=axis, plane=lo[axis]
            ):
                tools.append(blade)
                labels.append("grass")
            continue
        if kind == "FractalBox":
            entity = _load("terrain_cad").build(
                occ, p, cad.polygon, invariant=axis, plane=lo[axis]
            )
        else:
            entity = _solid(occ, cad, "Box" if kind == "Water" else kind, p, axis, lo[axis])
        if entity[0] == 1 and p["material_id"] not in opaque:
            raise ValueError("A 2D DGTD Plate requires an opaque boundary law")
        if kind != "Water":
            declared[len(labels)] = (kind, entity[0])
        tools.append(entity)
        labels.append(p["material_id"])
    if step is not None:
        for entity, label in _load("step_cad").import_parts(
            model, step, bounds, opaque, cad.rectangle, axis
        ):
            tools.append(entity)
            labels.append(label)
    uv = [(axis + 1) % 3, (axis + 2) % 3]
    for segment in planes:
        a, b = np.tile(lo, (2, 1))
        a[uv], b[uv] = segment
        tools.append((1, occ.addLine(occ.addPoint(*a), occ.addPoint(*b))))
    ancestry = occ.fragment([box], tools)[1] if tools else [[box]]
    inside = set(ancestry[0])
    media, sheets, walls = {}, {}, {}
    for name, members in zip(labels, ancestry):
        for dim, tag in members:
            if dim == 1:
                sheets[tag] = name
            elif (dim, tag) in inside:
                media[tag] = name
    occ.synchronize()
    cad.check_intersections(model, ancestry, declared, 2)
    groups = defaultdict(list)
    for entity in model.getEntities(2):
        name = media.get(entity[1])
        if name in opaque:
            for _, edge in model.getBoundary([entity], oriented=False):
                walls[edge] = name
        if name is None or name in opaque:
            occ.remove([entity], recursive=True)
        else:
            groups[2, name].append(entity[1])
    occ.synchronize()
    if not model.getEntities(2):
        raise ValueError("Opaque solids cover the entire planar DGTD domain")
    embedded = {
        tag
        for face in model.getEntities(2)
        for dim, tag in model.mesh.getEmbedded(*face)
        if dim == 1
    }
    for _, edge in model.getEntities(1):
        owners = model.getAdjacencies(1, edge)[0]
        if len(owners) == 0 and edge not in embedded:
            occ.remove([(1, edge)], recursive=True)
        elif edge in sheets:
            groups[1, sheets[edge]].append(edge)
        elif len(owners) == 1:
            groups[1, walls.get(edge, outer)].append(edge)
    occ.synchronize()
    for (dim, name), tags in groups.items():
        model.addPhysicalGroup(dim, tags, name=name)


def _label(model, entity):
    groups = model.getPhysicalGroupsForEntity(*entity)
    if entity[0] == 1 and not len(groups):
        return None
    if len(groups) == 1:
        name = model.getPhysicalName(entity[0], abs(int(groups[0])))
        if name:
            return name
    raise ValueError(f"Gmsh entity {entity} needs one named physical group")


def _curve_law(model, entity, options):
    label = _label(model, entity)
    if label is None and len(model.getAdjacencies(*entity)[0]) == 1:
        return options["outer"]
    return options["boundaries"].get(label, label)


def _match_yee(model, options):
    for entity in model.getEntities(1):
        if _curve_law(model, entity, options) != "yee":
            continue
        ends = model.getBoundary([entity], oriented=False)
        if len(ends) != 2 or model.getType(*entity) != "Line":
            raise ValueError("match_yee requires straight coupling edges")
        a, b = [model.getValue(*point, []) for point in ends]
        cells = np.abs(b - a) / options["spacing"]
        if np.count_nonzero(cells > 1e-8) != 1 or not np.allclose(
            cells, np.rint(cells), rtol=0, atol=1e-8
        ):
            raise ValueError("DGTD coupling edges must span whole Yee cells along one axis")
        model.mesh.setTransfiniteCurve(entity[1], int(round(cells.max())) + 1)


def _limits(model, options, bulk=None):
    """Propagate phase-wavelength targets to material jumps and boundary curves."""
    sizing = options["sizing"]
    scale = sizing["length_scale"]
    limits, media, owners = {}, {}, defaultdict(set)
    for face in model.getEntities(2):
        name = _label(model, face)
        material = sizing["materials"].get(name, name)
        if material in sizing.get("sizing_errors", {}):
            raise ValueError(sizing["sizing_errors"][material])
        if material not in sizing["media"]:
            raise ValueError(f"Unknown or invalid DGTD bulk material {material!r} on {name!r}")
        medium = sizing["media"][material]
        if bulk is not None:
            bulk.limit(face[1], medium, scale, sizing.get("hp_shape", {}).get(material))
        media[name] = dict(material=material, **medium)
        limits[face] = medium["bulk_target_m"] / scale
        for edge in [*model.getBoundary([face], oriented=False), *model.mesh.getEmbedded(*face)]:
            limits[edge] = min(limits.get(edge, np.inf), limits[face])
            owners[edge].add(
                (tuple(medium["properties"]), tuple(medium.get("axis_material_ids", ())))
            )
    walls = jumps = 0
    for edge in model.getEntities(1):
        if edge not in limits:
            continue
        wall = _curve_law(model, edge, options) not in (None, "interface", "yee")
        jump = len(owners[edge]) > 1
        if wall or jump:
            limits[edge] *= sizing["interface_factor"]
            if sizing["boundary_size"] is not None:
                limits[edge] = min(limits[edge], sizing["boundary_size"] / scale)
            walls += int(wall)
            jumps += int(jump)
        for point in model.getBoundary([edge], oriented=False):
            limits[point] = min(limits.get(point, np.inf), limits[edge])
    report = {
        k: v
        for k, v in sizing.items()
        if k not in ("media", "materials", "boundaries", "length_scale", "sizing_errors", "hp_shape")
        and v is not None
    }
    report.update(materials=media, wall_curves=walls, material_interface_curves=jumps)
    return limits, report


def _graded_mesh(gmsh, options):
    """Grade into the plane from the attained edge lengths and pilot marks."""
    sizing = options["sizing"]
    reader = _load("gmsh_reader")
    bulk = reader.BulkField(options["hp_bulk"]) if "hp_bulk" in options else None
    limits, report = _limits(gmsh.model, options, bulk)
    if bulk:
        bulk.embed(gmsh.model, 2)
    scale = sizing["length_scale"]
    factor = gmsh.option.getNumber("Mesh.MeshSizeFactor")
    if not 0 < factor < np.inf:
        raise ValueError("DGTD sizing requires a positive, finite MeshSizeFactor")
    largest = max(limits.values()) * (bulk.maximum if bulk else 1)
    maximum = min(largest, gmsh.option.getNumber("Mesh.MeshSizeMax") * factor)
    maximum = min(maximum, (sizing["max_size"] or np.inf) / scale)
    minimum = (sizing["min_size"] or 0.0) / scale
    curvature = max(
        sizing["curvature_points"] * max(factor, 1),
        gmsh.option.getNumber("Mesh.MeshSizeFromCurvature"),
    )
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    report["curvature_points"] = curvature
    trees = []
    if "targets" in options:
        marks = np.load(options["targets"], allow_pickle=False)
        sizes = marks[:, 3]
        # Avoid one distance query per triangle when each pilot size differs.
        bands = np.floor(np.log(sizes / sizes.min()) / np.log(1.2))
        for band in np.unique(bands):
            mask = bands == band
            trees.append((sizes[mask].min(), reader.grading_distance(marks[mask, :3])))
    slope = sizing["growth_rate"] - 1
    layers = options.get("pml_layers", ())

    def target(dim, tag, x, y, z, cad_size):
        nominal = limits.get((dim, tag), maximum)
        if bulk and dim == 2:
            nominal = bulk.size(tag, (x, y, z), nominal, slope)
        size = min(factor * cad_size, nominal, maximum)
        # Aim for at least one element through a metric absorber. Limit
        # automatic refinement to two halvings even for a vanishing width.
        floor = size / 4
        for axis, face, width in layers:
            distance = max(0, abs((x, y, z)[axis] - face) - width)
            size = min(size, max(floor, width + slope * distance))
        for base, nearest in trees:
            if size <= base:
                break
            if slope == 0:
                size = base
                break
            distance = nearest(x, y, z, (size - base) / slope)
            size = min(size, base + slope * distance)
        return max(size, minimum) / factor

    mesh = gmsh.model.mesh
    mesh.setSizeCallback(target)
    mesh.generate(1)
    trees.extend(reader._boundary_samples(gmsh, 1, maximum, limits))
    trees.sort(key=lambda entry: entry[0])
    mesh.generate(2)
    mesh.removeSizeCallback()
    if bulk:
        bulk.improve(gmsh, report, options["axis"])
    return report


# Gmsh's complete Lagrange triangle and line types in each geometry order.
_KINDS = {1: (2, 1), 2: (9, 8), 3: (21, 26)}


def _cells(model, dim, kind, tags):
    width = model.mesh.getElementProperties(kind)[3]
    blocks, labels = [], []
    for entity in model.getEntities(dim):
        types, _, nodes = model.mesh.getElements(*entity)
        if not len(types):
            continue
        name = _label(model, entity)
        if name is None:
            continue
        if list(types) != [kind]:
            raise ValueError("DGTD requires triangles and physical curves of the same order")
        block = np.searchsorted(tags, nodes[0]).reshape(-1, width)
        if np.any(block >= len(tags)) or not np.array_equal(tags[block.ravel()], nodes[0]):
            raise ValueError(f"Unknown Gmsh node on entity {entity}")
        blocks.append(block)
        labels.extend([name] * len(block))
    cells = np.vstack(blocks) if blocks else np.empty((0, width), dtype=int)
    return cells, np.asarray(labels, dtype=str)


def _extract(gmsh, options, report):
    model = gmsh.model
    types = list(model.mesh.getElementTypes(2))
    degree = next((q for q, (kind, _) in _KINDS.items() if types == [kind]), None)
    if degree is None or model.getEntities(3):
        raise ValueError("2D DGTD requires uniform linear, quadratic or cubic triangles")
    if options["geometry_order"] not in ("auto", degree):
        raise ValueError(f"Requested geometry_order does not match element order {degree}")
    tri_kind, line_kind = _KINDS[degree]
    determinants = None
    if degree > 1:
        tags, _ = model.mesh.getElementsByType(tri_kind)
        determinants = model.mesh.getElementQualities(tags, "minDetJac")
        if np.any(determinants <= 0) and not options["geometry"].lower().endswith(".msh"):
            # A projected edge may fold the map of a thin adjacent triangle.
            # Preserve the CAD contours and all matched Yee intervals.
            gmsh.option.setNumber("Mesh.HighOrderFixBoundaryNodes", 1)
            model.mesh.optimize("HighOrder", niter=3)
            tags, _ = model.mesh.getElementsByType(tri_kind)
            determinants = model.mesh.getElementQualities(tags, "minDetJac")
        if not np.all(np.isfinite(determinants) & (determinants > 0)):
            raise ValueError("Nonpositive or nonfinite geometry Jacobian in a curved DGTD triangle")
    if "step" in (options["solid_cad"] or {}):
        _load("step_cad").measure(
            model, options["solid_cad"]["step"], 2, degree, tri_kind, determinants
        )
    solids = (options["solid_cad"] or {}).get("solids", ())
    if any(kind == "FractalBox" for kind, _ in solids):
        _load("terrain_cad").label_cells(model, solids, 2, tri_kind, options["axis"])
    ids, xyz, _ = model.mesh.getNodes()
    order = np.argsort(ids)
    tri, labels = _cells(model, 2, tri_kind, ids[order])
    edge, walls = _cells(model, 1, line_kind, ids[order])
    local = model.mesh.getElementProperties(tri_kind)[4].reshape(-1, 2)
    result = dict(
        vertices=xyz.reshape(-1, 3)[order],
        tri_nodes=tri,
        tri_group=labels,
        edge_nodes=edge,
        edge_group=walls,
        gmsh_version=gmsh.__version__,
        bary=np.column_stack((1 - local.sum(axis=1), local)),
        mesh_sizing=json.dumps(report),
    )
    if options.get("hp_reference"):
        result["vertex_entities"] = _load("gmsh_reader").vertex_entities(model, 2, ids[order])
    return result


def _run(options, output):
    import gmsh

    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        if options["solid_cad"] is not None:
            gmsh.model.add("Planar DGTD")
            _partition(gmsh.model, options["axis"], **options["solid_cad"])
        else:
            gmsh.open(options["geometry"])
        report = None
        if not options["geometry"].lower().endswith(".msh"):
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.model.mesh.clear()
            if "spacing" in options:
                _match_yee(gmsh.model, options)
            if "sizing" in options:
                report = _graded_mesh(gmsh, options)
            else:
                gmsh.model.mesh.generate(2)
            if options["geometry_order"] in (2, 3):
                gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
                gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
                gmsh.model.mesh.setOrder(options["geometry_order"])
        np.savez(output, **_extract(gmsh, options, report))
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(output.with_suffix(".msh")))
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    _run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
