"""Extract labelled linear, quadratic or cubic simplices in an isolated Gmsh session."""

import json
import sys
from collections import defaultdict
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np


def _physical_name(gmsh, dim, tag):
    """Gmsh 4.11 can return signed group tags for reversed CAD surfaces.

    The name belongs to the positive tag. Leave element connectivity intact
    so the DG operator can orient each face relative to its tetrahedron.
    """
    return gmsh.model.getPhysicalName(dim, abs(int(tag)))


def _match_rectangular_faces(gmsh, spacing, labels):
    """Impose one segment per Yee edge, followed by transfinite triangles."""
    for _, tag in gmsh.model.getPhysicalGroups(2):
        if _physical_name(gmsh, 2, tag) not in labels:
            continue
        for face in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
            curves = gmsh.model.getBoundary([(2, face)], oriented=False)
            if len(curves) != 4:
                raise ValueError(
                    "match_yee requires four straight CAD edges on each coupling surface"
                )
            for _, curve in curves:
                ends = gmsh.model.getBoundary([(1, curve)], oriented=False)
                if len(ends) != 2 or gmsh.model.getType(1, curve) != "Line":
                    raise ValueError("match_yee requires straight sides")
                a, b = [gmsh.model.getValue(0, point, []) for _, point in ends]
                cells = np.abs(b - a) / spacing
                if np.count_nonzero(cells > 1e-8) != 1 or not np.allclose(
                    cells, np.rint(cells), atol=1e-8, rtol=0
                ):
                    raise ValueError(
                        "DGTD coupling edges must span whole Yee cells along a coordinate axis"
                    )
                gmsh.model.mesh.setTransfiniteCurve(curve, int(round(cells.max())) + 1)
            gmsh.model.mesh.setTransfiniteSurface(face, "AlternateLeft")


def _entity_sizes(gmsh, sizing, bulk=None):
    """Translate material groups and boundary conditions into CAD-entity size targets."""
    limits, volume_media, used_media = {}, {}, {}
    owners = defaultdict(set)
    for _, tag in gmsh.model.getEntities(3):
        groups = gmsh.model.getPhysicalGroupsForEntity(3, tag)
        if len(groups) != 1:
            raise ValueError(f"DGTD CAD volume {tag} requires one named physical material group")
        name = _physical_name(gmsh, 3, groups[0])
        material = sizing["materials"].get(name, name)
        if material in sizing.get("sizing_errors", {}):
            raise ValueError(sizing["sizing_errors"][material])
        if material not in sizing["media"]:
            raise ValueError(
                f"DGTD volume {name!r} requires a bulk material with a finite mesh target in the requested band"
            )
        medium = sizing["media"][material]
        if bulk is not None:
            bulk.limit(tag, medium, sizing["length_scale"], sizing.get("hp_shape", {}).get(material))
        used_media[name] = dict(material=material, **medium)
        volume_media[tag] = (
            tuple(medium["properties"]),
            tuple(medium.get("axis_material_ids", ())),
        )
        limits[3, tag] = medium["bulk_target_m"] / sizing["length_scale"]
    if not volume_media:
        raise ValueError("DGTD physics sizing requires CAD volumes")
    interface_count = wall_count = 0
    for dim in (3, 2, 1):
        for entity in gmsh.model.getEntities(dim):
            if entity not in limits:
                continue
            if dim == 2:
                groups = gmsh.model.getPhysicalGroupsForEntity(*entity)
                label = _physical_name(gmsh, 2, groups[0]) if len(groups) else None
                condition = sizing["boundaries"].get(label, label)
                wall = condition not in (None, "yee", "interface")
                jump = len({volume_media[v] for v in owners[entity]}) > 1
                if wall or jump:
                    limits[entity] *= sizing["interface_factor"]
                    if sizing.get("boundary_size") is not None:
                        limits[entity] = min(
                            limits[entity], sizing["boundary_size"] / sizing["length_scale"]
                        )
                    interface_count += int(jump)
                    wall_count += int(wall)
            boundary = gmsh.model.getBoundary([entity], combined=False, oriented=False)
            if dim >= 2:
                boundary += list(gmsh.model.mesh.getEmbedded(*entity))
            for child in boundary:
                limits[child] = min(limits.get(child, np.inf), limits[entity])
                if dim == 3 and child[0] == 2:
                    owners[child].add(entity[1])
    report = {
        key: sizing[key]
        for key in (
            "max_frequency_hz",
            "elements_per_wavelength",
            "interface_factor",
            "growth_rate",
            "curvature_points",
        )
    }
    report.update(
        materials=used_media, material_interface_surfaces=interface_count, wall_surfaces=wall_count
    )
    report.update(
        {
            key: sizing[key]
            for key in ("preset", "min_size", "max_size", "boundary_size")
            if sizing.get(key) is not None
        }
    )
    return limits, report


@cache
def _grading_kernel():
    # Gmsh workers run under python -P. Load only the compiled sizing
    # extension from this installation, without importing the solver.
    from importlib.machinery import PathFinder
    from importlib.util import module_from_spec

    directory = Path(__file__).resolve().parents[1] / "cython"
    spec = PathFinder.find_spec("dgtd_sizing", [str(directory)])
    if spec is None:
        return None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GradingDistance


def grading_distance(points):
    """Build a distance field for one band of equally sized targets."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    kernel = _grading_kernel()
    if kernel is not None:
        return kernel(tree)

    def distance(x, y, z, limit):
        return tree.query((x, y, z), distance_upper_bound=limit)[0]

    return distance


def _boundary_samples(gmsh, dim, maximum, limits):
    """Group the attained curve or triangle sizes for a graded distance field."""

    tags, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    kind = 1 if dim == 1 else 2
    blocks = [gmsh.model.mesh.getElementsByType(kind, tag)[1] for d, tag in limits if d == dim]
    if not blocks:
        return []
    connectivity = np.concatenate(blocks)
    vertices = xyz.reshape(-1, 3)[order[np.searchsorted(tags[order], connectivity)]]
    cells = vertices.reshape(-1, dim + 1, 3)
    edges = cells - np.roll(cells, 1, axis=1)
    h = np.sqrt(np.sum(edges**2, axis=2).mean(axis=1))
    keep = (h > 0) & (h < maximum)
    h, cells = h[keep], cells[keep]
    if not len(h):
        return []
    # Round down within each 20% size band. A tree per band lets a finer, more
    # distant surface constrain the size even when a coarse surface is nearer.
    bins = np.floor(np.log(h / h.min()) / np.log(1.2)).astype(int)
    trees = []
    for band in np.unique(bins):
        mask = bins == band
        selected = cells[mask]
        points = np.vstack((selected.reshape(-1, 3), selected.mean(axis=1)))
        trees.append((h[mask].min(), grading_distance(np.unique(points, axis=0))))
    return trees


def vertex_entities(model, dim, ordered_ids):
    """Record the CAD owner of interior nodes only, in solver vertex order."""
    owners = np.zeros(len(ordered_ids), dtype=np.int32)
    for _, tag in model.getEntities(dim):
        ids, _, _ = model.mesh.getNodes(dim, tag, returnParametricCoord=False)
        owners[np.searchsorted(ordered_ids, ids)] = tag
    return owners


def embed_vertices(model, dim, points, owners):
    """Keep reference vertices inside their original CAD faces or volumes."""
    entities = {tag for _, tag in model.getEntities(dim)}
    if not set(owners).issubset(entities):
        raise ValueError("DGTD hp reference CAD entities changed")
    # Native solids use OpenCASCADE. Imported .geo models can also use
    # the built-in kernel. Allocate above the tags in either kernel.
    kernel = model.occ if model.occ.getEntities(dim) else model.geo
    start = 1 + max((tag for _, tag in model.getEntities(0)), default=0)
    tags = np.array([kernel.addPoint(*p, tag=start + i) for i, p in enumerate(points)])
    kernel.synchronize()
    for owner in np.unique(owners):
        model.mesh.embed(0, tags[owners == owner], dim, int(owner))


class BulkField:
    """Limit changes to the interior size, retaining CAD and boundary grading."""

    def __init__(self, path):
        from scipy.spatial import cKDTree

        with np.load(path, allow_pickle=False) as data:
            self.points = cKDTree(data["centers"])
            self.scale = data["factors"]
            self.vertices = None
            if "vertices" in data:
                self.vertices = data["vertices"]
                self.entities = data["entities"]
                self.connectivity = data["connectivity"]
            if "limits" in data:
                self.reference = self.points.data, data["limits"], data["lengths"]
                self.pilot = data["pilot"], data["degrees"]
        self.maximum = self.scale.max()
        keep = self.points.data[self.scale <= 1]
        self.keep = grading_distance(keep) if len(keep) else None
        self.caps = {}
        self.shape = {}

    def embed(self, model, dim):
        if self.vertices is not None:
            embed_vertices(model, dim, self.vertices, self.entities)

    def limit(self, tag, medium, scale, shape=None):
        if shape is not None:
            self.shape[tag] = shape
        length = medium.get("attenuation_length_m")
        if length is not None:
            self.caps[tag] = length / medium["elements_per_attenuation_length"] / scale

    def size(self, tag, point, nominal, slope):
        factor = self.scale[self.points.query(point)[1]]
        size = nominal * factor
        if factor > 1 and self.keep is not None:
            size = min(size, nominal + self.keep(*point, np.inf) * slope)
        return min(size, self.caps.get(tag, np.inf))

    def improve(self, gmsh, report, axis=None):
        if not self.shape:
            return
        # Mesh workers run under python -P without importing the solver.
        import importlib.util

        spec = importlib.util.spec_from_file_location("hp_shape", Path(__file__).with_name("hp_shape.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        report.update(module.improve(gmsh.model.mesh, self, axis))


def _generate_graded_mesh(gmsh, sizing, targets=None, hp_bulk=None):
    bulk = BulkField(hp_bulk) if hp_bulk else None
    limits, report = _entity_sizes(gmsh, sizing, bulk)
    if bulk:
        bulk.embed(gmsh.model, 3)
    # Gmsh applies its global factor after invoking the callback. Work in actual
    # CAD lengths so a coarse global factor cannot override a wavelength cap.
    factor = gmsh.option.getNumber("Mesh.MeshSizeFactor")
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Physics sizing requires a positive finite Gmsh MeshSizeFactor")
    largest = max(limits.values()) * (bulk.maximum if bulk else 1)
    maximum = min(largest, factor * gmsh.option.getNumber("Mesh.MeshSizeMax"))
    if sizing.get("max_size") is not None:
        maximum = min(maximum, sizing["max_size"] / sizing["length_scale"])
    minimum = (sizing.get("min_size") or 0.0) / sizing["length_scale"]
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 0)  # Choose the compatible volume optimizer below.
    curvature = max(
        report["curvature_points"] * max(factor, 1),
        gmsh.option.getNumber("Mesh.MeshSizeFromCurvature"),
    )
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
    report["curvature_points"] = curvature
    slope = sizing["growth_rate"] - 1
    trees = []
    if targets is not None:
        points = np.load(targets, allow_pickle=False)
        for size in np.unique(points[:, 3]):
            trees.append((size, grading_distance(points[points[:, 3] == size, :3])))

    def target(dim, tag, x, y, z, cad_size):
        nominal = limits.get((dim, tag), maximum)
        if bulk and dim == 3:
            nominal = bulk.size(tag, (x, y, z), nominal, slope)
        size = min(factor * cad_size, nominal, maximum)
        for base, nearest in trees:
            if size <= base:
                break
            if slope == 0:
                size = base
                break
            distance = nearest(x, y, z, (size - base) / slope)
            size = min(size, base + slope * distance)
        return max(size, minimum) / factor

    # Gmsh supplies the existing CAD and background-field size to the callback.
    # Each higher dimension also sees the actual mesh on its bounding entities,
    # including the prescribed triangles of a matched rectangular Yee surface.
    gmsh.model.mesh.setSizeCallback(target)
    for dim in (1, 2, 3):
        gmsh.model.mesh.generate(dim)
        if dim < 3:
            trees.extend(_boundary_samples(gmsh, dim, maximum, limits))
            trees.sort(key=lambda entry: entry[0])

    # Slivers have short insphere diameters even on a smooth edge-size field.
    # Optimize the volume after the physical surfaces have their final triangles.
    def worst_quality():
        tags, _ = gmsh.model.mesh.getElementsByType(4)
        if not len(tags):
            raise ValueError("DGTD physics sizing requires linear tetrahedra")
        return float(np.min(gmsh.model.mesh.getElementQualities(tags, "minSICN")))

    report["min_sicn_before_optimization"] = worst_quality()
    gmsh.option.setNumber(
        "Mesh.OptimizeThreshold", max(0.5, gmsh.option.getNumber("Mesh.OptimizeThreshold"))
    )
    gmsh.model.mesh.optimize("", niter=10)
    report["volume_optimizers"] = ["Gmsh"]
    # Netgen's optimizer takes a closed shell. A sheet embedded inside a
    # single volume is an internal constraint and must stay with Gmsh.
    embedded = any(gmsh.model.mesh.getEmbedded(*entity) for entity in gmsh.model.getEntities(3))
    if not embedded and "Netgen" in gmsh.option.getString("General.BuildOptions").split():
        gmsh.model.mesh.optimize("Netgen", niter=3)
        report["volume_optimizers"].append("Netgen")
    if bulk:
        bulk.improve(gmsh, report)
    report["min_sicn"] = worst_quality()
    return report


def _geometry_permutation(gmsh, kind, dim, degree):
    """Map Gmsh's edge ordering into the barycentric ordering in reference.py."""
    _, _, _, width, coords, _ = gmsh.model.mesh.getElementProperties(kind)
    local = coords.reshape(width, dim)
    bary = np.column_stack((1 - local.sum(axis=1), local))
    tuples = list(combinations_with_replacement(range(dim + 1), degree))
    target = np.eye(dim + 1)[tuples].mean(axis=1)
    matches = np.max(abs(target[:, None] - bary), axis=2) < 1e-12
    if not np.all(matches.sum(axis=1) == 1):
        raise ValueError("Invalid Gmsh high-order simplex node ordering")
    return matches.argmax(axis=1)


def _validate_geometry_nodes(mesh, degree):
    """Require coincident traces, including edges and face-interior nodes.

    A cubic node with barycentric weights (2/3, 1/3, 0, 0) has the key
    (a, a, b). Sorting global corner IDs gives a winding-independent key.
    Each key must correspond to exactly one node ID and vice versa.
    """
    records = []
    for key, dim in (("tet", 3), ("tri", 2)):
        tuples = list(combinations_with_replacement(range(dim + 1), degree))
        idx = mesh[f"{key}{len(tuples)}"].ravel()
        corners = mesh[key][:, tuples].reshape(-1, degree)
        corners.sort(axis=1)
        records.append(np.column_stack((corners, idx)))
    distinct = np.unique(np.concatenate(records), axis=0)
    if np.any((distinct[1:, :-1] == distinct[:-1, :-1]).all(axis=1)) or (
        len(np.unique(distinct[:, -1])) != len(distinct)
    ):
        raise ValueError("Nonconforming high-order mesh: inconsistent shared edge or face nodes")


def extract(
    path,
    spacing=None,
    labels=(),
    export=None,
    sizing=None,
    solid_cad=None,
    targets=None,
    hp_bulk=None,
    hp_reference=False,
    geometry_order="auto",
):
    import gmsh

    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        termination = None
        if solid_cad is None:
            gmsh.open(str(path))
        else:
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "solid_cad", Path(__file__).with_name("solid_cad.py")
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            gmsh.model.add("DG solids")
            termination = module.build(gmsh, **solid_cad)
        sizing_report = None
        generated = solid_cad is not None or path.suffix.lower() == ".geo"
        if generated:
            # Boundary size sampling and Netgen optimization require linear
            # elements. Elevate only after all dimensions have been meshed.
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            if sizing is not None:
                gmsh.model.mesh.clear()  # A .geo can itself contain a Mesh command.
            if spacing is not None:
                _match_rectangular_faces(gmsh, np.asarray(spacing), labels)
            if sizing is None:
                gmsh.model.mesh.generate(3)
            else:
                sizing_report = _generate_graded_mesh(gmsh, sizing, targets, hp_bulk)
            if geometry_order in (2, 3):
                gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
                gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
                gmsh.model.mesh.setOrder(geometry_order)
        # Gmsh types for complete Lagrange simplices (tetrahedron, triangle).
        types_by_order = {1: (4, 2), 2: (11, 9), 3: (29, 21)}
        kinds = list(gmsh.model.mesh.getElementTypes(3))
        degree = next((q for q, (kind, _) in types_by_order.items() if kinds == [kind]), None)
        if degree is None:
            raise ValueError("DGTD requires uniform linear, quadratic or cubic tetrahedra")
        if geometry_order not in ("auto", degree):
            raise ValueError(
                f"geometry_order={geometry_order} does not match element order {degree}. "
                "Supply a CAD source to remesh the geometry."
            )
        minimum = None
        if degree > 1:
            # Sampled quality at corners or a quadrature rule can miss a fold
            # between points. Gmsh bounds the determinant adaptively.
            elements, _ = gmsh.model.mesh.getElementsByType(kinds[0])
            minimum = gmsh.model.mesh.getElementQualities(elements, "minDetJac")
            invalid = np.flatnonzero(~np.isfinite(minimum) | (minimum <= 0))
            if len(invalid) and generated:
                # Curving thin cells can fold the volume map. Preserve CAD
                # boundary nodes (including all Yee traces) during untangling.
                gmsh.option.setNumber("Mesh.HighOrderFixBoundaryNodes", 1)
                gmsh.model.mesh.optimize("HighOrder", niter=3)
                if sizing_report is not None:
                    sizing_report["volume_optimizers"].append("HighOrder")
                elements, _ = gmsh.model.mesh.getElementsByType(kinds[0])
                minimum = gmsh.model.mesh.getElementQualities(elements, "minDetJac")
                invalid = np.flatnonzero(~np.isfinite(minimum) | (minimum <= 0))
            if len(invalid):
                tag = int(elements[invalid[0]])
                raise ValueError(
                    f"Nonpositive or nonfinite geometry Jacobian in tetrahedron {tag}. "
                    "Refine the CAD surface or optimize the high-order mesh."
                )
        if "step" in (solid_cad or {}):
            module.step_module().measure(
                gmsh.model, solid_cad["step"], 3, degree, kinds[0], minimum
            )
        solids = (solid_cad or {}).get("solids", ())
        if any(kind == "FractalBox" for kind, _ in solids):
            module.step_module("terrain_cad").label_cells(gmsh.model, solids, 3, kinds[0])
        node_ids, coordinates, _ = gmsh.model.mesh.getNodes()
        if not np.isfinite(coordinates).all():
            raise ValueError("Nonfinite Gmsh mesh coordinates")
        permutation = np.argsort(node_ids)
        ordered_ids = node_ids[permutation]
        result = {"vertices": coordinates.reshape(-1, 3)[permutation]}
        if hp_reference:
            result["vertex_entities"] = vertex_entities(gmsh.model, 3, ordered_ids)
        termination_mask = []
        for (dim, key), kind in zip(((3, "tet"), (2, "tri")), types_by_order[degree]):
            perm = _geometry_permutation(gmsh, kind, dim, degree) if degree > 1 else None
            width = len(perm) if degree > 1 else dim + 1
            blocks, labels, names = [], [], []
            for _, entity in gmsh.model.getEntities(dim):
                types, _, nodes = gmsh.model.mesh.getElements(dim, entity)
                if not len(types):
                    continue
                groups = gmsh.model.getPhysicalGroupsForEntity(dim, entity)
                if dim == 2 and not len(groups):
                    continue  # Volume connectivity identifies ordinary material interfaces.
                if len(groups) != 1:
                    raise ValueError(
                        f"Gmsh entity ({dim}, {entity}) needs one named physical group"
                    )
                name = _physical_name(gmsh, dim, groups[0])
                if not name or list(types) != [kind]:
                    raise ValueError(
                        f"DGTD requires named tetrahedra and triangles of the same order, got {name!r}, {types}"
                    )
                if name not in names:
                    names.append(name)
                block = np.searchsorted(ordered_ids, nodes[0]).reshape(-1, width)
                if np.any(block >= len(ordered_ids)) or not np.array_equal(
                    ordered_ids[block.ravel()], nodes[0]
                ):
                    raise ValueError(f"Unknown Gmsh node on entity ({dim}, {entity})")
                blocks.append(block)
                if dim == 2 and termination is not None:
                    termination_mask.append(np.full(len(block), entity in termination, dtype=bool))
                labels.append(np.full(len(block), names.index(name), dtype=np.int32))
            if not blocks:
                raise ValueError(f"Gmsh mesh has no named {key} elements")
            cells = np.vstack(blocks)
            result[key] = np.ascontiguousarray(cells[:, : dim + 1])
            if degree > 1:
                result[f"{key}{width}"] = np.ascontiguousarray(cells[:, perm])
            result[key + "_group"] = np.concatenate(labels)
            result[key + "_names"] = np.array(names)
        if degree > 1:
            _validate_geometry_nodes(result, degree)
        if termination is not None:
            # Keep the CAD distinction even when the enclosure and device
            # share a physical group. The preview excludes virtual guides.
            mask = np.concatenate(termination_mask)
            result["termination_faces"] = result["tri"][mask]
            if export is not None:
                result["preview_outer"] = mask
        result["gmsh_version"] = np.array(gmsh.__version__)
        if sizing_report is not None:
            result["mesh_sizing"] = np.array(json.dumps(sizing_report, sort_keys=True))
        if export is not None:
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.option.setNumber("Mesh.Binary", 1)
            gmsh.write(str(export))
        return result
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    source = Path(sys.argv[1])
    options = json.loads(sys.argv[3] if len(sys.argv) > 3 else source.read_text())
    np.savez(sys.argv[2], **extract(source, **options))
