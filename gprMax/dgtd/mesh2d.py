"""Generate, validate and publish triangular DGTD meshes in the physical plane."""

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from gprMax.grid.coordinates import domain_origin

from gprMax._version import __version__
from gprMax.vtkhdf_filehandlers.vtk_unstructured_grid import VtkUnstructuredGrid
from gprMax.vtkhdf_filehandlers.vtkhdf import VtkCellType

from . import SUBGRID_INTEGRATORS, _RegionSpec, check_mesh_worker, require_gmsh
from .bulk import mapped_materials, register_axes
from .operator import _sizing_options


@dataclass
class TriangleMesh:
    """CCW Lagrange triangles and labelled edges, with corner indices first.

    Coordinates are in metres. The two columns of points follow the cyclic
    axes (u,v,w) where w is invariant. Vertices retain global xyz order.
    """

    points: np.ndarray
    vertices: np.ndarray
    tri_nodes: np.ndarray
    bary: np.ndarray
    edge_nodes: np.ndarray
    tri_group: np.ndarray
    edge_group: np.ndarray
    mesh_sizing: dict | None
    gmsh_version: str
    msh_file: bytes
    spec: _RegionSpec
    refinement: dict | None = None
    step_assembly: str | None = None
    step_cache_hit: bool = False
    physical_groups: np.ndarray | None = None
    virtual_guides: dict = field(default_factory=dict)
    virtual_seams: dict = field(default_factory=dict)
    vertex_entities: np.ndarray | None = None

    @property
    def physical_count(self):
        return len(self.tri) - sum(len(g.elements) for g in self.virtual_guides.values())

    @property
    def tri(self):
        return self.tri_nodes[:, :3]

    @property
    def edge(self):
        return self.edge_nodes[:, :2]

    @property
    def geometry_order(self):
        return self.edge_nodes.shape[1] - 1

    @cached_property
    def mesh_hash(self):
        digest = hashlib.sha256()
        for table in (
            self.vertices,
            self.tri_nodes,
            self.tri_group,
            self.edge_nodes,
            self.edge_group,
        ):
            digest.update(np.ascontiguousarray(table).view(np.uint8))
        if self.physical_groups is not None and not np.array_equal(self.physical_groups, self.tri_group):
            digest.update(np.ascontiguousarray(self.physical_groups).view(np.uint8))
        return digest.hexdigest()


def _targets(targets, spec, uv):
    points, sizes = (np.asarray(x, dtype=float) for x in targets)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or sizes.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(sizes).all()
        or np.any(sizes <= 0)
    ):
        raise ValueError("2D mesh refinement needs finite (N,2) points and N positive sizes")
    xyz = np.tile(np.asarray(spec.bounds[0], dtype=float), (len(points), 1))
    xyz[:, uv] = points
    return np.column_stack((xyz - spec.origin, sizes)) / spec.length_scale


def _generate(spec, options, targets, uv):
    # Gmsh sessions and CAD includes are process-global. Keep the caller's
    # session intact, and keep large CAD and refinement arrays outside argv.
    require_gmsh()
    with TemporaryDirectory() as tmp:
        inputs = Path(tmp) / "options.json"
        output = Path(tmp) / "mesh.npz"
        from .hp_mesh import BulkTargets

        if isinstance(targets, BulkTargets):
            targets = targets.write(options, inputs.with_name("bulk.npz"), spec, uv)
        elif spec.hp_reference:
            options["hp_reference"] = True
        if targets is not None:
            if "sizing" not in options:
                raise ValueError("2D DGTD refinement requires native CAD or .geo and a mesh preset")
            marks = _targets(targets, spec, uv)
            if len(marks):
                options["targets"] = str(inputs.with_suffix(".npy"))
                np.save(options["targets"], marks, allow_pickle=False)
        if "step" in (spec.solid_cad or {}):
            from .step_mesh import generate

            return generate(options, output, planar=True)
        inputs.write_text(json.dumps(options, default=lambda obj: obj.tolist()))
        worker = Path(__file__).with_name("planar_cad.py")
        result = subprocess.run(
            [sys.executable, "-P", str(worker), str(inputs), str(output)],
            capture_output=True,
            text=True,
            cwd=spec.geometry.parent if spec.geometry else tmp,
        )
        check_mesh_worker(result, f"Gmsh failed for {spec.geometry or 'native planar solids'}")
        with np.load(output, allow_pickle=False) as archive:
            data = dict(archive)
        data["msh_file"] = output.with_suffix(".msh").read_bytes()
    return data


def _orient(points, tri, bary):
    """Reverse clockwise cells, including the high-order nodes on all three sides."""
    a, b, c = points[tri[:, :3]].transpose(1, 0, 2)
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    if np.any(det == 0):
        raise ValueError("Degenerate triangle in 2D DGTD mesh")
    swap = np.linalg.norm(bary[:, None, [0, 2, 1]] - bary, axis=-1).argmin(axis=1)
    tri[det < 0] = tri[det < 0][:, swap]


def _edges(tri, edge, labels, outer):
    """Match every curve against its triangle trace, including Q2 and Q3 nodes."""
    # In Gmsh order the interior nodes of sides 01, 12, 20 follow the corners.
    interior = edge.shape[1] - 2
    sides = [[i, (i + 1) % 3, *range(3 + i * interior, 3 + (i + 1) * interior)] for i in range(3)]
    traces = np.vstack([tri[:, side] for side in sides] + [edge])
    reverse = traces[:, 0] > traces[:, 1]
    traces[reverse] = traces[reverse][:, [1, 0, *range(1 + interior, 1, -1)]]
    _, first, ids = np.unique(traces[:, :2], axis=0, return_index=True, return_inverse=True)
    ids = ids.ravel()
    canonical = traces[first]
    if not np.array_equal(canonical[ids], traces):
        raise ValueError("Nonconforming high-order DGTD mesh with inconsistent shared edge nodes")
    if interior:
        keys = [np.unique(tri[:, :3]), canonical[:, 2:].ravel(), tri[:, 3 + 3 * interior :].ravel()]
        nodes = np.concatenate(keys)
        if len(np.unique(nodes)) != len(nodes):
            raise ValueError("Nonconforming high-order DGTD mesh with reused geometry nodes")
    cell_ids, line_ids = np.split(ids, [3 * len(tri)])
    counts = np.bincount(cell_ids, minlength=len(first))
    if np.any(counts == 0) or np.any(counts > 2) or len(np.unique(line_ids)) != len(line_ids):
        raise ValueError("Detached, duplicate or non-manifold DGTD edge")
    winding = np.bincount(cell_ids, weights=reverse[: len(cell_ids)], minlength=len(first))
    if np.any((counts == 2) & (winding != 1)):
        raise ValueError("DGTD triangles overlap on a common edge")
    names = np.full(len(first), "interface", dtype=object)
    names[counts == 1] = outer
    names[line_ids] = labels
    if np.any((names == "interface") & (counts == 1)) or np.any((names == "yee") & (counts == 2)):
        raise ValueError("An interface needs two triangles and a Yee edge needs one triangle")
    selected = names != "interface"
    return canonical[selected], names[selected].astype(str)


def _map_names(names, mapping, kind):
    unique, indices = np.unique(names, return_inverse=True)
    if unknown := mapping.keys() - set(unique):
        raise ValueError(f"Unknown DGTD {kind} names: {sorted(unknown)}")
    return np.array([mapping.get(name, name) for name in unique], dtype=str)[indices]


def _fit_pml(options, spec, uv, widths):
    """Fit metric UPML entrances that are finer than the requested mesh."""
    sizing = options["sizing"]
    # Match the wall sizing in planar_cad._limits. A coarser bulk target
    # does not require splitting an already resolved boundary strip.
    bulk = max((m["bulk_target_m"] for m in sizing["media"].values()), default=np.inf)
    target = min(
        sizing["max_size"] or np.inf,
        sizing["boundary_size"] or np.inf,
        sizing["interface_factor"] * bulk,
    )
    bounds = np.asarray(spec.bounds)[:, uv]
    widths = np.asarray(widths).reshape(2, 3)[:, uv]
    if np.any(widths.sum(axis=0) >= np.ptp(bounds, axis=0)):
        return  # pml_profile reports the conflicting widths before stepping.
    cad = options["solid_cad"]
    layers = []
    planes = []
    for side, i in zip(*np.nonzero((widths > 0) & (widths < target))):
        width = widths[side, i] / spec.length_scale
        axis = uv[i]
        # Limit new CAD features to three halvings of the nominal target.
        # This bounds the extra grading even when growth_rate is one.
        if cad is not None and widths[side, i] >= target / 8:
            # As for internal slabs, split the native CAD at the entrance
            # without adding an interface material or a wall.
            a, b = np.array(cad["bounds"])[:, uv].astype(float)
            a[i] = b[i] = a[i] + width if side == 0 else b[i] - width
            planes.append((a.tolist(), b.tolist()))
        else:
            # Keep external CAD intact. Also avoid introducing extremely
            # narrow CAD strips that can force global mesh refinement.
            face = (bounds[side, i] - spec.origin[axis]) / spec.length_scale
            layers.append((axis, face, width))
    if planes:
        options["solid_cad"] = dict(cad, planes=[*cad["planes"], *planes])
    if layers:
        options["pml_layers"] = layers


def read_mesh_2d(
    spec: _RegionSpec, *, dl=None, materials=(), targets=None, wall_models=(), pml_widths=None
) -> TriangleMesh:
    """Build an oriented planar mesh, mapping physical names to material and wall IDs.

    dl is the host spacing in xyz metres. Optional pilot targets contain an
    (N,2) array of cyclic uv positions and an (N,) array of sizes in metres.
    """
    axis = spec.mode.invariant_axis
    uv = [(axis + 1) % 3, (axis + 2) % 3]
    bounds = np.array(spec.bounds, dtype=float)[:, uv]
    register_axes(spec, materials)
    outer = "yee" if spec.time_integrator in SUBGRID_INTEGRATORS else "pec"
    boundaries = {k: str(getattr(v, "ID", v)) for k, v in spec.boundaries.items()}
    options = dict(
        geometry=str(spec.geometry or ""),
        solid_cad=spec.solid_cad,
        axis=axis,
        outer=outer,
        boundaries=boundaries,
        geometry_order=spec.geometry_order,
    )
    if spec.match_yee:
        if dl is None:
            raise ValueError("match_yee requires a Yee grid spacing")
        dl = np.asarray(dl, dtype=float)
        if dl.shape != (3,) or not np.all(np.isfinite(dl[uv]) & (dl[uv] > 0)):
            raise ValueError("match_yee needs positive, finite in-plane spacings")
        options["spacing"] = dl / spec.length_scale
        options["spacing"][axis] = 1.0
    if spec.mesh_sizing and (spec.geometry is None or spec.geometry.suffix.lower() == ".geo"):
        options["sizing"] = _sizing_options(spec, materials)
        if pml_widths is not None and np.any(pml_widths):
            _fit_pml(options, spec, uv, pml_widths)
    data = _generate(spec, options, targets, uv)
    vertices = data["vertices"] * spec.length_scale + spec.origin
    tri = data["tri_nodes"]
    points = np.ascontiguousarray(vertices[:, uv])
    if not np.isfinite(vertices).all() or not len(tri):
        raise ValueError("2D DGTD requires finite vertices and at least one triangle")
    used = vertices[np.unique(tri)]
    span = np.ptp(bounds, axis=0)
    if np.max(np.abs(used[:, axis] - spec.bounds[0][axis])) > 1e-9 * span.max():
        raise ValueError("Gmsh triangles must lie in the declared DGTD plane")
    actual = np.stack((used.min(axis=0), used.max(axis=0)))[:, uv]
    if not np.allclose(actual, bounds, rtol=0, atol=1e-8 * span):
        raise ValueError(f"2D DGTD mesh bounds {actual.tolist()} differ from {bounds.tolist()}")
    _orient(points, tri, data["bary"])
    media = _map_names(data["tri_group"], mapped_materials(spec), "surface")
    labels = _map_names(data["edge_group"], boundaries, "curve")
    allowed = {"pec", "pmc", "interface", "yee", *wall_models}
    allowed.update((spec.solid_cad or {}).get("impedance_walls", ()))
    allowed.update(model.ID for model in spec.boundaries.values() if hasattr(model, "ID"))
    if unknown := set(labels) - allowed:
        raise ValueError(f"Unsupported planar DGTD edge conditions: {sorted(unknown)}")
    if outer != "yee" and "yee" in labels:
        raise ValueError("A Yee boundary requires a DGTD subgrid")
    edge, walls = _edges(tri, data["edge_nodes"], labels, outer)
    if spec.match_yee:
        endpoints = points[edge[walls == "yee", :2]]
        widths = np.abs(endpoints[:, 1] - endpoints[:, 0]) / dl[uv]
        if not np.allclose(np.sort(widths, axis=1), (0, 1), atol=1e-8, rtol=0):
            raise ValueError("match_yee requires exactly one boundary segment per Yee interval")
    mesh = TriangleMesh(
        points,
        vertices,
        tri,
        data["bary"],
        edge,
        media,
        walls,
        json.loads(str(data["mesh_sizing"])),
        str(data["gmsh_version"]),
        data["msh_file"],
        spec,
        step_assembly=str(data["step_assembly"]) if "step_assembly" in data else None,
        step_cache_hit=data.get("step_cache_hit", False),
        physical_groups=data["tri_group"],
        vertex_entities=data.get("vertex_entities"),
    )
    if getattr(spec, "virtual_lines", None):
        from .virtual_line import attach_virtual_lines

        attach_virtual_lines(mesh)
    return mesh


def write_mesh_2d(group, mesh: TriangleMesh, wall_models=None):
    """Write placed xyz vertices, cell and boundary connectivity and label tables."""
    spec = mesh.spec
    imported = spec.geometry and spec.geometry.suffix.lower() == ".msh"
    if getattr(mesh, "virtual_guides", None):
        group.attrs["physical_triangles"] = mesh.physical_count
        for number, guide in mesh.virtual_guides.items():
            aux = group.create_group(f"matched_guides/port{number}")
            # Disambiguate the physical rear trace and auxiliary strip on
            # nonmanifold reference edges in the saved connectivity.
            pairs = [
                [a, b, device, strip]
                for (a, b), (device, strip) in mesh.virtual_seams.items()
                if guide.elements[0] <= strip <= guide.elements[-1]
            ]
            seam = aux.create_dataset("reference_edges", data=np.asarray(pairs, np.int64))
            seam.attrs["columns"] = ["vertex_a", "vertex_b", "device_triangle", "guide_triangle"]
            aux.attrs.update(
                first_triangle=int(guide.elements[0]),
                triangles=len(guide.elements),
                axial_layers=guide.length,
                pml_layers=guide.pml,
                layer_spacing_m=guide.spacing,
            )
    materials = mapped_materials(spec)
    boundaries = {name: str(getattr(value, "ID", value)) for name, value in spec.boundaries.items()}
    for material in np.unique(mesh.tri_group):
        if material not in materials.values():
            materials[material] = material
    for wall in np.unique(mesh.edge_group):
        if wall not in boundaries.values():
            boundaries[wall] = wall
    group.attrs.update(
        spatial_dimension=2,
        mode=spec.mode.mode,
        invariant_axis=spec.mode.invariant_axis_name,
        geometry_order=mesh.geometry_order,
        order=spec.order,
        mesh_sha256=mesh.mesh_hash,
        triangles=len(mesh.tri),
        gmsh_version=mesh.gmsh_version,
        origin=spec.origin,
        length_scale=spec.length_scale,
        geometry=str(spec.geometry or "native Gmsh solids"),
        mesh_mode="imported" if imported else "cad",
        materials=json.dumps(materials),
        boundaries=json.dumps(boundaries),
    )
    if mesh.mesh_sizing is not None:
        group.attrs.update(mesh_mode="physics", mesh_sizing=json.dumps(mesh.mesh_sizing))
    if wall_models:
        from gprMax.impedance_surfaces import surface_impedance_model_to_geometry_metadata

        group.attrs["impedance_sha256"] = json.dumps(
            {name: model.model_hash for name, model in wall_models.items()}
        )
        group["impedance_models"] = json.dumps(
            {
                name: surface_impedance_model_to_geometry_metadata(model)
                for name, model in wall_models.items()
            }
        )
    if spec.solid_cad is not None:
        group.attrs["cad_model"] = json.dumps(spec.solid_cad, default=lambda obj: obj.tolist())
    if mesh.step_assembly:
        group.attrs.update(step_assembly=mesh.step_assembly, step_cache_hit=mesh.step_cache_hit)
        group.attrs["geometry"] = spec.solid_cad["step"]["path"]
    compress = dict(compression="gzip", shuffle=True)
    xyz = group.create_dataset("vertices", data=mesh.vertices, **compress)
    xyz.attrs["units"] = "m"
    if mesh.physical_groups is not None and not np.array_equal(mesh.physical_groups, mesh.tri_group):
        names, groups = np.unique(mesh.physical_groups, return_inverse=True)
        group.create_dataset("tri_tag", data=groups.astype(np.int32), **compress)
        group.create_dataset("tri_tag_names", data=names.astype(object), dtype=h5py.string_dtype())
    q = mesh.geometry_order
    t = np.r_[0, 1, np.arange(1, q) / q]
    for kind, count, nodes, labels, bary in (
        ("tri", 3, mesh.tri_nodes, mesh.tri_group, mesh.bary),
        ("edge", 2, mesh.edge_nodes, mesh.edge_group, np.column_stack((1 - t, t))),
    ):
        names, groups = np.unique(labels, return_inverse=True)
        group.create_dataset(kind, data=nodes[:, :count], **compress)
        group.create_dataset(kind + "_group", data=groups.astype(np.int32), **compress)
        group.create_dataset(kind + "_names", data=names.astype(object), dtype=h5py.string_dtype())
        if q > 1:
            dataset = group.create_dataset(f"{kind}{nodes.shape[1]}", data=nodes, **compress)
            dataset.attrs["barycentric_nodes"] = bary


def write_preview_2d(
    path, mesh: TriangleMesh, spec: _RegionSpec, *, yee_grid=None, op=None, dt=None
):
    """Publish the Gmsh model and its placed VTKHDF triangle and curve preview."""
    # Q1–Q3 Gmsh and VTK triangles/curves share corner-first edge ordering.
    # The VTK quadratic-edge and Lagrange-curve type codes are 21 and 68.
    kinds = {
        1: (VtkCellType.TRIANGLE, VtkCellType.LINE),
        2: (VtkCellType.QUADRATIC_TRIANGLE, 21),
        3: (VtkCellType.LAGRANGE_TRIANGLE, 68),
    }
    cells, edges = mesh.tri_nodes, mesh.edge_nodes
    counts = (len(cells), len(edges))
    types = np.repeat(np.array(kinds[mesh.geometry_order], dtype=np.uint8), counts)
    dimensions = np.repeat(np.array([2, 1], dtype=np.uint8), counts)
    axis = spec.mode.invariant_axis
    bounds = np.array(spec.bounds)[:, [(axis + 1) % 3, (axis + 2) % 3]]
    on_plane = np.abs(mesh.points[:, None] - bounds) <= 1e-9 * np.ptp(bounds, axis=0)
    outer = on_plane[edges].all(axis=1).any(axis=(1, 2))
    roles = np.zeros(len(types), dtype=np.uint8)
    roles[len(cells) :] = np.where(outer, 2, 1)
    connectivity = np.concatenate((cells.ravel(), edges.ravel()))
    widths = np.repeat([cells.shape[1], edges.shape[1]], counts)
    offsets = np.r_[0, np.cumsum(widths, dtype=np.int64)]
    names, groups = np.unique(np.r_[mesh.tri_group, mesh.edge_group], return_inverse=True)
    physical = mesh.tri_group if mesh.physical_groups is None else mesh.physical_groups
    tags, tag_ids = np.unique(np.r_[physical, mesh.edge_group], return_inverse=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        preview = Path(tmp) / path.with_suffix(".vtkhdf").name
        with VtkUnstructuredGrid(preview, mesh.vertices, types, connectivity, offsets) as vtk:
            vtk.add_cell_data("CellDimension", dimensions)
            vtk.add_cell_data("CellRole", roles)
            vtk.add_field_data("cell_role_names", ["Surface", "Physical curve", "Outer boundary"])
            vtk.add_cell_data("Material", groups.astype(np.int32))
            vtk.add_cell_data("TagID", tag_ids.astype(np.int32) + 1)
            if getattr(op, "hp", None) is not None:
                from .hp import preview as preview_hp

                preview_hp(vtk, op, counts)
            vtk.add_field_data("gprMax_version", __version__)
            vtk.add_field_data("spatial_dimension", 2)
            vtk.add_field_data("invariant_axis_index", [axis])
            vtk.add_field_data("geometry_order", mesh.geometry_order)
            vtk.add_field_data("material_ids", names.tolist())
            vtk.add_field_data("geometry_tag_ids", np.arange(1, len(tags) + 1, dtype=np.int32))
            vtk.add_field_data("geometry_tag_names", tags.tolist())
            if yee_grid is not None:
                link = yee_grid.dgtd_geometry.link
                vtk.add_field_data("yee_grid_size", yee_grid.size)
                vtk.add_field_data("yee_grid_spacing", yee_grid.dl)
                vtk.add_field_data("yee_grid_origin", domain_origin(yee_grid))
                vtk.add_field_data("yee_subgrid_lower", link.lo)
                vtk.add_field_data("yee_subgrid_upper", link.hi)
        if mesh.step_assembly:
            from .step_mesh import write_report

            report = preview.with_suffix(".step.json")
            write_report(
                report,
                mesh.step_assembly,
                mesh.step_cache_hit,
                op,
                dt,
                yee_grid,
                field_order=spec.order,
                mesh_hash=mesh.mesh_hash,
            )
            report.replace(path.with_suffix(".step.json"))
        if path.resolve() != spec.geometry:
            original = Path(tmp) / path.name
            original.write_bytes(mesh.msh_file)
            original.replace(path)
        preview.replace(path.with_suffix(".vtkhdf"))
