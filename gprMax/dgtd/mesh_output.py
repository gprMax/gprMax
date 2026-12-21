"""Record the same physical mesh and constitutive data for both DGTD regions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from gprMax._version import __version__
from gprMax.impedance_surfaces import surface_impedance_model_to_geometry_metadata
from gprMax.vtkhdf_filehandlers.vtk_unstructured_grid import VtkUnstructuredGrid
from gprMax.vtkhdf_filehandlers.vtkhdf import VtkCellType

from .bulk import mapped_materials
from .virtual_guide import write_guide_ranges


def _box_boundary(points, triangles, bounds):
    """Recognise a complete Cartesian enclosure when native CAD labels are absent."""
    # Imported meshes lack the native CAD ancestry. A face on a bounding
    # plane alone is insufficient (e.g. the end of a cylindrical device).
    span = bounds[1] - bounds[0]
    on_plane = np.abs(points[:, None, :] - bounds) <= 1e-10 * span
    faces = on_plane[triangles].all(axis=1)
    outer = faces.any(axis=(1, 2))
    a, b, c = points[triangles[outer]].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    covered = np.einsum("ijk,i->jk", faces[outer], area)
    if not np.allclose(covered, np.prod(span) / span, rtol=1e-8, atol=0):
        outer[:] = False
    return outer


class MeshOutput:
    """Resolve volume and surface names while the model definitions are available."""

    def __init__(self, region_id, mesh, spec, op, materials, wall_models):
        self.mesh, self.op = mesh, op
        wall_ids, wall_hashes = {}, {}
        self.impedance_models = {}
        for name in sorted(map(str, mesh["tri_names"])):
            value = spec.boundaries.get(name, name)
            wall_ids[name] = getattr(value, "ID", value)
            law = wall_models.get(value) if isinstance(value, str) else value
            if law is not None:
                wall_hashes[name] = law.model_hash
                self.impedance_models[name] = surface_impedance_model_to_geometry_metadata(law)

        mapping = mapped_materials(spec)
        volumes = {name: mapping.get(name, name) for name in map(str, mesh["tet_names"])}
        self.volumes, self.walls = volumes, wall_ids
        table = {m.ID: (m.er, m.se, m.mr, m.sm) for m in materials}
        self.volume_properties = np.array([table[volumes[name]] for name in mesh["tet_names"]])
        imported = spec.geometry and spec.geometry.suffix.lower() == ".msh"
        self.metadata = {
            "id": region_id,
            "geometry": str(spec.geometry) if spec.geometry else "native Gmsh solids",
            "gmsh_version": str(mesh["gmsh_version"]),
            "mesh_sha256": op.mesh_hash,
            "length_scale": spec.length_scale,
            "origin": spec.origin,
            "order": spec.order,
            "tetrahedra": op.k,
            "physical_tetrahedra": op.physical_count,
            "nodes_per_element": op.n,
            "element_dt_limit": op.dt_limit,
            "courant": spec.courant,
            "time_integrator": spec.time_integrator,
            "lts_levels": spec.lts_levels if spec.time_integrator.startswith("lts-") else 1,
            "mesh_mode": "imported" if imported else "cad",
            "materials": json.dumps(volumes),
            "constitutive_axes_xyz": json.dumps(op.bulk.material_metadata()),
            "boundaries": json.dumps(wall_ids),
            "impedance_sha256": json.dumps(wall_hashes),
        }
        if spec.solid_cad is not None:
            self.metadata["cad_model"] = json.dumps(spec.solid_cad)
        if "mesh_sizing" in mesh:
            self.metadata["mesh_mode"] = "physics"
            self.metadata["mesh_sizing"] = str(mesh["mesh_sizing"])

    def write_preview(self, msh_path, *, yee_grid=None):
        """Publish the original Gmsh mesh and its placed physical geometry for ParaView."""
        vtk_path = msh_path.with_suffix(".vtkhdf")
        msh_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=msh_path.parent) as directory:
            preview = Path(directory) / vtk_path.name
            self._write_vtkhdf(preview, yee_grid)
            if msh_path.resolve() != Path(self.metadata["geometry"]):
                original = Path(directory) / msh_path.name
                original.write_bytes(self.mesh["msh_file"])
                original.replace(msh_path)
            preview.replace(vtk_path)

    def _outer_triangles(self, triangles):
        """Separate computational faces from sheets and walls of excluded solids."""
        if "preview_outer" in self.mesh:
            return self.mesh["preview_outer"]
        if self.op.yee:
            # Imported coupling groups can be renamed by GmshGeometry.boundaries.
            coupling = np.array([self.walls[name] == "yee" for name in self.mesh["tri_names"]])
            return coupling[self.mesh["tri_group"][: len(triangles)]]
        physical = self.op.xyz[: self.op.physical_count]
        bounds = np.stack((physical.min(axis=(0, 1)), physical.max(axis=(0, 1))))
        return _box_boundary(self.mesh["vertices"], triangles, bounds)

    def _write_vtkhdf(self, path, yee_grid):
        mesh = self.mesh
        npoints, ntet, ntri, nwalls = mesh["preview_counts"]
        counts = (ntet, ntri)
        types = np.repeat(np.array([VtkCellType.TETRA, VtkCellType.TRIANGLE], np.uint8), counts)
        dimensions = np.repeat(np.array([3, 2], np.uint8), counts)
        triangles = mesh["tri"][:ntri]
        roles = np.zeros(ntet + ntri, dtype=np.uint8)
        roles[ntet:] = np.where(self._outer_triangles(triangles), 2, 1)
        connectivity = np.concatenate((mesh["tet"][:ntet].ravel(), triangles.ravel()))
        offsets = np.empty(len(types) + 1, dtype=np.int64)
        offsets[0] = 0
        # A linear simplex of dimension d has d + 1 vertices.
        np.cumsum(dimensions + 1, dtype=np.int64, out=offsets[1:])

        # Keep physical groups distinct even when several map to the same material.
        volumes, walls = mesh["tet_names"], mesh["tri_names"][:nwalls]
        groups = np.concatenate((mesh["tet_group"][:ntet], len(volumes) + mesh["tri_group"][:ntri]))
        labels = [self.volumes[v] for v in volumes] + [self.walls[w] for w in walls]
        materials = {label: i for i, label in enumerate(dict.fromkeys(labels))}
        material_ids = np.array([materials[label] for label in labels], dtype=np.int32)
        with VtkUnstructuredGrid(
            path, mesh["vertices"][:npoints], types, connectivity, offsets
        ) as vtk:
            vtk.add_cell_data("CellDimension", dimensions)
            vtk.add_cell_data("CellRole", roles)
            vtk.add_field_data("cell_role_names", ["Volume", "Physical surface", "Outer boundary"])
            vtk.add_cell_data("Material", material_ids[groups])
            vtk.add_cell_data("TagID", groups + 1)
            vtk.add_field_data("gprMax_version", __version__)
            vtk.add_field_data("material_ids", list(materials))
            vtk.add_field_data("geometry_tag_ids", np.arange(1, len(labels) + 1, dtype=np.int32))
            vtk.add_field_data("geometry_tag_names", [*volumes, *walls])
            if yee_grid is not None:
                # The regular host lattice needs only its size, spacing and
                # the integer bounds of the cutout owned by the DGTD solver.
                link = yee_grid.dgtd_geometry.link
                vtk.add_field_data("yee_grid_size", yee_grid.size)
                vtk.add_field_data("yee_grid_spacing", yee_grid.dl)
                vtk.add_field_data("yee_subgrid_lower", link.lo)
                vtk.add_field_data("yee_subgrid_upper", link.hi)

    def write(self, group):
        group.attrs.update(self.metadata)
        if "refinement" in self.mesh:
            from .refinement import write_report

            write_report(group, self.mesh["refinement"])
        write_guide_ranges(group, self.op)
        for key in ("vertices", "tet", "tri", "tet_group", "tri_group"):
            group.create_dataset(key, data=self.mesh[key], compression="gzip", shuffle=True)
        for key in ("tet_names", "tri_names"):
            group.create_dataset(key, data=self.mesh[key].astype(object), dtype=h5py.string_dtype())
        group["vertices"].attrs["units"] = "m"
        volume = group.create_dataset("volume_properties", data=self.volume_properties)
        volume.attrs["columns"] = [
            "relative_permittivity",
            "electric_conductivity_S_per_m",
            "relative_permeability",
            "magnetic_conductivity_ohm_per_m",
        ]
        if self.impedance_models:
            group["impedance_models"] = json.dumps(self.impedance_models)
