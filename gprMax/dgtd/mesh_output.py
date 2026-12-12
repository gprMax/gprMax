"""Record the same physical mesh and constitutive data for both DGTD regions."""

import json

import h5py
import numpy as np

from gprMax.impedance_surfaces import surface_impedance_model_to_geometry_metadata

from .bulk import mapped_materials
from .virtual_guide import write_guide_ranges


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

    def write(self, group):
        group.attrs.update(self.metadata)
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
