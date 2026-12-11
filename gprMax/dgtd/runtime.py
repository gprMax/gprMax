"""Advance a tetrahedral DGTD subgrid and its adjacent Yee magnetic samples."""

import json
import logging
import math
import tempfile
from copy import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

import gprMax.config as config
from gprMax.impedance_surfaces import surface_impedance_model_to_geometry_metadata

from .backends import CUDA
from .coupling import YeeCoupling
from .cuda_graph import capture
from .operator import DGOperator, read_mesh
from .rk4 import RK_C, RK4Stepper

logger = logging.getLogger(__name__)


def _local_materials(grid, region):
    """Rebuild directional combinations from the DG-local scalar laws.

    A host composite can point at the old scalar after a region adds poles
    to one of its axes. Keep a private contiguous numbering for replacements.
    """
    materials = [copy(m) for m in grid.materials if m.directional_materials is None]
    for index, material in enumerate(materials):
        material.numID = index
    local = SimpleNamespace(
        materials=materials,
        surface_impedance_models=grid.surface_impedance_models,
        dgtd_materials=True,
        dt=None,
    )
    for obj in region.bulk_children:
        obj.build(local)
    return local.materials


class DGGeometry:
    """Mesh and coupling operators shared by geometry-only and time-domain runs."""

    def __init__(self, grid):
        spec = grid.dgtd
        region = grid.dgtd_region
        materials = _local_materials(grid, region)
        self.mesh = mesh = read_mesh(
            spec, grid.dl, materials=materials, export=config.sim_config.args.geometry_only
        )
        eps0 = config.sim_config.em_consts["e0"]
        from .mode_output import export_port_fields
        from .vector_port import physical_backing_step_limit
        from .virtual_guide import attach_virtual_guides

        attach_virtual_guides(mesh, spec, region.runtime_children)
        self.op = op = DGOperator(
            mesh, spec, materials, grid.surface_impedance_models, eps0, config.m0
        )
        # Imported meshes can refer to a wall model by its physical surface name.
        # Resolve it once the operator knows which faces have a fitted law.
        if len(op.wall_coeff) > 1 and spec.time_integrator == "verlet":
            if region.solver.time_integrator == "verlet":
                raise ValueError("Impedance walls in a DGTD subgrid require RK4")
            grid.dgtd = spec = replace(spec, time_integrator="rk4")
        self.integrator = spec.time_integrator
        if self.integrator == "verlet":
            # Negative wall indices select centered traces at interior faces and
            # ideal walls. Native RK4 port and plane-wave lifts use upwind traces.
            op.wall[:, :, 0][op.plus[:, :, 0] >= -2] = -1
        self.link = YeeCoupling(op, grid, eps0)
        edge_omega = self.link.prepare_exchange(op, grid.dt, self.integrator)
        # Reserve room for the DG volume curl as well as the shared edges.
        # Both integrators advance the same edge subsystem on the fine clock.
        edge_dt_limit = spec.courant / edge_omega
        limit = physical_backing_step_limit(
            op, region.runtime_children, min(op.dt_limit, edge_dt_limit)
        )
        self.steps = max(1, math.ceil(grid.dt / (2 * limit)))
        self.dt = grid.dt / (2 * self.steps)
        op.prepare_walls(self.dt, RK_C)
        export_port_fields(
            region.runtime_children, op, grid.dt, config.get_model_config().output_file_path
        )
        wall_names = set(str(s) for s in mesh["tri_names"])
        boundaries = {s: spec.boundaries.get(s, s) for s in sorted(wall_names)}
        wall_ids = {name: getattr(val, "ID", val) for name, val in boundaries.items()}
        wall_hashes = {}
        self.impedance_models = {}
        for name, val in boundaries.items():
            law = grid.surface_impedance_models.get(val) if isinstance(val, str) else val
            if law is not None:
                wall_hashes[name] = law.model_hash
                self.impedance_models[name] = surface_impedance_model_to_geometry_metadata(law)
        from .bulk import mapped_materials

        mappings = mapped_materials(spec)
        table = {m.ID: (m.er, m.se, m.mr, m.sm) for m in materials}
        materials = {str(s): mappings.get(str(s), str(s)) for s in mesh["tet_names"]}
        self.volume_properties = np.array(
            [table[materials[str(name)]] for name in mesh["tet_names"]]
        )
        self.metadata = {
            "id": region.id,
            "geometry": str(spec.geometry) if spec.geometry else "native Gmsh solids",
            "gmsh_version": str(mesh["gmsh_version"]),
            "mesh_sha256": op.mesh_hash,
            "length_scale": spec.length_scale,
            "origin": spec.origin,
            "order": spec.order,
            "tetrahedra": op.k,
            "physical_tetrahedra": op.physical_count,
            "nodes_per_element": op.n,
            "substeps_per_half_step": self.steps,
            "edge_dt_limit": edge_dt_limit,
            "dt": self.dt,
            "courant": spec.courant,
            "time_integrator": spec.time_integrator,
            "yee_host": "main",
            "coupling": "dgtd_subgrid",
            "interface_flux": "alternating",
            "interface_time": "symmetric",
            "interior_flux": "centered" if self.integrator == "verlet" else "upwind",
            "yee_trace": "mass_corrected",
            "yee_exchange": "dgtd_subgrid",
            "exchange_filter_s2": self.link.filter_weight,
            "magnetic_space": "nodal",
            "match_yee": spec.match_yee,
            "mesh_mode": "imported"
            if spec.geometry and spec.geometry.suffix.lower() == ".msh"
            else "cad",
            "materials": json.dumps(materials),
            "constitutive_axes_xyz": json.dumps(op.bulk.material_metadata()),
            "boundaries": json.dumps(wall_ids),
            "impedance_sha256": json.dumps(wall_hashes),
        }
        self.native_output = None
        if spec.solid_cad is not None:
            self.metadata["cad_model"] = json.dumps(spec.solid_cad)
        if "mesh_sizing" in mesh:
            self.metadata["mesh_mode"] = "physics"
            self.metadata["mesh_sizing"] = str(mesh["mesh_sizing"])
        logger.info(
            "DGTD %s: %d tetrahedra, P%d, %d substeps per Yee half step, dt=%g s",
            grid.name,
            op.k,
            spec.order,
            self.steps,
            self.dt,
        )

    def write_mesh(self, path):
        """Publish the reimportable physical mesh in its original coordinate system."""
        if path.resolve() == Path(self.metadata["geometry"]):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(output.name)
        try:
            with output:
                output.write(self.mesh["msh_file"])
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def write_hdf5(self, group, backend):
        from .virtual_guide import write_guide_ranges

        write_guide_ranges(group, self.op)
        group.attrs.update(self.metadata)
        group.attrs["backend"] = backend
        for key in ("vertices", "tet", "tri", "tet_group", "tri_group"):
            group.create_dataset(key, data=self.mesh[key], compression="gzip", shuffle=True)
        for key in ("tet_names", "tri_names"):
            group[key] = [str(name) for name in self.mesh[key]]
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
        if self.native_output is not None:
            self.native_output.seek(0)
            with h5py.File(self.native_output, "r") as results:
                group.attrs.update(results.attrs)
                for key in results:
                    results.copy(key, group)


class DGTDRuntime:
    def __init__(self, grid, backend):
        geometry = grid.dgtd_geometry
        op, link = geometry.op, geometry.link
        self.steps, self.dt = geometry.steps, geometry.dt
        grid.dgtd_backend = type(backend).__name__
        size = op.size + len(link.edge_ids)
        if size > np.iinfo(np.int32).max:
            raise ValueError("DGTD state exceeds kernel index range")
        self.state = state = backend.zeros(size)
        rhs = backend.zeros(size)
        volume, edges = state[: op.size], state[op.size :]
        edge_rhs = rhs[op.size :]
        self.ports = self.ntff = None
        self.incident = []
        self.field_monitors = None
        self.fine_index = 0
        self.host_dt = grid.dt
        region = grid.dgtd_region
        if region.runtime_children:
            from gprMax.user_objects import cmds_multiuse as multi
            from gprMax.user_objects import cmds_output as output

            from .field_monitors import FieldMonitors
            from .native_ntff import NativeNTFF
            from .native_ports import NativePorts
            from .plane_wave import bind_plane_waves

            # Each solve gets its own modal boundary rows, including when a
            # geometry-fixed sweep reuses the unexcited operator and mesh.
            op = copy(op)
            op.wall, op.wall_coeff = op.wall.copy(), op.wall_coeff.copy()
            children = getattr(grid, "dgtd_case_children", region.runtime_children)
            self.ports = NativePorts(
                children,
                op,
                backend,
                volume,
                rhs[: op.size],
                grid.dt,
                grid.iterations,
                {w.ID: w for w in grid.waveforms},
                integration_dt=self.dt,
                network_models=getattr(grid, "rationalnetworkmodels", None),
            )
            absorber_nodes = self.ports.assert_outside_pml(op, ())
            other_sources = self.ports.has_port_source or any(
                (
                    grid.voltagesources,
                    grid.hertziandipoles,
                    grid.magneticdipoles,
                    grid.transmissionlines,
                    grid.magneticfrillsources,
                    grid.networkexcitation_specs,
                    grid.discreteplanewaves,
                    grid.eigenmodesources,
                    grid.eigenmodeexcitations,
                )
            )
            if not self.ports.all:
                self.ports = None
            self.incident = bind_plane_waves(
                children,
                op,
                backend,
                rhs[: op.size],
                {w.ID: w for w in grid.waveforms},
                self.dt,
                grid.iterations * grid.dt,
                pml_nodes=absorber_nodes,
            )
            self.ntff = NativeNTFF(
                op,
                children,
                grid.dt,
                grid.iterations,
                self.incident,
                pml_nodes=absorber_nodes,
                other_sources=other_sources,
                incident_floor_db=region.solver.rcs_incident_floor_db,
            )
            if any(isinstance(o, (multi.Rx, multi.RxArray, output.Snapshot)) for o in children):
                directory = config.get_model_config().set_snapshots_dir() / region.id
                self.field_monitors = FieldMonitors(
                    op, backend, volume, children, grid.dt, grid.iterations, directory
                )
            if not self.ntff.active:
                self.ntff = None
            self.geometry = geometry
            self.study = config.sim_config.study if hasattr(grid, "dgtd_case_children") else None
            self.sample_count, self.iterations = 0, grid.iterations
            self.native_fields = volume.reshape((op.k, op.n, 6))

        trace = backend.zeros(link.drive.shape[0])
        flux = None if isinstance(backend, CUDA) else backend.zeros(op.k * 4 * op.nf * 6)
        self.maxwell = backend.maxwell(op, state, trace, flux, rhs)
        self.read_e = backend.fields(grid, "E", link.edge_ids, edges, store=False)
        self.write_e = backend.fields(grid, "E", link.edge_ids, edges, store=True)
        self.drive = backend.matrix(link.drive, edges, trace)
        self.return_current = backend.matrix(link.feedback, volume, edge_rhs)

        # The DGTD subgrid advances the adjacent magnetic samples on the fine
        # clock and publishes their midpoint values for the exterior Yee update.
        self.boundary_h = backend.zeros(len(link.h_ids))
        backend.fields(grid, "H", link.h_ids, self.boundary_h, store=False)()
        outer_e = backend.zeros(len(link.outer_e_ids))
        self.read_outer_e = backend.fields(grid, "E", link.outer_e_ids, outer_e, store=False)
        impulse = backend.zeros(len(link.h_ids))
        self.slow_faraday = backend.matrix((grid.dt / 2) * link.faraday_exterior, outer_e, impulse)
        self.kick_h = backend.add_edge_impulse(self.boundary_h, impulse)
        self.fast_ampere = backend.matrix(link.curl, self.boundary_h, edge_rhs, bias=edge_rhs)
        # Apply the same mass-self-adjoint filter to the slow Faraday
        # impulse and to the midpoint field seen by the host Ampère step.
        self.filter_kick = self.filter_readout = ()
        published_h = self.boundary_h
        if link.filter_weight:
            alpha = link.filter_weight
            self.filter_kick = (
                backend.matrix(alpha * link.curl, impulse, edge_rhs),
                backend.matrix(link.magnetic_lift, edge_rhs, volume, bias=volume),
                backend.matrix(link.faraday_shared, edge_rhs, impulse, bias=impulse),
            )
            published_h = backend.zeros(len(link.h_ids))
            self.filter_readout = (
                self.return_current,
                self.fast_ampere,
                backend.matrix(
                    alpha * link.faraday_shared, edge_rhs, published_h, bias=self.boundary_h
                ),
            )
        self.write_h = backend.fields(grid, "H", link.h_ids, published_h, store=True)
        self.histories = []
        self.rk = None
        if geometry.integrator == "verlet":
            self.shear = backend.verlet_stage(state, rhs, op.size)
            self.fast_faraday = backend.matrix((self.dt / 2) * link.faraday_shared, edges, impulse)
            self.electric_material, self.magnetic_material, self.histories = op.bulk.bind_verlet(
                backend, op, volume, rhs[: op.size], self.dt
            )
        else:
            bulk = op.bulk.bind(backend, op, volume, rhs[: op.size]) if op.bulk.blocks else None
            if bulk is not None:
                self.histories = bulk.polarizations
            stage = backend.integrator(state, backend.zeros(size), rhs)
            stage_h = backend.integrator(self.boundary_h, backend.zeros(len(link.h_ids)), impulse)
            faraday = backend.matrix(link.faraday_shared, edges, impulse)
            self.rk = RK4Stepper(
                self.maxwell,
                (stage, stage_h),
                self.ports,
                self.incident,
                bulk,
                dynamic_wall=bool(op.history_size),
                drive=self.drive,
                exchange=(self.return_current, self.fast_ampere, faraday),
            )

        self.graph = None
        if isinstance(backend, CUDA) and not (self.ports or self.incident):
            # Bound graph size on meshes with very small elements.
            self.batch = max(n for n in range(1, min(self.steps, 8) + 1) if self.steps % n == 0)
            self.graph = capture(backend, [self.tick] * self.batch, min_actions=1)
        self.sample = {}
        for field, (ids, matrix) in (("E", link.sample_e), ("H", link.sample_h)):
            # A one-cell box has no interior Yee samples to interpolate.
            # Avoid allocating a zero-length buffer on CUDA.
            if ids.size == 0:
                self.sample[field] = ()
                continue
            samples = backend.zeros(len(ids))
            self.sample[field] = (
                backend.matrix(matrix, volume, samples),
                backend.fields(grid, field, ids, samples, store=True),
            )

    def validate_final_fields(self):
        # Scan on completion, with a bounded host buffer even on a large GPU mesh.
        for field in (self.state, self.boundary_h, *self.histories):
            if field is None:
                continue
            for start in range(0, field.size, 1 << 20):
                block = field[start : start + (1 << 20)]
                if not np.isfinite(block.get() if hasattr(block, "gpudata") else block).all():
                    raise FloatingPointError("Nonfinite field in coupled DGTD solution")

    def _half_step(self):
        if self.graph is not None:
            for _ in range(self.steps // self.batch):
                self.graph()
        else:
            for _ in range(self.steps):
                self.tick()

    def _fast_magnetic_half(self):
        self.drive()
        self.maxwell()
        for update in self.magnetic_material:
            update()
        self.shear(1, self.dt / 2)
        self.fast_faraday()
        self.kick_h()

    def _verlet_tick(self):
        self._fast_magnetic_half()
        self.maxwell()
        self.return_current()
        self.fast_ampere()
        for update in self.electric_material:
            update()
        self.shear(0, self.dt)
        self._fast_magnetic_half()

    def _outer_magnetic_half(self):
        self.read_outer_e()
        self.slow_faraday()
        for action in self.filter_kick:
            action()
        self.kick_h()

    def tick(self):
        if self.rk is None:
            self._verlet_tick()
            return
        # Anchor each group of fine stages to the host sample. Repeatedly
        # adding dt drifts away from hard-source and network sample times.
        time = 0.0
        if self.ports is not None or self.incident:
            host, fine = divmod(self.fine_index, 2 * self.steps)
            time = host * self.host_dt + fine * self.dt
            self.fine_index += 1
        self.rk.step(time, self.dt)

    def _sample_native(self):
        index = self.sample_count
        t = index * self.host_dt
        if self.ports is not None:
            self.ports.sample(index, t)
        if self.ntff is not None:
            self.ntff.record(self.native_fields, t)
        if self.field_monitors is not None:
            self.field_monitors.sample(self.native_fields, index)
        self.sample_count += 1

    def _finish_native(self):
        # Finalise on the live device context, after the hard-source current
        # from stage zero of the final sample has been recorded.
        previous = self.geometry.native_output
        if previous is not None:
            previous.close()
        output = tempfile.SpooledTemporaryFile(max_size=8 * 1024**2)
        try:
            with h5py.File(output, "w") as h5:
                if self.ports is not None:
                    self.ports.write_hdf5(h5)
                if self.field_monitors is not None:
                    self.field_monitors.write(h5)
                if self.ntff is not None:
                    selections = ()
                    if self.study is not None and self.study.codebook is not None:
                        selections = [
                            s
                            for s in self.study.codebook.embedded_far_fields
                            if s.transform_id in self.ntff.transforms
                        ]
                    self.geometry.native_embedded = self.ntff.write(h5, selections)
                else:
                    self.geometry.native_embedded = {}
        except BaseException:
            output.close()
            raise
        self.geometry.native_output = output

    def magnetic(self):
        sampling = (
            self.ports is not None or self.ntff is not None or self.field_monitors is not None
        )
        if sampling:
            self._sample_native()
        self.read_e()
        self._half_step()
        self._outer_magnetic_half()
        for action in self.filter_readout:
            action()
        self.write_h()
        if sampling and self.sample_count == self.iterations:
            self._finish_native()
        for action in self.sample["H"]:
            action()

    def electric(self):
        self._outer_magnetic_half()
        self._half_step()
        self.write_e()
        for action in self.sample["E"]:
            action()
