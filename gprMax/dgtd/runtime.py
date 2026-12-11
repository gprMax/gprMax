"""Advance a DGTD subgrid and the tangential Yee edges that close its boundary."""

import json
import logging
import math
import tempfile
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import h5py

import gprMax.config as config
from gprMax.impedance_surfaces import surface_impedance_model_to_geometry_metadata

from .backends import CUDA
from .coupling import YeeCoupling
from .cuda_ab import CudaABStepper
from .cuda_graph import capture
from .lts import ABSchedule, ABStepper
from .operator import DGOperator, read_mesh
from .rk4 import RK_A, RK_B, RK_C

logger = logging.getLogger(__name__)

class DGGeometry:
    """Mesh and coupling operators shared by geometry-only and time-domain runs."""

    def __init__(self, grid):
        spec = grid.dgtd
        # A DG-only pole may require a shorter step than the exterior grid.
        # Keep its definition and auxiliary storage local to the DG region.
        region = grid.dgtd_region
        local = SimpleNamespace(
            materials=list(grid.materials),
            surface_impedance_models=grid.surface_impedance_models,
            dgtd_materials=True,
            dt=None,
        )
        for obj in region.bulk_children:
            obj.build(local)
        huygens = None
        if region.coupling == "huygens":
            from .huygens import HuygensCoupling

            huygens = HuygensCoupling(grid, region)
            spec = huygens.mesh_spec(spec)
        self.mesh = mesh = read_mesh(
            spec, grid.dl, materials=local.materials, export=config.sim_config.args.geometry_only
        )
        eps0 = config.sim_config.em_consts["e0"]
        from .virtual_guide import attach_virtual_guides

        attach_virtual_guides(mesh, spec, region.runtime_children)
        self.op = op = DGOperator(mesh, spec, local.materials, grid.surface_impedance_models, eps0, config.m0)
        self.huygens = huygens
        if huygens is None:
            self.link = link = YeeCoupling(op, grid, eps0)
        else:
            self.link = link = huygens
            huygens.prepare(op, grid, eps0, config.m0)
        self.ab = None
        if spec.time_integrator == "rk4":
            from .vector_port import physical_backing_step_limit

            limit = physical_backing_step_limit(op, region.runtime_children, op.dt_limit)
            rate = (
                max(1 / limit, link.decay / spec.courant)
                if huygens is None
                else 1 / min(limit, huygens.dt_limit)
            )
            self.steps = max(1, math.ceil(grid.dt * 0.5 * rate))
            self.dt = grid.dt / (2 * self.steps)
        else:
            self.ab = ABSchedule(
                op,
                grid.dt / 2,
                spec.courant / link.decay if link.decay else np.inf,
                spec.time_integrator == "lts-ab3",
            )
            self.steps, self.dt = self.ab.steps, self.ab.dt
        op.prepare_walls(self.dt, RK_C)
        from .mode_output import export_port_fields

        export_port_fields(region.runtime_children, op, grid.dt, config.get_model_config().output_file_path)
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
        materials = {str(s): mappings.get(str(s), str(s)) for s in mesh["tet_names"]}
        table = {m.ID: (m.er, m.se, m.mr, m.sm) for m in local.materials}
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
            "dt": self.dt,
            "courant": spec.courant,
            "time_integrator": spec.time_integrator,
            "yee_host": "main",
            "coupling": region.coupling,
            "match_yee": spec.match_yee,
            "mesh_mode": "imported"
            if spec.geometry and spec.geometry.suffix.lower() == ".msh"
            else "cad",
            "materials": json.dumps(materials),
            "constitutive_axes_xyz": json.dumps(op.bulk.material_metadata()),
            "boundaries": json.dumps(wall_ids),
            "impedance_sha256": json.dumps(wall_hashes),
        }
        if huygens is None:
            self.metadata.update(interface_flux="alternating", interface_time="symmetric")
        else:
            self.metadata.update(
                inner_bounds_m=[region.p1, region.p2],
                outer_bounds_m=huygens.outer,
                is_os_sep=region.is_os_sep,
                huygens_filter=True,
                absorber=region.absorber,
                local_absorber="graded_loss",
                pml_separation_m=huygens.clearance,
                pml_thickness_m=huygens.thickness,
            )
        self.native_output = None
        if spec.solid_cad is not None:
            self.metadata["cad_model"] = json.dumps(spec.solid_cad)
        if "mesh_sizing" in mesh:
            self.metadata["mesh_mode"] = "physics"
            self.metadata["mesh_sizing"] = str(mesh["mesh_sizing"])
        if self.ab is not None:
            self.metadata.update(
                fast_elements=int(np.count_nonzero(self.ab.strides == 1)),
                slow_elements=int(np.count_nonzero(self.ab.strides == 2)),
                yee_time_stride=2 if self.ab.edges_slow else 1,
            )
        logger.info(
            "DGTD %s: %d tetrahedra, P%d, %d substeps per Yee half step, dt=%g s",
            grid.name,
            op.k,
            spec.order,
            self.steps,
            self.dt,
        )
        if self.ab is not None:
            logger.info(
                "DGTD %s uses %s with %d elements at h, %d at 2h, and Yee edges at %dh",
                grid.name,
                spec.time_integrator,
                self.metadata["fast_elements"],
                self.metadata["slow_elements"],
                self.metadata["yee_time_stride"],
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
        if self.ab is not None:
            group.create_dataset("element_time_stride", data=self.ab.strides, compression="gzip")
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
        self.dynamic_wall = bool(op.history_size)
        edge_count = 0 if geometry.huygens is not None else len(link.edge_ids)
        size = op.size + edge_count
        if size > np.iinfo(np.int32).max:
            raise ValueError("DGTD state exceeds kernel index range")
        self.state = state = backend.zeros(size)
        residual, rhs = backend.zeros(size), backend.zeros(size)
        self.ports = self.ntff = None
        self.incident = []
        self.field_monitors = None
        self.time = 0.0
        region = grid.dgtd_region
        if region.runtime_children:
            from gprMax.user_objects import cmds_multiuse as multi, cmds_output as output
            from .native_ports import NativePorts
            from .native_ntff import NativeNTFF
            from .plane_wave import PLANE_WAVES, bind_plane_waves
            from .field_monitors import FieldMonitors

            accepted = (
                *PLANE_WAVES,
                multi.VoltageSource,
                multi.TransmissionLine,
                multi.EigenmodePort,
                multi.RationalNetwork,
                multi.NetworkTerminal,
                multi.NetworkExcitation,
                output.NetworkPort,
                multi.VirtualWaveguide,
                multi.EigenmodeExcitation,
                multi.EigenmodeBand,
                output.NTFFAntennaPorts,
                output.NTFFSurface,
                output.NTFFFrequencyTransform,
                output.NTFFFarField,
                output.NTFFFarFieldArray,
                output.EigenmodeFieldOutput,
                multi.Rx,
                multi.RxArray,
                output.Snapshot,
            )
            for child in region.runtime_children:
                if type(child) not in accepted:
                    raise ValueError(f"Unsupported object in coupled DGTD region: {type(child).__name__}")
            # Each solve gets its own modal boundary rows, including when a
            # geometry-fixed sweep reuses the unexcited operator and mesh.
            op = copy(op)
            op.wall, op.wall_coeff = op.wall.copy(), op.wall_coeff.copy()
            children = getattr(grid, "dgtd_case_children", region.runtime_children)
            self.ports = NativePorts(
                children,
                op,
                backend,
                state[: op.size],
                rhs[: op.size],
                grid.dt,
                grid.iterations,
                {w.ID: w for w in grid.waveforms},
                integration_dt=self.dt,
                network_models=getattr(grid, "rationalnetworkmodels", None),
            )
            absorber_nodes = self.ports.assert_outside_pml(op, link.absorber_nodes if geometry.huygens else ())
            other_sources = self.ports.has_port_source or any((
                grid.voltagesources, grid.hertziandipoles, grid.magneticdipoles, grid.transmissionlines,
                grid.magneticfrillsources, grid.networkexcitation_specs, grid.discreteplanewaves,
                grid.eigenmodesources, grid.eigenmodeexcitations,
            ))
            if not self.ports.all:
                self.ports = None
            elif geometry.ab is not None:
                raise ValueError("Coupled DGTD native ports require time_integrator='rk4'")
            self.incident = bind_plane_waves(
                children,
                op,
                backend,
                rhs[: op.size],
                {w.ID: w for w in grid.waveforms},
                self.dt,
                grid.iterations * grid.dt,
                ab=geometry.ab,
                pml_nodes=absorber_nodes,
            )
            self.ntff = NativeNTFF(op, children, grid.dt, grid.iterations, self.incident,
                                   pml_nodes=absorber_nodes, other_sources=other_sources,
                                   incident_floor_db=region.solver.rcs_incident_floor_db)
            if any(isinstance(o, (multi.Rx, multi.RxArray, output.Snapshot)) for o in children):
                directory = config.get_model_config().set_snapshots_dir() / region.id
                self.field_monitors = FieldMonitors(
                    op, backend, state[: op.size], children, grid.dt, grid.iterations, directory
                )
            if not self.ntff.active:
                self.ntff = None
            self.geometry = geometry
            self.study = config.sim_config.study if hasattr(grid, "dgtd_case_children") else None
            self.sample_count, self.host_dt, self.iterations = 0, grid.dt, grid.iterations
            self.native_fields = state[:op.size].reshape((op.k, op.n, 6))
        trace = backend.zeros(1 if geometry.huygens is not None else link.drive.shape[0])
        flux = None if isinstance(backend, CUDA) else backend.zeros(op.k * 4 * op.nf * 6)
        wall_storage = [backend.zeros(max(1, op.history_size)) for _ in range(2)]
        curl_op = op
        if geometry.huygens is not None:
            curl_op = copy(op)
            curl_op.medium = op.medium.copy()
            curl_op.medium[:, 2:4] += link.loss_rate[:, None]
        self.maxwell = backend.maxwell(curl_op, state, trace, flux, rhs, wall_storage)
        self.stage = backend.integrator(state, residual, rhs)
        self.bulk = op.bulk.bind(backend, op, state, rhs, geometry.ab) if op.bulk.blocks else None
        self.ab = self.rk_graph = self.startup_graph = None
        self.huygens = None
        if geometry.huygens is not None:
            from .huygens import HuygensTransfer

            self.huygens = HuygensTransfer(link, grid, backend, state, rhs)
            # With no time-dependent DG sources the same stage fractions and
            # midpoint return repeat on every host step. Bound the graph size.
            self.huygens_graph = None
            if isinstance(backend, CUDA) and not (self.ports or self.incident or self.bulk) and self.steps <= 32:
                self.huygens_graph = capture(backend, [self._advance_huygens], min_actions=1)
            return
        edges, edge_rhs = state[op.size :], rhs[op.size :]
        exterior_h = backend.zeros(len(link.h_ids))
        self.read_h = backend.fields(grid, "H", link.h_ids, exterior_h, store=False)
        # Split the exterior circulation equally around the subcycled DG/edge solve.
        impulse = backend.zeros(edge_count)
        self.external_curl = backend.matrix((grid.dt / 2) * link.curl, exterior_h, impulse)
        self.edge_kick = backend.add_edge_impulse(edges, impulse)
        self.write_e = backend.fields(grid, "E", link.edge_ids, edges, store=True)
        self.drive = backend.matrix(link.drive, edges, trace)
        self.return_current = backend.matrix(link.feedback, state, edge_rhs)
        if geometry.ab is not None:
            if isinstance(backend, CUDA) and not self.bulk:
                self.ab = CudaABStepper(
                    backend, op, link, geometry.ab, state, rhs, trace, wall_storage
                )
                self.startup_graph = capture(backend, [self._rk_tick], min_actions=1)
            else:
                if flux is None:
                    flux = backend.zeros(op.k * 4 * op.nf * 6)
                self.ab = ABStepper(
                    backend, op, link, geometry.ab, state, rhs, trace, flux, wall_storage
                )
                if self.bulk:
                    self.bulk.bind_ab(backend, self.ab, geometry.ab, rhs)
        elif isinstance(backend, CUDA) and self.ports is None and not self.incident:
            self.rk_batch = max(n for n in range(1, min(self.steps, 8) + 1) if self.steps % n == 0)
            self.rk_graph = capture(backend, [self._rk_tick] * self.rk_batch, min_actions=1)
        self.read_e = backend.fields(grid, "E", link.edge_ids, edges, store=False)
        self.sample = {}
        for field, (ids, matrix) in (("E", link.sample_e), ("H", link.sample_h)):
            samples = backend.zeros(len(ids))
            self.sample[field] = (
                backend.matrix(matrix, state[: op.size], samples),
                backend.fields(grid, field, ids, samples, store=True),
            )

    def validate_final_fields(self):
        # Scan on completion, with a bounded host buffer even on a large GPU mesh.
        for start in range(0, self.state.size, 1 << 20):
            block = self.state[start:start + (1 << 20)]
            if not np.isfinite(block.get() if hasattr(block, "gpudata") else block).all():
                raise FloatingPointError("Nonfinite field in coupled DGTD solution")

    def _half_step(self):
        if self.ab is not None:
            self.ab.half_step(self.startup_graph or self._rk_tick)
        else:
            remaining = self.steps
            if self.rk_graph is not None:
                repeats, remaining = divmod(remaining, self.rk_batch)
                for _ in range(repeats):
                    self.rk_graph()
            for _ in range(remaining):
                self._rk_tick()

    def _rk_tick(self, host_fraction=0.0):
        for i, (a, b) in enumerate(zip(RK_A, RK_B)):
            if self.huygens is None:
                self.drive()
            if self.ports is not None:
                self.ports.pre_stage(self.time + RK_C[i] * self.dt)
            self.maxwell(i)
            if self.huygens is None:
                self.return_current()
            else:
                self.huygens.add_stage(host_fraction + RK_C[i] / (2 * self.steps))
            if self.ports is not None:
                for absorb in self.ports.backing_stages:
                    absorb(a, b, self.dt)
            if self.bulk:
                self.bulk.stage(a, b, self.dt)
            for wave in self.incident:
                wave.stage(self.time + RK_C[i] * self.dt)
            if self.ports is not None:
                self.ports.stage(self.time + RK_C[i] * self.dt, a, b, self.dt)
            self.stage(a, b, self.dt)
        if self.dynamic_wall:
            self.maxwell(5)
        if self.ports is not None or self.incident:
            self.time += self.dt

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
                            s for s in self.study.codebook.embedded_far_fields if s.transform_id in self.ntff.transforms
                        ]
                    self.geometry.native_embedded = self.ntff.write(h5, selections)
                else:
                    self.geometry.native_embedded = {}
        except BaseException:
            output.close()
            raise
        self.geometry.native_output = output

    def magnetic(self):
        sampling = self.ports is not None or self.ntff is not None or self.field_monitors is not None
        if sampling:
            self._sample_native()
        if self.huygens is not None:
            self.huygens.magnetic()
            return
        if self.ab is not None:
            self.ab.restart()
        self.read_e()
        self.read_h()
        self.external_curl()
        self.edge_kick()
        self._half_step()
        if sampling and self.sample_count == self.iterations:
            self._finish_native()
        for action in self.sample["H"]:
            action()

    def _advance_huygens(self):
        for sub in range(2 * self.steps):
            if sub == self.steps:
                self.huygens.transfer(self.huygens.send["E"])
            self._rk_tick(sub / (2 * self.steps))

    def electric(self):
        if self.huygens is not None:
            self.huygens.electric()
            if self.huygens_graph is None:
                self._advance_huygens()
            else:
                self.huygens_graph()
            if (
                self.ports or self.ntff or self.field_monitors
            ) and self.sample_count == self.iterations:
                self._finish_native()
            return
        self._half_step()
        self.edge_kick()
        self.write_e()
        for action in self.sample["E"]:
            action()
