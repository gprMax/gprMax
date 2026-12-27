"""Advance a tetrahedral DGTD subgrid and its adjacent Yee magnetic samples."""

import logging
import math
import tempfile
from copy import copy
from functools import partial
from types import SimpleNamespace

import h5py
import numpy as np

import gprMax.config as config

from .backends import CUDA, field_precision
from .bulk import bind_yee_material
from .coupling import YeeCoupling
from .cuda_graph import capture
from .hp import bind_projection, configure, write_hp
from .hp_selection import needs_pilot
from .mesh_output import MeshOutput
from .operator import DGOperator, read_mesh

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
    for obj in region.step_materials(
        region.children, [m.ID for m in materials] + list(grid.surface_impedance_models)
    ):
        obj.build(local)
    from gprMax.user_objects.cmds_multiuse import MaterialDensity

    from .terrain import prepare_materials
    from .user_objects import mixing_types

    for obj in region.bulk_children:
        if not isinstance(obj, (*mixing_types(), MaterialDensity)):
            obj.build(local)
    if getattr(grid, "dgtd", None) is not None:
        prepare_materials(grid.dgtd, local, region.bulk_children, getattr(grid, "mixingmodels", ()))
    for obj in region.bulk_children:
        if isinstance(obj, MaterialDensity):
            obj.build(local)
    return local.materials


def _reprice_scan(op, children):
    """Coupled scans reuse the operator directly, bypassing hp.configure."""
    hp = getattr(op, "hp", None)
    if hp is None or hp.selection is None or not config.get_model_config().reuse_geometry():
        return
    from .hp_work import reprice

    hp.selection, hp.estimates = reprice(
        op,
        op.spec.hp_refinement,
        hp.orders,
        hp.selection,
        hp.estimates,
        fast=hp.fast,
        objects=children,
        pml=None,
    )


class DGGeometry:
    """Mesh and coupling operators shared by geometry-only and time-domain runs."""

    @classmethod
    def prepare(cls, grid):
        """Select the production mesh before exporting modes or binding a backend."""
        from .mode_output import export_port_fields

        region = grid.dgtd_region
        if hasattr(grid, "dgtd_pilot_targets"):
            return cls(grid, targets=grid.dgtd_pilot_targets)
        geometry = cls(grid)
        if needs_pilot(region.solver) and not config.sim_config.geometry_only:
            from .refinement import pilot_settings, refine, subgrid_pilot

            sizing = grid.dgtd.mesh_sizing
            policy, mesh, solver = pilot_settings(region, sizing.max_frequency if sizing else None)
            template = grid.dgtd_pilot_template
            del grid.dgtd_pilot_template
            geometry = refine(
                policy,
                grid.dgtd,
                geometry,
                lambda targets: subgrid_pilot(policy, mesh, solver, targets, template),
                lambda targets, pilot=None: cls(grid, targets=targets, pilot=pilot),
            )
        export_port_fields(
            region.runtime_children,
            geometry.op,
            grid.dt,
            config.get_model_config().output_file_path,
            preview=(grid.iterations, {w.ID: w for w in grid.waveforms}, region.id)
            if config.sim_config.geometry_only else None,
        )
        return geometry

    def __init__(self, grid, *, targets=None, pilot=None):
        spec = grid.dgtd
        region = grid.dgtd_region
        materials = _local_materials(grid, region)
        self.mesh = mesh = read_mesh(
            spec,
            grid.dl,
            materials=materials,
            export=config.sim_config.args.geometry_only,
            targets=targets,
        )
        eps0 = config.sim_config.em_consts["e0"]
        from .virtual_guide import attach_virtual_guides

        attach_virtual_guides(mesh, spec, region.runtime_children)
        self.op = op = DGOperator(
            mesh, spec, materials, grid.surface_impedance_models, eps0, config.m0
        )
        op.mesh = mesh
        self.integrator = spec.time_integrator
        # Preserve impedance indices for the aperture solver and the wall
        # midpoint maps. Interior faces and ideal walls use centered traces.
        op.wall[:, :, 0][(op.plus[:, :, 0] >= -2) & (op.wall[:, :, 0] == 0)] = -1
        configure(op, region.runtime_children, pilot=pilot)
        self.mesh_output = MeshOutput(
            region.id, mesh, spec, op, materials, grid.surface_impedance_models
        )
        self._mesh_metadata = self.mesh_output.metadata.copy()
        self.bind_interface(grid)

    def bind_interface(self, grid):
        """Build the coupling and its clock on the existing tetrahedral mesh."""
        from .lts import backing_jump_limit, verlet_strides
        from .pml_profiles import Profiles
        from .vector_port import backing_profile

        spec, region, op = grid.dgtd, grid.dgtd_region, self.op
        eps0 = config.sim_config.em_consts["e0"]
        self.link = YeeCoupling(op, grid, eps0)
        if self.link.requested_profile in ("auto", "auto-scan"):
            logger.info(
                "DGTD automatic interface matching selected %s (%s)",
                self.link.profile,
                self.link.selection_reason,
            )
        edge_omega = self.link.prepare_exchange(op, grid.dt)
        # Reserve room for the DG volume curl as well as the shared edges.
        # All subgrid integrators advance the edge subsystem on the fine clock.
        edge_dt_limit = spec.courant / edge_omega
        op.pml_profiles = Profiles(region.runtime_children)
        peak, fast = backing_profile(
            op, region.runtime_children, protect_apertures=op.hp is not None
        )
        limit = min(op.dt_limit, edge_dt_limit, backing_jump_limit(op, fast))
        if peak.any():
            limit = min(limit, 1 / peak.max())
        self.steps = max(1, math.ceil(grid.dt / (2 * limit)))
        self.dt = grid.dt / (2 * self.steps)
        self.strides = None
        if self.integrator == "lts-verlet":
            # Finish whole nested blocks before each exterior Yee impulse.
            # Test the first split before rounding for deeper levels, so
            # unused levels do not force extra fine steps.
            max_stride = 1 << (spec.lts_levels - 1)
            even_steps = self.steps + self.steps % 2
            self.strides = verlet_strides(
                op,
                grid.dt / (2 * even_steps),
                fast=fast,
                objects=region.runtime_children,
                max_stride=max_stride,
            )
            if op.hp is not None:
                self.strides[op.hp.fast] = 1
            span = int(self.strides.max())
            self.steps = ((self.steps + span - 1) // span) * span
            self.dt = grid.dt / (2 * self.steps)
        self.metadata = self.mesh_output.metadata = self._mesh_metadata.copy()
        self.metadata.update(
            {
                "substeps_per_half_step": self.steps,
                "edge_dt_limit": edge_dt_limit,
                "dt": self.dt,
                "integration_dt": self.dt,
                "yee_host": "main",
                **self.link.material_metadata(),
                "yee_electric_poles": len(self.link.electric_poles),
                "coupling": "dgtd_subgrid",
                "interface_flux": "alternating",
                "interface_time": "symmetric",
                "interior_flux": "centered",
                "yee_trace": self.link.trace_type,
                "yee_exchange": "dgtd_subgrid",
                "exchange_filter_s2": self.link.filter_weight,
                "interface_matching": self.link.profile,
                "interface_matching_requested": self.link.requested_profile,
                "interface_matching_version": self.link.matching.version,
                "interface_matching_rows": self.link.halo,
                "phase_correction": self.link.matching.phase_correction,
                "interface_matching_reason": self.link.selection_reason,
                "interface_bound_s2_inv": edge_omega**2,
                "host_dt": grid.dt,
                "magnetic_space": "nodal",
                "match_yee": spec.match_yee,
            }
        )
        storage = self.link.storage
        if storage is not None:
            self.metadata.update(
                interface_corrected_e=int(np.count_nonzero(storage.e.mass != storage.e.fraction)),
                interface_corrected_h=int(np.count_nonzero(storage.h.mass != storage.h.fraction)),
            )
        self.native_output = None
        self._base_strides = self.strides
        logger.info(
            "DGTD %s: %d tetrahedra, P%d, %d substeps per Yee half step, dt=%g s",
            grid.name,
            op.k,
            spec.order,
            self.steps,
            self.dt,
        )

    def prepare_shot(self, grid):
        """Place native drives and probes even when the mesh and coupling are reused."""
        from gprMax.user_objects.cmds_singleuse import RxSteps, SrcSteps

        from .point_sources import point_sources, stepped_objects

        children = getattr(grid, "dgtd_case_children", grid.dgtd_region.runtime_children)
        if children and (np.any(grid.srcsteps) or np.any(grid.rxsteps)):
            # Follow the snapped host displacement. Leave the input declarations
            # untouched so a skipped shot or a repeated scene uses the same origin.
            controls = [SrcSteps(grid.srcsteps * grid.dl), RxSteps(grid.rxsteps * grid.dl)]
            children = stepped_objects(
                [*children, *controls], None, config.get_model_config().model_num
            )
        _reprice_scan(self.op, children)
        self.children = children
        self.dipoles = point_sources(
            self.op, children, {w.ID: w for w in grid.waveforms}, self.dt, verlet=True
        )
        if self._base_strides is not None:
            self.strides = self._base_strides
            if self.dipoles:
                # Both shears of a point load must execute on the fine tier.
                # Start from the mesh schedule each shot, never the last source position.
                self.strides = self._base_strides.copy()
                for source in self.dipoles:
                    self.strides[source.elements] = 1
            self.metadata["slow_tetrahedra"] = int(np.count_nonzero(self.strides > 1))
            logger.info(
                "DGTD subgrid LTS: %d of %d electric elements use a step above h",
                self.metadata["slow_tetrahedra"],
                self.op.k,
            )

    def write_hdf5(self, group, backend):
        self.mesh_output.write(group)
        write_hp(group, self.op)
        group.attrs["backend"] = backend
        group.attrs["field_precision"] = field_precision(backend)
        if self.link.storage is not None:
            self.link.storage.write(group)
        if self.strides is not None:
            group.create_dataset("element_time_stride", data=self.strides, compression="gzip")
        for index, source in enumerate(self.dipoles, 1):
            source.write(group, index)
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
        self.absorption = ()
        self.incident = []
        dipoles = []
        self.pilot = getattr(grid, "dgtd_pilot", None)
        self.cuda = backend if isinstance(backend, CUDA) else None
        self.field_monitors = self.pilot.bind(backend) if self.pilot is not None else None
        self.host_dt = grid.dt
        self.line_e = self.line_h = ()
        if link.matching.phase_correction == "aperture":
            self.line_e = link.storage.e.bind_lines(grid, link, backend, magnetic=False)
            self.line_h = link.storage.h.bind_lines(grid, link, backend, magnetic=True)
        region = grid.dgtd_region
        if self.pilot is not None or region.runtime_children:
            self.sample_count, self.iterations = 0, grid.iterations
            self.native_fields = volume.reshape((op.k, op.n, 6))
        if region.runtime_children:
            from gprMax.user_objects import cmds_multiuse as multi
            from gprMax.user_objects import cmds_output as output

            from .absorption import bind_absorption
            from .field_monitors import FieldMonitors
            from .native_ntff import NativeNTFF
            from .native_ports import NativePorts
            from .plane_wave import bind_plane_waves

            children = geometry.children
            self.modal_region_id = region.id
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
                verlet=True,
            )
            absorber_nodes = self.ports.assert_outside_pml(op, ())
            for source in geometry.dipoles:
                source.check_pml(op, absorber_nodes)
                dipoles.append(source.bind(backend, rhs[: op.size]))
            other_sources = (
                self.ports.has_port_source
                or bool(dipoles)
                or any(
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
            if self.pilot is None:
                self.absorption = bind_absorption(
                    op, children, grid, self.incident, self.dt, pml_nodes=absorber_nodes, host=grid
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
                nthreads=getattr(backend, "threads", 1),
            )
            if any(isinstance(o, (multi.Rx, multi.RxArray, output.Snapshot)) for o in children):
                directory = config.get_model_config().set_snapshots_dir() / region.id
                self.field_monitors = FieldMonitors(
                    op,
                    backend,
                    volume,
                    children,
                    grid.dt,
                    grid.iterations,
                    directory,
                    pml_nodes=absorber_nodes,
                )
            if not self.ntff.active:
                self.ntff = None
            self.geometry = geometry
            self.study = config.sim_config.study if hasattr(grid, "dgtd_case_children") else None

        trace = backend.zeros(link.drive.shape[0])
        # The split curl owns three-component scratch. A backing also needs
        # same-field upwind penalties, so share full flux scratch across tiers.
        has_backing = self.ports and len(self.ports.backing_nodes)
        split_curl = None if has_backing else getattr(backend, "verlet_curl", None)
        flux = None if split_curl or isinstance(backend, CUDA) else backend.zeros(op.k * 4 * op.nf * 6)
        self.histories = []
        self.walls = []
        self.backing = None
        layers = [p.pml for p in self.ports.modal] if self.ports else []
        if layers or len(op.wall_coeff) > 1:
            # Keep the original modal aperture and wall laws intact when a
            # study reuses this geometry. The explicit curl sees a centered
            # PEC base at impedance walls. Their voltage is solved separately.
            op = copy(op)
            op.wall = op.wall.copy()
            op.wall[op.wall[:, :, 0] > 0] = (-2, 0, 0)
            op.dynamic_laws, op.history_size, op.wall_coeff = {}, 0, np.zeros(1)
        if has_backing:
            from .native_pml import VerletBacking

            self.backing = VerletBacking(
                backend, op, layers, volume, rhs[: op.size], flux, trace, self.dt
            )
            self.histories.extend(layer.q for layer in layers if len(layer.node_ids))
        if len(geometry.op.wall_coeff) > 1:
            from .verlet_walls import bind_walls

            self.walls = bind_walls(
                backend, geometry.op, volume, rhs[: op.size], self.dt / 2, self.backing, layers
            )
            self.histories.extend(w.history for w in self.walls if w.history is not None)
        span = int(geometry.strides.max()) if geometry.integrator == "lts-verlet" else 1
        nested = span > 1
        # Hard terminals need the unconstrained rate even on a nested clock.
        if (not nested and not split_curl) or (self.ports and self.ports.needs_rate):
            self.maxwell = backend.maxwell(op, state, trace, flux, rhs)
        if not nested or (self.ports and self.ports.needs_rate):
            self.project_rhs = bind_projection(backend, op, rhs[: op.size], 6)
        if not nested and split_curl:
            curl = split_curl(op, volume, trace, rhs[: op.size], None)
            elements = np.arange(op.k, dtype=np.int32)
            faraday, ampere = curl.bind(elements, elements, 1)
        elif not nested:
            faraday = ampere = [self.maxwell]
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
        ampere_curl = backend.matrix(link.curl, self.boundary_h, edge_rhs, bias=edge_rhs)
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
                ampere_curl,
                backend.matrix(
                    alpha * link.faraday_shared, edge_rhs, published_h, bias=self.boundary_h
                ),
            )
        self.write_h = backend.fields(grid, "H", link.h_ids, published_h, store=True)
        self.sources = None
        self.terminals = None
        if self.ports and (self.ports.lumped or self.ports.networks):
            from .verlet import VerletTerminals

            self.terminals = VerletTerminals(self.ports, self.dt, 2 * self.steps)
            self.histories.extend(p.x for p in self.ports.networks)
        if (self.ports and self.ports.modal) or self.incident or dipoles:
            from .verlet import VerletSources

            self.sources = VerletSources(self.ports, self.incident, self, dipoles)
        self.instantaneous_drives = [*self.incident, *dipoles]
        # Only the fine clock advances time for the owned Yee samples.
        # Keep the slow exchange impulses and their adjoint readout loss-free.
        self.fast_ampere, edge_history = bind_yee_material(
            backend,
            ampere_curl,
            edges,
            edge_rhs,
            link.electric_loss,
            self.dt,
            poles=link.electric_poles,
        )
        if edge_history is not None:
            self.histories.append(edge_history)
        faraday_kick = backend.matrix((self.dt / 2) * link.faraday_shared, edges, impulse)
        self.fast_faraday, _ = bind_yee_material(
            backend,
            faraday_kick,
            self.boundary_h,
            impulse,
            link.magnetic_loss,
            self.dt / 2,
            impulse=True,
        )
        if nested:
            from .lts import nested_verlet

            # CUDA kernels below retain pointers into slices of this allocation.
            self.rhs = rhs
            self.edge_update = partial(backend.verlet_stage(edges, edge_rhs, 0), 0, self.dt)
            self.verlet = nested_verlet(
                backend,
                op,
                geometry.strides,
                volume,
                rhs[: op.size],
                trace,
                flux,
                self.dt,
                self,
            )
        else:
            shear = backend.verlet_stage(state, rhs, op.size)
            electric, magnetic, histories = op.bulk.bind_verlet(
                backend,
                op,
                volume,
                rhs[: op.size],
                self.dt,
                backing=self.backing,
                terminals=self.terminals,
            )
            self.histories.extend(histories)
            if self.project_rhs:
                # Include imposed currents in the restricted curl, then solve
                # the element-local material systems in that same space.
                magnetic.insert(0, self.project_rhs)
                electric.insert(0, self.project_rhs)
            if self.sources:
                magnetic.insert(0, self.sources.magnetic)
                electric.insert(0, self.sources.electric)
            if self.terminals:
                electric.append(self.terminals.step)
            magnetic.extend(wall.apply for wall in self.walls)
            rate = [self.drive, *faraday, *magnetic, self.fast_faraday]
            kick = [partial(shear, 1, self.dt / 2), self.kick_h]
            center = [
                *ampere,
                self.return_current,
                self.fast_ampere,
                *electric,
                partial(shear, 0, self.dt),
            ]
            self.verlet = rate, kick, center
        if self.terminals:
            self.terminals.bind(backend, volume, rhs[: op.size])
        self.reuse_magnetic_rate = (
            self.sources is None
            and not self.walls
            and not np.any(link.magnetic_loss)
            and not np.any(op.medium[:, 3])
        )

        count = self.steps // span
        # Bound CUDA graph size on meshes with very small elements.
        self.graph = None
        self.ticks_per_half = count
        # Point currents have a fixed sparse lift per shear. Mixed terminal
        # and sheet excitations keep their normal per-stage dispatch.
        point_drives = self.sources if dipoles and not (self.ports or self.incident) else None
        if isinstance(backend, CUDA) and (self.sources is None or point_drives):
            batch = max(n for n in range(1, min(count, 8) + 1) if count % n == 0)
            self.repeats = count // batch
            if not self.ports and not point_drives:
                self.graph = capture(backend, [partial(self._advance, batch)], min_actions=1)
            elif point_drives or (self.terminals and not self.ports.hard):
                from .cuda_graph import driven

                driver = point_drives or self.terminals
                ticks = batch * span
                try:
                    self.graph = driven(
                        backend,
                        partial(self._advance, batch),
                        lambda i: driver.replay_drives(i * ticks, ticks),
                        2 * self.repeats * self.iterations,
                    )
                finally:
                    driver.index = 0
                    if self.terminals:
                        self.terminals.time = 0.0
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
        if getattr(self, "cuda", None) is not None:
            from .cuda_observations import finite

            if self.graph is not None:
                self.graph.close()
            if not finite(self.cuda, [self.state, self.boundary_h, *self.histories]):
                raise FloatingPointError("Nonfinite field in coupled DGTD solution")
            return
        # Scan on completion, with a bounded host buffer even on a large GPU mesh.
        for field in (self.state, self.boundary_h, *self.histories):
            if field is None:
                continue
            for start in range(0, field.size, 1 << 20):
                block = field[start : start + (1 << 20)]
                if not np.isfinite(block.get() if hasattr(block, "gpudata") else block).all():
                    raise FloatingPointError("Nonfinite field in coupled DGTD solution")

    def _half_step(self):
        if self.graph is None:
            self._advance(self.ticks_per_half)
        else:
            for _ in range(self.repeats):
                self.graph()
            if self.terminals:
                self.terminals.index += self.steps
                self.terminals.time = self.terminals.clock(self.terminals.index)
            if self.sources:
                self.sources.index += 2 * self.steps

    def _advance(self, count):
        # Consecutive magnetic half kicks see identical E. Without magnetic
        # loss their rates are identical too. Apply both increments in the
        # original order, reusing the DG curl and the shared-edge impulse.
        rate, kick, center = self.verlet
        for action in rate:
            action()
        for i in range(count):
            if i and not self.reuse_magnetic_rate:
                for action in rate:
                    action()
            for action in kick:
                action()
            for action in center:
                action()
            for action in rate:
                action()
            for action in kick:
                action()

    def _outer_magnetic_half(self):
        self.read_outer_e()
        self.slow_faraday()
        for action in self.filter_kick:
            action()
        self.kick_h()

    def _sample_native(self):
        index = self.sample_count
        t = index * self.host_dt
        if self.ports is not None:
            self.ports.sample(index, t)
            if self.terminals and self.ports.needs_rate:
                self.drive()
                self.maxwell()
                if self.project_rhs:
                    self.project_rhs()
                self.terminals.sample(t, self.instantaneous_drives)
        if self.ntff is not None:
            self.ntff.record(self.native_fields, t)
        if self.field_monitors is not None:
            self.field_monitors.sample(self.native_fields, index)
        for request in self.absorption:
            request.sample(self.native_fields, index)
        self.sample_count += 1

    def _finish_native(self):
        # Finalise on the live device context after recording all port currents.
        previous = self.geometry.native_output
        if previous is not None:
            previous.close()
        output = tempfile.SpooledTemporaryFile(max_size=8 * 1024**2)
        try:
            with h5py.File(output, "w") as h5:
                if self.ports is not None:
                    prefix = config.get_model_config().output_file_path
                    self.ports.write_hdf5(
                        h5, output_prefix=prefix.with_name(f"{prefix.name}_{self.modal_region_id}")
                    )
                for request in self.absorption:
                    request.write(h5, self.sample_count)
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
        for action in self.line_h:
            action()
        sampling = (
            self.ports is not None or self.ntff is not None or self.field_monitors is not None
            or self.absorption
        )
        self.read_e()
        if sampling:
            self._sample_native()
        self._half_step()
        self._outer_magnetic_half()
        for action in self.filter_readout:
            action()
        self.write_h()
        if sampling and self.pilot is None and self.sample_count == self.iterations:
            self._finish_native()
        for action in self.sample["H"]:
            action()

    def electric(self):
        # Use the published midpoint H before either slow impulse is advanced.
        for action in self.line_e:
            action()
        self._outer_magnetic_half()
        self._half_step()
        # Replace provisional host E before the second dispersive Yee pass.
        # Host histories at these slots never drive the shared-edge update.
        self.write_e()
        for action in self.sample["E"]:
            action()
