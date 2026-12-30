"""Verlet subcycling for planar DGTD subgrids embedded in a Yee host."""

import json
import math
import tempfile
from functools import partial

import h5py
import numpy as np
from scipy.sparse import bmat, diags

import gprMax.config as config

from .backends import CUDA, OpenMP, field_precision
from .bulk import _bind_midpoint, _midpoint_coefficients, pole_matrices, yee_material_blocks
from .coupling2d import YeeCoupling2D
from .hp import bind_projection, configure, write_hp
from .hp_coupled import protected_planar
from .lts import dyadic_strides
from .mesh2d import read_mesh_2d, write_mesh_2d, write_preview_2d
from .operator2d import DGOperator2D
from .runtime import _local_materials, _reprice_scan


def _clock(op, host_dt, edge_limit):
    """Fit complete dyadic blocks into each half of a host time step."""
    limit = min(op.dt_limit, edge_limit)
    steps = max(1, math.ceil(host_dt / (2 * limit)))
    strides = None
    if op.spec.time_integrator == "lts-verlet":
        even = steps + steps % 2
        strides = dyadic_strides(op.dt_limits, host_dt / (2 * even), 1 << (op.spec.lts_levels - 1))
        # Split only E columns. Put every contributor to a damped H row
        # on the fine tier, so that row's loss is advanced exactly once.
        damped = op.gamma[:, len(op.mode.active_electric) :].any(axis=1)
        damped |= op.pml_nodes.any(axis=1)
        for sample in op.wall_samples:
            damped[sample.cells] = True
        strides[damped] = 1
        neighbors = op.plus[damped]
        strides[neighbors[neighbors >= 0]] = 1
        if np.all(strides > 1):
            strides.fill(1)
        span = int(strides.max())
        steps = ((steps + span - 1) // span) * span
    return steps, host_dt / (2 * steps), strides


class DGGeometry2D:
    """Numerical geometry, including the four side traces and host clock."""

    def export_modes(self, grid):
        """Resolve mode previews after meshing each planar DGTD subgrid."""
        region = grid.dgtd_region
        if config.sim_config.geometry_only and region.runtime_children:
            from .ports2d import Ports2D

            ports = Ports2D(
                self.op,
                region.runtime_children,
                {w.ID: w for w in grid.waveforms},
                grid.dt,
                grid.iterations,
                fields_only=True,
            )
            ports.export(config.get_model_config().output_file_path, region_id=region.id)

    def __init__(self, grid, *, targets=None, pilot=None):
        spec, region = grid.dgtd, grid.dgtd_region
        materials = _local_materials(grid, region)
        self.mesh = read_mesh_2d(
            spec,
            dl=grid.dl,
            materials=materials,
            targets=targets,
            wall_models=grid.surface_impedance_models,
        )
        self.op = DGOperator2D(
            self.mesh,
            spec,
            materials,
            grid.surface_impedance_models,
            config.sim_config.em_consts["e0"],
            config.m0,
        )
        children = region.runtime_children
        if self.op.virtual_guides:
            from .evolution2d import pml_profile

            _, self.op.guide_rates = pml_profile(
                self.op, children, np.zeros((2, 3)), virtual_only=True
            )
        if spec.hp_refinement is not None:
            configure(
                self.op,
                children,
                pml_elements=np.flatnonzero(self.op.pml_nodes.any(axis=1)),
                protected=protected_planar(self.op, children),
                pilot=pilot,
            )
        self.integrator = spec.time_integrator
        self.refinement = self.native_output = None
        self.native_embedded = {}
        self.bind_interface(grid)

    @property
    def mesh_output(self):
        return self

    def write_preview(self, path, *, yee_grid=None):
        write_preview_2d(path, self.mesh, self.op.spec, yee_grid=yee_grid, op=self.op, dt=self.dt)

    def bind_interface(self, grid):
        op, spec = self.op, self.op.spec
        self.link = link = YeeCoupling2D(op, grid)
        edge_limit = spec.courant / link.omega
        self.steps, self.dt, self.strides = _clock(op, grid.dt, edge_limit)
        if self.strides is not None:
            from .hp2d import pin_terminal_clocks

            pin_terminal_clocks(op, grid.dgtd_region.runtime_children, self.strides)
        self._base_strides = self.strides
        self.metadata = dict(
            id=grid.dgtd_region.id,
            time_integrator=self.integrator,
            host_dt=grid.dt,
            dt=self.dt,
            integration_dt=self.dt,
            substeps_per_half_step=self.steps,
            lts_levels=spec.lts_levels if self.strides is not None else 1,
            nodes_per_element=op.n,
            courant=spec.courant,
            edge_dt_limit=edge_limit,
            element_dt_limit=op.dt_limit,
            yee_host="main",
            coupling="dgtd_subgrid",
            yee_exchange="dgtd_subgrid",
            yee_trace="linear" if op.tm else "constant",
            **link.material_metadata(),
            yee_electric_poles=len(link.electric_poles),
            interface_flux="alternating",
            interface_time="symmetric",
            interior_flux="centered",
            exchange_filter_s2=link.filter_weight,
            interface_bound_s2_inv=link.omega**2,
            interface_matching=link.profile,
            interface_matching_requested=link.requested_profile,
            interface_matching_reason=link.selection_reason,
            interface_matching_rows=link.halo,
            interface_matching_version=link.matching.version,
            phase_correction=link.matching.phase_correction,
            magnetic_space="nodal",
            match_yee=spec.match_yee,
            constitutive_axes_xyz=json.dumps(op.bulk.material_metadata()),
        )

    def prepare_shot(self, grid):
        """Locate line loads after scan offsets and pin every triangle sharing a source."""
        from gprMax.user_objects.cmds_singleuse import RxSteps, SrcSteps

        from .monitors2d import LineSources, stepped_objects

        children = getattr(grid, "dgtd_case_children", None)
        if children is None:
            children = grid.dgtd_region.runtime_children
        if children and (np.any(grid.srcsteps) or np.any(grid.rxsteps)):
            # Use the actual host displacement after snapping to the Yee grid.
            controls = [SrcSteps(grid.srcsteps * grid.dl), RxSteps(grid.rxsteps * grid.dl)]
            children = stepped_objects(
                [*children, *controls], self.op.mode, config.get_model_config().model_num
            )
        _reprice_scan(self.op, children)
        self.children = children
        self.lines = LineSources(self.op, children, {w.ID: w for w in grid.waveforms}, self.dt)
        if self._base_strides is not None:
            self.strides = self._base_strides
            if self.lines.loads:
                self.strides = self._base_strides.copy()
                self.lines.assign_fast_elements(self.strides)
            self.metadata["slow_triangles"] = np.count_nonzero(self.strides > 1)

    def write_hdf5(self, group, backend):
        write_mesh_2d(group, self.mesh, self.op.wall_models)
        write_hp(group, self.op)
        group.attrs.update(self.metadata)
        group.attrs.update(backend=backend, field_precision=field_precision(backend))
        if backend == "Metal+OpenMP":
            group.attrs["operator_arithmetic"] = "software binary64 + CPU FP64"
        if self.link.storage is not None:
            self.link.storage.write(group)
            group["yee_storage"].attrs["trace_weight"] = self.link.matching.weight
        if self.strides is not None:
            group.create_dataset("element_time_stride", data=self.strides, compression="gzip")
        if self.refinement is not None:
            from .refinement import write_report

            write_report(group, self.refinement)
        if self.native_output is not None:
            self.native_output.seek(0)
            with h5py.File(self.native_output, "r") as results:
                group.attrs.update(results.attrs)
                for key in results:
                    results.copy(key, group)


def _material_blocks(op, link):
    """Return rows sharing one local dissipative law, including Yee unknowns."""
    empty = np.empty((0, 6))
    for group, axes in enumerate(op.bulk.axes):
        cells = np.flatnonzero(op.bulk.groups == group)
        if not cells.size:
            continue
        for component, name in enumerate(op.components):
            gamma = op.gamma[cells[0], component]
            poles = pole_matrices(axes["xyz".index(name[1])]) if name[0] == "E" else empty
            if gamma or len(poles):
                nodes = cells[:, None] * op.n + np.arange(op.n)
                yield 3 * nodes.ravel() + component, gamma, poles
    if op.virtual_guides:
        yield from _guide_blocks(op)
    start = op.size
    stop = start + len(link.edge_ids)
    yield from yee_material_blocks(start, stop, link.electric_loss, link.electric_poles)
    yield from yee_material_blocks(stop, stop + len(link.h_ids), link.magnetic_loss, empty)


def _guide_blocks(op):
    """One-axis UPML in a lossless guide using the existing midpoint ADE.

    A stretch 1+d/s adds conductivity d to both tangential components.
    The normal constitutive factor s/(s+d) has a single pole of strength -d.
    """
    for guide in op.virtual_guides.values():
        cells = guide.elements
        axis = guide.axis
        rates = op.guide_rates[cells, :, axis]
        if np.any(op.gamma[cells]) or any(
            getattr(law, "poles", 0)
            for group in np.unique(op.bulk.groups[cells])
            for law in op.bulk.axes[group]
        ):
            raise ValueError("A coupled 2D matched port requires lossless nondispersive fill")
        # Quantize roundoff differences of equal axial levels before grouping.
        peak = rates.max()
        if peak <= 0:
            raise ValueError("A 2D matched port needs a nonzero absorbing layer")
        levels = np.round(rates / peak, 12)
        for value in np.unique(levels[levels > 0]):
            d = value * peak
            element, node = np.where(levels == value)
            base = 3 * (cells[element] * op.n + node)
            normal, tangent = op.vector[axis], op.vector[1 - axis]
            yield base + normal, 0.0, np.array([[-d, -d, 0, 0, 0, 0]])
            yield np.r_[base + tangent, base + op.scalar], d, np.empty((0, 6))


def _coupled_rate(op, link):
    """Assemble the conservative curl on [DG, shared E, adjacent H]."""
    inverse = np.repeat(op.inverse_mass, op.n, axis=0).ravel()
    return bmat(
        [
            [diags(inverse) @ op.curl, link.magnetic_lift, None],
            [link.feedback, None, link.curl],
            [None, link.faraday_shared, None],
        ],
        format="csr",
    )


class DGTDRuntime2D:
    """Advance a DGTD subgrid symmetrically around the host Ampere update.

    Each Verlet tier owns electric rows and their paired Faraday columns.
    Magnetic fields may receive contributions from multiple tiers. The
    shared E and adjacent H always use the fine clock, independent of the
    order or local step of their neighboring DG cells.
    """

    def __init__(self, grid, updates):
        from gprMax.updates.cuda_updates import CUDAUpdates
        from gprMax.updates.metal_updates import MetalUpdates
        from gprMax.updates.opencl_updates import OpenCLUpdates

        self.submit = None
        if isinstance(updates, MetalUpdates):
            from .metal import Metal

            backend = Metal(
                grid.dgtd_geometry.op, updates.dev, updates.cmdqueue, grid.storage, updates.opts
            )
            self.submit = backend.submit
        elif isinstance(updates, CUDAUpdates):
            backend = CUDA(updates)
        elif isinstance(updates, OpenCLUpdates):
            raise ValueError("2D DGTD subgrids require CPU, CUDA or Metal")
        elif config.sim_config.general.get("metal_fp64"):
            from .metal_coupled64 import CoupledMetal

            backend = CoupledMetal.for_grid(grid)
        else:
            backend = OpenMP(config.get_model_config().ompthreads)
        self.device = not isinstance(backend, OpenMP)
        self.backend = backend
        grid.dgtd_backend = getattr(backend, "output_name", type(backend).__name__)
        self.geometry = geometry = grid.dgtd_geometry
        op, link = geometry.op, geometry.link
        self.host_dt, self.iterations = grid.dt, grid.iterations
        self.steps, self.dt = geometry.steps, geometry.dt
        self.iteration = self.tick = 0
        self.pilot = getattr(grid, "dgtd_pilot", None)
        self.histories = []
        self.monitors = self.sources = self.absorption = ()
        self.terminals = None
        self._bind_native(grid)

        count = op.size + len(link.edge_ids) + len(link.h_ids)
        if count > np.iinfo(np.int32).max:
            raise ValueError("DGTD state exceeds kernel index range")
        self.state = state = backend.zeros(count)
        self.rhs = backend.zeros(count)
        self.volume = state[: op.size]
        if self.terminals:
            self.terminals.bind(backend, self.state, self.rhs, self.dt)
        self.full_sample = True
        if self.device and self.pilot is not None:
            self.full_sample = not self.pilot.bind_device(self.volume, backend)
        elif self.device and self.monitors:
            probes, ports, waves = self.monitors
            probes.bind_device(backend, self.volume)
            self.full_sample = not (
                ports.bind_device(self.volume) and waves.bind_device(self.volume)
            )
        end = op.size + len(link.edge_ids)
        edges, boundary_h = state[op.size : end], state[end:]
        self.read_e = backend.fields(grid, "E", link.edge_ids, edges, store=False)
        self.write_e = backend.fields(grid, "E", link.edge_ids, edges, store=True)
        backend.fields(grid, "H", link.h_ids, boundary_h, store=False)()
        self._bind_exchange(grid, backend, boundary_h)
        self.sample_e = self._bind_samples(grid, backend, "E", link.sample_e)
        self.sample_h = self._bind_samples(grid, backend, "H", link.sample_h)
        self._bind_verlet(backend)
        self.graph = None
        self.repeats = self.steps // self.span
        if not self.sources and not self.terminals and (
            isinstance(backend, CUDA) or getattr(backend, "indirect", False)
        ):
            # Complete blocks have identical immutable kernel arguments.
            # Bound graph size when the DG mesh sets a very short clock.
            batch = max(i for i in range(1, min(8, self.repeats) + 1) if self.repeats % i == 0)
            if isinstance(backend, CUDA):
                from .cuda_graph import capture

                self.graph = capture(
                    backend, [partial(self._block, self.span)] * batch, min_actions=1
                )
            else:
                self.graph = backend.capture(self._blocks, batch)
            self.tick = 0
            if self.graph:
                self.repeats //= batch
        if self.submit:
            self.submit()

    def _bind_native(self, grid):
        children = self.geometry.children
        if not children:
            return
        from gprMax.user_objects.cmds_output import Snapshot

        from .monitors2d import FieldMonitors2D
        from .ports2d import Ports2D
        from .radiation_sources import has_external_drive
        from .waves2d import Waves2D

        op = self.geometry.op
        model = config.get_model_config()
        waveforms = {w.ID: w for w in grid.waveforms}
        ports = Ports2D(op, children, waveforms, grid.dt, grid.iterations)
        external_drive = has_external_drive(grid, waveforms)
        ports.additional_drive |= external_drive
        self.terminals = ports.terminals
        waves = Waves2D(
            op,
            children,
            waveforms,
            grid.dt,
            grid.iterations,
            other_sources=external_drive,
            incident_floor_db=grid.dgtd_region.solver.rcs_incident_floor_db,
            subgrid=True,
            integration_dt=self.dt,
        )
        if waves.waves and self.geometry.strides is not None:
            self.geometry.strides = self.geometry.strides.copy()
            waves.assign_fast_elements(self.geometry.strides)
            self.geometry.metadata["slow_triangles"] = np.count_nonzero(self.geometry.strides > 1)
        lines = self.geometry.lines
        if not hasattr(grid, "dgtd_pilot_targets"):
            ports.export(model.output_file_path, region_id=grid.dgtd_region.id)
            directory = (
                model.set_snapshots_dir() / grid.dgtd_region.id
                if any(isinstance(o, Snapshot) for o in children)
                else None
            )
            fields = FieldMonitors2D(op, children, grid.dt, grid.iterations, directory)
            from .absorption import bind_absorption

            self.absorption = bind_absorption(op, children, grid, waves.waves, self.dt, host=grid)
            self.monitors = fields, ports, waves
        if lines.loads or waves.waves or any(p.drive_signals is not None for p in ports.modal):
            self.sources = lines, ports, waves

    def _bind_samples(self, grid, backend, prefix, sampling):
        ids, matrix = sampling
        if not len(ids):
            return ()
        values = backend.zeros(len(ids))
        return (
            backend.matrix(matrix, self.volume, values),
            backend.fields(grid, prefix, ids, values, store=True),
        )

    def _bind_exchange(self, grid, backend, boundary_h):
        """Pair the exterior Faraday impulse and the published midpoint H."""
        link = self.geometry.link
        outer_e = backend.zeros(len(link.outer_e_ids))
        impulse = backend.zeros(len(link.h_ids))
        self.outer = [
            backend.fields(grid, "E", link.outer_e_ids, outer_e, store=False),
            backend.matrix((grid.dt / 2) * link.faraday_exterior, outer_e, impulse),
        ]
        self.publish = []
        published = boundary_h
        alpha = link.filter_weight
        if alpha:
            rate = backend.zeros(len(link.edge_ids))
            self.outer.extend(
                (
                    backend.matrix(alpha * link.curl, impulse, rate),
                    backend.matrix(link.magnetic_lift, rate, self.volume, bias=self.volume),
                    backend.matrix(link.faraday_shared, rate, impulse, bias=impulse),
                )
            )
            published = backend.zeros(len(link.h_ids))
            self.publish.extend(
                (
                    backend.matrix(link.feedback, self.volume, rate),
                    backend.matrix(link.curl, boundary_h, rate, bias=rate),
                    backend.matrix(alpha * link.faraday_shared, rate, published, bias=boundary_h),
                )
            )
        self.outer.append(backend.add_edge_impulse(boundary_h, impulse))
        self.publish.append(backend.fields(grid, "H", link.h_ids, published, store=True))

    def _bind_verlet(self, backend):
        geometry = self.geometry
        op, link = geometry.op, geometry.link
        if self.sources and isinstance(backend, CUDA):
            from .cuda2d import IncidentLoads

            self.cuda_loads = IncidentLoads(backend, op, self.sources[1:])
        rate = _coupled_rate(op, link)
        strides = geometry.strides
        if strides is None:
            strides = np.ones(op.k, dtype=int)
        # Zero denotes a magnetic degree of freedom.
        electric = np.array([name.startswith("E") for name in op.components])
        tier = np.concatenate(
            (
                (np.repeat(strides, op.n)[:, None] * electric).ravel(),
                np.ones(len(link.edge_ids), dtype=int),
                np.zeros(len(link.h_ids), dtype=int),
            )
        )
        laws = list(_material_blocks(op, link))
        wall = None
        if op.wall_samples:
            from .impedance2d import bind_midpoint

            wall = bind_midpoint(op, backend, self.state, self.rhs, self.dt / 2)
            if wall.history is not None:
                self.histories.append(wall.history)
        # Each rate has zero rows outside the corresponding shear, so use
        # the existing all-edge kernel on the entire interleaved buffer.
        update = backend.verlet_stage(self.state, self.rhs, 0)
        self.tiers = {}
        for stride in map(int, np.unique(tier[tier > 0])):
            h = stride * self.dt
            selected = tier == stride
            mask = diags(selected.astype(float))
            self.tiers[stride] = (
                self._shear(
                    backend,
                    update,
                    rate @ mask,
                    (tier == 0) & (stride == 1),
                    h / 2,
                    laws,
                    wall if stride == 1 else None,
                ),
                self._shear(
                    backend, update, mask @ rate, selected, h, laws,
                    terminals=getattr(self, "terminals", None) if stride == 1 else None,
                ),
            )
        self.span = max(self.tiers)
        self.cuda_loads = None

    def _shear(self, backend, update, matrix, active, step, laws, wall=None, terminals=None):
        """Apply the curl and advance each selected material at its midpoint."""
        matrix = matrix.tocsr()
        materials = []
        for rows, gamma, poles in laws:
            ids = rows[active[rows]].astype(np.int32)
            if not len(ids):
                continue
            params = _midpoint_coefficients(1.0, -gamma, gamma, poles, step)
            materials.append((ids, len(poles), params))
        source = None
        if self.sources and active.any():
            source = self._source(backend, active, step)
        project = None
        op = self.geometry.op
        if getattr(op, "hp", None) is not None and op.hp.active:
            # A slow electric tier can drive magnetic rows across a face.
            # Include those neighbors as well as any local source rows.
            touched = (np.diff(matrix.indptr[: op.size + 1]) > 0) | active[: op.size]
            cells = np.flatnonzero(touched.reshape(op.k, -1).any(axis=1))
            project = bind_projection(backend, op, self.rhs[: op.size], 3, elements=cells)
        if (
            project is None
            and not terminals
            and source is None
            and wall is None
            and hasattr(backend, "planar_shear")
        ):
            fused = backend.planar_shear(matrix, self.state, step, materials)
            if fused is not None:
                return fused
        curl = backend.matrix(matrix, self.state, self.rhs)
        solves = []
        for ids, poles, params in materials:
            size = 2 * len(ids) * poles
            if size > np.iinfo(np.int32).max:
                raise ValueError("DGTD polarization history exceeds kernel index range")
            history = backend.zeros(max(1, size))
            self.histories.append(history)
            solve = _bind_midpoint(
                backend, poles, backend.buffer(ids), params, self.state, self.rhs, history
            )
            solves.append(partial(solve, step))
        if wall is not None:
            solves.append(wall.apply)

        if terminals:
            constrain_rate = terminals.bind_stage(backend, self.rhs)

        def shear(midpoint):
            if terminals:
                terminals.relax(midpoint - step / 4)
            curl()
            if source:
                source(midpoint)
            if project:
                project()
            for solve in solves:
                solve()
            if terminals:
                constrain_rate(midpoint)
            update(0, step)
            if terminals:
                terminals.relax(midpoint + step / 4)
                terminals.constrain(midpoint + step / 2)

        return shear

    def _source(self, backend, active, step):
        op = self.geometry.op
        lines, ports, waves = self.sources
        if hasattr(backend, "planar_sources"):
            return backend.planar_sources(
                op, self.rhs, (ports, waves), lines=lines, active=active, step=step
            )
        line = lines.bind(backend, op, self.rhs, active=active, step=step)
        if isinstance(backend, CUDA):
            return self.cuda_loads.bind(self.rhs, line, active=active, step=step)
        if not waves.waves and not any(port.drive_signals is not None for port in ports.modal):
            return line
        forcing = np.zeros((op.k, op.n, 3))
        scaling = op.inverse_mass[:, None, :] * active[: op.size].reshape(forcing.shape)
        values = backend.zeros(op.size)
        add = backend.add_edge_impulse(self.rhs[: op.size], values)

        def source(midpoint):
            if line is not None:
                line(midpoint)
            forcing.fill(0)
            ports.add_interval(forcing, midpoint, step)
            waves.add_interval(forcing, midpoint, step)
            forcing[:] *= scaling
            values[:] = forcing.ravel()
            add()

        return source

    def _block(self, stride):
        """Sandwich a slow step between the two faster half blocks."""
        if stride > 1:
            self._block(stride // 2)
        if stride in self.tiers:
            h = stride * self.dt
            middle = (self.tick + (0.5 if stride == 1 else 0)) * self.dt
            kick, drift = self.tiers[stride]
            kick(middle - h / 4)
            drift(middle)
            kick(middle + h / 4)
        if stride > 1:
            self._block(stride // 2)
        else:
            self.tick += 1

    def _blocks(self, count):
        for _ in range(count):
            self._block(self.span)

    def _half_step(self):
        if self.graph:
            for _ in range(self.repeats):
                self.graph()
            self.tick += self.steps
        else:
            self._blocks(self.repeats)

    def magnetic(self):
        self.read_e()
        # A shorter pilot stops collecting while the subgrid continues to scatter.
        if self.monitors or (self.pilot is not None and self.iteration < self.pilot.steps):
            op = self.geometry.op
            fields = None
            probes = self.monitors[0] if self.monitors else None
            sample = self.full_sample and (
                self.pilot is None or self.pilot.needs_fields(self.iteration)
            )
            if sample or (
                probes and self.iteration in probes.snapshots and not probes.device_snapshots
            ):
                volume = self.volume.get() if self.device else self.volume
                fields = volume.reshape(op.k, op.n, 3)
            if self.pilot is not None:
                self.pilot.sample(fields)
            for monitor in self.monitors:
                monitor.sample(fields, self.iteration)
            for request in self.absorption:
                request.sample(self.volume, self.iteration)
        self.iteration += 1
        self._half_step()
        for action in (*self.outer, *self.publish, *self.sample_h):
            action()
        if self.submit:
            self.submit()

    def electric(self):
        for action in self.outer:
            action()
        self._half_step()
        self.write_e()
        for action in self.sample_e:
            action()
        if self.submit:
            self.submit()

    def validate_final_fields(self):
        fields = (self.state, *self.histories)
        if isinstance(self.backend, CUDA):
            from .cuda_observations import finite

            if self.graph is not None:
                self.graph.close()
            valid = finite(self.backend, fields)
        elif hasattr(self.state, "bind_pilot"):
            from .metal_observations import finite

            valid = finite(self.backend, fields)
        else:
            valid = all(np.isfinite(np.asarray(field)).all() for field in fields)
        if not valid:
            raise FloatingPointError("Nonfinite 2D DGTD field or material history")
        if self.monitors:
            if self.geometry.native_output is not None:
                self.geometry.native_output.close()
            output = tempfile.SpooledTemporaryFile(max_size=8 * 1024**2)
            try:
                with h5py.File(output, "w") as h5:
                    if self.sources:
                        self.sources[0].write(h5)
                    for monitor in (*self.monitors, *self.absorption):
                        monitor.write(h5, self.iteration)
            except BaseException:
                output.close()
                raise
            self.geometry.native_output = output
