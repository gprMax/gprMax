"""Geometry-first DG Maxwell model with no owning Yee grid."""

import logging
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np

import gprMax.config as config
from gprMax.materials import create_built_in_materials
from gprMax.study_identity import bind_dgtd
from gprMax.user_objects import cmds_multiuse as multi
from gprMax.user_objects import cmds_output as output
from gprMax.user_objects import cmds_singleuse as single
from gprMax.utilities.host_info import set_omp_threads

from . import diagnostics
from .backends import field_precision, CUDA, OpenMP
from .hp_mesh import Proposal
from .lts import ABStepper, ab_step_limits, dyadic_strides, rk_step_limit
from .mesh_output import MeshOutput
from .native_pml import NativePML
from .operator import DGOperator, read_mesh
from .plane_wave import bind_plane_waves
from .precision import mixed_mode
from .point_sources import point_sources, stepped_objects
from .rk4 import RK_A, RK_B, RK_C, RK4Stepper
from .study import bind_case, case_objects, pilot_case, plan_objects, write_case
from .user_objects import native_objects

logger = logging.getLogger(__name__)


def _objects(scene):
    from .user_objects import mixing_types
    from .virtual_guide import reject_legacy_guide

    children = [
        *scene.single_use_objects,
        *scene.grid_objects,
        *scene.output_objects,
        *scene.dgtd_domain.children,
    ]
    children.extend(scene.dgtd_domain.cad_materials(children))
    accepted = (
        *native_objects(),
        *mixing_types(),
        single.DomainMode,
        single.TimeWindow,
        single.RxSteps,
        single.SrcSteps,
        single.Title,
        single.OutputDir,
        single.OMPThreads,
        single.PMLThickness,
        single.PMLProps,
        multi.PMLSlab,
        multi.SymmetryBoundary,
        multi.Material,
        multi.MaterialFromDatabase,
        multi.MaterialDensity,
        multi.AddDebyeDispersion,
        multi.AddLorentzDispersion,
        multi.AddDrudeDispersion,
        multi.SurfaceImpedance,
        multi.Waveform,
        multi.ExcitationFile,
    )
    for obj in children:
        reject_legacy_guide(obj)
        if type(obj) not in accepted:
            raise ValueError(f"Unsupported standalone DGTD object: {type(obj).__name__}")
    if scene.dgtd_region is not None or scene.subgrid_objects:
        raise ValueError("A standalone DGTD domain cannot contain a Yee subgrid")
    unique = (
        single.TimeWindow,
        single.Title,
        single.OutputDir,
        single.OMPThreads,
        single.DomainMode,
        single.SrcSteps,
        single.RxSteps,
    )
    for cls in unique:
        if sum(isinstance(obj, cls) for obj in children) > 1:
            raise ValueError(f"Multiple standalone DGTD {cls.__name__} declarations")
    return children


def _pml_thickness(children, op):
    declarations = []
    for obj in children:
        if isinstance(obj, single.PMLProps):
            if obj.pml_formulation and obj.pml_formulation.formulation != "UPML":
                raise ValueError(
                    "Native DGTD provides Cartesian UPML; an explicit RIPML formulation is unavailable"
                )
            obj = obj.pml_thickness
        if isinstance(obj, single.PMLThickness):
            declarations.append(obj)
    if not declarations:
        return np.zeros(6)
    if len(declarations) != 1:
        raise ValueError("Specify one PML thickness per DGTD domain")
    obj = declarations[0]
    if obj.thickness_m is not None:
        return np.asarray(obj.thickness_m)
    counts = np.atleast_1d(obj.thickness)
    if counts.shape not in ((1,), (6,)) or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise ValueError("PMLThickness requires one or six nonnegative integer counts")
    if op is None:
        # Before meshing, only metric declarations can constrain the mesh.
        return None
    widths = getattr(op.spec, "hp_pml_widths", None)
    if widths is not None:
        return np.asarray(widths)
    # No lattice exists. A legacy count measures median element edge lengths.
    from itertools import combinations

    physical = op.xyz[: op.physical_count]
    length = np.median(
        [
            np.linalg.norm(physical[:, i] - physical[:, j], axis=1)
            for i, j in combinations(range(physical.shape[1]), 2)
        ]
    )
    return np.broadcast_to(counts, (6,)) * length


def _compact_eligible(op, medium, children):
    """Some diagnostics and modal apertures still index the common nodal grid."""
    expanded = (
        multi.EigenmodePort, output.NTFFSurface, output.Snapshot, output.DGTDVolumeDFT, output.SAR, output.Radiometry,
    )
    return (
        op.curved is None
        and not mixed_mode(op)
        and not op.history_size
        and not op.yee
        and getattr(medium, "pilot", None) is None
        and getattr(medium, "convergence", None) is None
        and not any(isinstance(obj, expanded) for obj in children)
    )


def _advance(backend, op, medium, children, pml, h5, *, timing=None):
    from .absorption import bind_absorption
    from .field_monitors import FieldMonitors
    from .native_ntff import NativeNTFF
    from .native_ports import NativePorts

    dt, steps = medium.dt, medium.iterations
    plan = medium.ab
    h = dt if plan is None else plan.dt
    pilot = getattr(medium, "pilot", None)
    if h5 is not None:
        h5["dgtd"].attrs["integration_dt"] = h
    mixed_fields = None
    compact = layout = packed = None
    hp = getattr(op, "hp", None)
    gpu_hp = (
        hp is not None
        and (hp.active or hp.storage == "compact")
        and not isinstance(backend, OpenMP)
        and not op.history_size
        and not mixed_mode(op)
    )
    if hp is not None and hp.storage == "compact":
        from .hp_maxwell import CompactMaxwell
        from .hp_volume import PackedVolume

        layout = PackedVolume(op)
        compact = CompactMaxwell(backend, op)
    size = layout.size if layout is not None else op.size
    rhs = backend.zeros(size)
    if mixed_mode(op):
        from .precision import mixed_volume

        state, rk, mixed_fields = mixed_volume(backend, op, medium, children, pml, rhs, h5)
    elif gpu_hp and layout is None:
        from .hp_volume import PackedStages

        state = backend.zeros(op.size)
        packed = PackedStages(backend, op, state, rhs)
        rk = packed.rk()
    else:
        state, residual = backend.zeros(size), backend.zeros(size)
        rk = backend.integrator(state, residual, rhs)
    if hp is not None and hp.active and not gpu_hp and compact is None:
        from .hp import bind_projection

        project = bind_projection(backend, op, rhs, 6)
        if project is not None:
            update = rk

            def rk(a, b, dt):
                # Includes any source lifts and dispersive currents.
                project()
                update(a, b, dt)

    waveforms = {wave.ID: wave for wave in medium.waveforms}
    ports = NativePorts(
        children, op, backend, state, rhs, dt, steps, waveforms, integration_dt=h, layout=layout,
        output_prefix=getattr(medium, "modal_output_prefix", None),
    )
    absorber_nodes = ports.assert_outside_pml(op, pml.node_ids)
    dipoles = point_sources(op, children, waveforms, h)
    for source in dipoles:
        source.check_pml(op, absorber_nodes)
    dipoles = [source.bind(backend, rhs, layout=layout) for source in dipoles]
    incident = bind_plane_waves(
        children,
        op,
        backend,
        rhs,
        waveforms,
        h,
        steps * dt,
        ab=plan,
        pml_nodes=absorber_nodes,
        layout=layout,
    )
    ntff = NativeNTFF(
        op,
        children,
        dt,
        steps,
        incident,
        pml_nodes=absorber_nodes,
        waveforms=waveforms,
        ports=ports,
        incident_floor_db=medium.rcs_incident_floor_db,
        nthreads=getattr(backend, "threads", 1),
    )
    pml_stage = pml.bind(backend, state, rhs, layout=layout)
    drive = backend.zeros(1)
    # CUDA can use warp-local fluxes and Metal allocates shared scratch only
    # for meshes that need the general, two-dispatch operator.
    separate_flux = isinstance(backend, OpenMP) or (isinstance(backend, CUDA) and plan and op.history_size)
    flux = backend.zeros(op.k * 4 * op.nf * 6) if separate_flux and compact is None else None
    wall_storage = [backend.zeros(max(1, op.history_size)) for _ in range(2)]
    if compact is None:
        maxwell = backend.maxwell(
            op, state, drive, None if isinstance(backend, CUDA) else flux, rhs, wall_storage
        )
        fields = state.reshape((op.k, op.n, 6))
    else:
        maxwell = compact.bind(state, drive, rhs)
        fields = state
    directory = (
        config.get_model_config().set_snapshots_dir()
        if any(isinstance(o, output.Snapshot) for o in children)
        else None
    )
    monitors = (
        pilot.bind(backend)
        if pilot is not None
        else FieldMonitors(
            op, backend, state, children, dt, steps, directory, pml_nodes=absorber_nodes,
            layout=layout,
        )
    )
    if plan:
        ports.assign_fast_elements(op, plan)
        for source in dipoles:
            plan.strides[source.elements] = 1
    drives_on_mesh = [*incident, *dipoles]
    # Bind material groups only after terminal gaps have been assigned to
    # the fine tier, so polarization and fields always advance together.
    bulk = op.bulk.bind(backend, op, state, rhs, plan, layout=layout) if op.bulk.blocks else None
    if plan:
        stepper = ABStepper(
            backend, op, plan, state, rhs, drive, flux, wall_storage,
            mixed_fields=mixed_fields, packed=packed, compact=compact,
        )
        pml.bind_ab(backend, op, stepper, plan, rhs)
        for port in ports.modal:
            port.pml.bind_ab(backend, op, stepper, plan, rhs)
        if bulk is not None:
            bulk.bind_ab(backend, stepper, plan, rhs)
        ports.bind_interval_fields(backend, stepper.mean)
        for port in ports.networks:
            port.bind_ab(backend, stepper)
        if ports.all or drives_on_mesh:
            def interval():
                nonlocal rk_time
                for wave in drives_on_mesh:
                    wave.stage(rk_time, h)
                ports.interval(rk_time, h)
                rk_time += h

            # Both traces of every source sheet and whole gaps are fast.
            stepper.groups[1][1].append(interval)
            if ports.hard:
                # Project the new endpoint before forming the next predictor,
                # including every unrecorded fine step between samples.
                stepper.after_fast_step = lambda: ports.pre_stage(rk_time)
        if h5 is not None:
            h5["dgtd"].create_dataset("element_time_stride", data=plan.strides, compression="gzip")
            h5["dgtd"].attrs["slow_tetrahedra"] = int(np.count_nonzero(plan.strides > 1))
    if (compact is not None or packed is not None) and h5 is not None and "dgtd/hp" in h5:
        # Volume vectors only. Account separately for geometry, face and
        # transfer tables. ADE, PML and tier registers depend on the case.
        histories, vectors = (3, 3) if plan else (1, 2)
        itemsize = state.dtype.itemsize
        store = compact if compact is not None else packed
        h5["dgtd/hp"].attrs.update(
            history_storage="compact",
            history_bytes=itemsize * histories * store.size,
            full_history_bytes=itemsize * histories * op.size,
            transfer_bytes=compact.transfer_bytes if compact is not None else packed.table_bytes,
            volume_bytes=itemsize * (vectors * size + histories * store.size),
            full_volume_bytes=itemsize * (vectors + histories) * op.size,
        )
        if compact is not None:
            h5["dgtd/hp"].attrs["maxwell_table_bytes"] = compact.table_bytes
            if plan:
                h5["dgtd/hp"].attrs.update(
                    tier_bytes=stepper.tier_bytes, register_bytes=stepper.register_bytes
                )
    absorption = [] if pilot is not None else bind_absorption(
        op, children, medium, incident, h, pml_nodes=absorber_nodes,
        ab_startup=stepper.startup_ticks if plan else None,
    )
    integrator = RK4Stepper(
        maxwell, rk, ports, incident, bulk, dynamic_wall=bool(op.history_size), pml=pml_stage,
        dipoles=dipoles,
    )

    def tick():
        nonlocal rk_time
        integrator.step(rk_time, h)
        rk_time += h

    stopping = None
    converged = False
    if getattr(medium, "convergence", None) is not None:
        from .convergence import ConvergenceMonitor

        stopping = ConvergenceMonitor(
            medium.convergence, op, backend, ports, incident, ntff, monitors, dt, steps, dipoles,
            ab_startup=stepper.startup_ticks if plan else None,
        )
        stopping.bind_histories(
            getattr(bulk, "polarizations", ()),
            wall=wall_storage[0] if op.history_size else None,
            op=op,
        )
    # Keep small command buffers in flight. Snapshot and convergence reads
    # synchronise only when they need the shared device arrays.
    submit = getattr(backend, "submit", None)
    graph = None
    # Recording a sample can set a pending current. Keep hard constraints,
    # networks, time-dependent sheets and TF/SF on direct dispatch here.
    indirect = getattr(backend, "indirect", False)
    try_graph = ((indirect or (isinstance(backend, CUDA) and backend.graph_driver is not None))
                 and not (ports.modal or ports.networks or ports.hard or incident)
                 and (not plan or plan.steps <= 64))

    def advance():
        if plan:
            stepper.half_step(tick)
        else:
            tick()

    def drives(index):
        start = (first + index) * dt
        row = []
        if plan:
            for _ in range(plan.steps):
                row.extend(source.drive(start, h) for source in dipoles)
                row.extend(port.interval_drive(start, h) for port in ports.lumped)
                start += h
            return row
        for a, b, c in zip(RK_A, RK_B, RK_C):
            row.extend(source.value(start + c * h, start) for source in dipoles)
            row.extend(port.stage_drive(start + c * h, start, a, b) for port in ports.lumped)
        return row

    if timing is not None:
        steps = timing.samples
    elif pilot is None:
        diagnostics.observations(
            monitors, stopping, plan.strides if plan else None, dipoles=len(dipoles),
            waves=len(incident), ports=len(ports.modal), terminals=len(ports.lumped) + len(ports.networks),
            surfaces=len(ntff.monitors),
        )
    tic = perf_counter()
    with diagnostics.progress(steps, pilot=timing or pilot, stopping=stopping) as advance_progress:
        for i in range(steps):
            if timing is not None and timing.mark(i):
                break
            time = i * dt
            ports.sample(i, time)
            monitors.sample(fields, i)
            for request in absorption:
                request.sample(fields, i)
            if ntff.active:
                ntff.record(fields, time)
            if stopping is not None and i and (i % stopping.stride == 0 or i == steps - 1):
                converged = stopping.check(i, fields)
            last = converged or i == steps - 1
            if (last or (plan and stepper.started)) and ports.needs_rate:
                # Sample currents from the instantaneous unconstrained derivative.
                # A zero-duration evaluation leaves all field and pole states fixed.
                integrator.rhs(time)
            if advance_progress is not None:
                advance_progress()
            if last:
                break
            rk_time = time
            if try_graph and (not plan or stepper.started):
                if indirect:
                    from .metal_graph import driven
                else:
                    from .cuda_graph import driven

                try_graph = False
                first = i
                graph = driven(
                    backend, advance, drives if dipoles or ports.lumped else None, steps - 1 - i
                )
                rk_time = time
            if graph is None:
                advance()
            else:
                graph()
            if submit is not None and (i + 1) % 8 == 0:
                submit()
    if graph is not None and not indirect:
        graph.close()
    if timing is not None:
        return
    if pilot is not None and (isinstance(backend, CUDA) or hasattr(fields, "bind_pilot")):
        if isinstance(backend, CUDA):
            from .cuda_observations import finite
        else:
            from .metal_observations import finite

        if not finite(backend, [fields]):
            raise FloatingPointError("Nonfinite field in standalone DGTD solution")
        return
    final = fields.get() if hasattr(fields, "get") else fields
    if pilot is None and mixed_mode(op):
        # A hard terminal can still modify the FP64 buffer at the last sample.
        # Check the actual storage precision before publishing any output.
        with np.errstate(over="ignore"):
            final = final.astype(np.float32, copy=False)
    if not np.isfinite(final).all():
        raise FloatingPointError("Nonfinite field in standalone DGTD solution")
    if pilot is not None:
        return
    h5["dgtd"].attrs["time_loop_seconds"] = perf_counter() - tic
    count = i + 1
    if stopping is not None:
        stopping.write(h5["dgtd"].create_group("convergence"), steps, count, converged)
        h5.attrs["Iterations"] = count
        for monitor in ntff.monitors.values():
            monitor.window = monitor.window[:count]
    ports.write_hdf5(h5, count, output_prefix=getattr(medium, "modal_output_prefix", None))
    for index, source in enumerate(dipoles, 1):
        source.write(h5["dgtd"], index)
    monitors.write(h5, count)
    for request in absorption:
        request.write(h5, count)
    study = getattr(medium, "study", None)
    selections = (
        study.codebook.embedded_far_fields
        if getattr(study, "codebook", None) is not None
        else ()
    )
    embedded = ntff.write(h5, selections)
    if study is not None:
        write_case(study, children, h5, config.sim_config.current_model, embedded)
    if layout is None:
        h5["dgtd"].create_dataset("final_fields", data=final, compression="gzip", shuffle=True)
    else:
        layout.write(h5["dgtd"], final)


def _solve(op, medium, children, pml, h5, model_config, solver, *, advance=None):
    advance = _advance if advance is None else advance
    if mixed_mode(op):
        if solver not in ("cpu", "cuda", "metal"):
            raise ValueError("Mixed DGTD precision requires CPU, CUDA or Metal")
        if h5 is not None and "dgtd" in h5:
            h5["dgtd"].attrs.update(
                field_precision="single", precision="mixed", operator_precision="double"
            )
    hybrid = solver == "cpu" and config.sim_config.general.get("metal_fp64")
    if solver == "cpu" and not hybrid:
        threads = model_config.ompthreads or set_omp_threads()
        if h5 is not None:
            logger.info("DGTD OpenMP threads per process, %d", threads)
        advance(OpenMP(threads), op, medium, children, pml, h5)
        return
    if solver == "metal" or hybrid:
        from .metal import Metal

        backend = Metal.standalone(op, model_config.device["dev"])
        try:
            if mixed_mode(op) or hybrid:
                from .metal_mixed import HybridMetal, MixedMetal

                kind = MixedMetal if mixed_mode(op) else HybridMetal
                shared = kind(backend, model_config.ompthreads or set_omp_threads())
                if h5 is not None and "dgtd" in h5:
                    h5["dgtd"].attrs.update(
                        backend="Metal+OpenMP", operator_arithmetic="software binary64 + CPU FP64"
                    )
                advance(shared, op, medium, children, pml, h5)
            else:
                advance(backend, op, medium, children, pml, h5)
        finally:
            backend.queue.drain()
            backend._mapped.clear()
        return
    with cuda_backend(op, model_config) as backend:
        advance(backend, op, medium, children, pml, h5)


@contextmanager
def cuda_backend(op, model_config):
    """Own one CUDA context for a standalone domain or local MPI partition."""
    from pycuda import gpuarray
    from pycuda.compiler import SourceModule

    context = model_config.device["dev"].make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray,
            Ex=np.empty(0, dtype=np.float64),
            dgtd_geometry=SimpleNamespace(op=op),
        )
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        try:
            yield backend
        finally:
            del backend
    finally:
        context.pop()
        context.detach()


def _prepare(spec, materials, children, *, cached_mesh=None, targets=None, pilot=None):
    """Compile a mesh and its actual integration plan before committing to a solve."""
    fixed = None
    if isinstance(pilot, Proposal):
        spec, fixed = pilot.spec, pilot.clock
    elif cached_mesh is not None:
        spec, fixed = cached_mesh.get("_joint") or (spec, None)
    medium = copy(materials)
    medium.waveforms = []
    mesh = cached_mesh
    if mesh is None:
        mesh = read_mesh(
            spec,
            None,
            materials=medium.materials,
            export=config.sim_config.geometry_only,
            targets=targets,
        )
    else:
        from .bulk import register_axes

        register_axes(spec, medium.materials)
    from . import symmetry

    mesh, planes = symmetry.prepare(mesh, spec, children)
    if cached_mesh is None:
        from .virtual_guide import attach_virtual_guides

        # Extrude the resolved physical sidewalls, including magnetic cuts.
        attach_virtual_guides(mesh, spec, children)
    op = DGOperator(
        mesh,
        spec,
        medium.materials,
        medium.surface_impedance_models,
        config.sim_config.em_consts["e0"],
        config.m0,
    )
    op.mesh = mesh
    op.symmetry_planes = planes
    if op.yee:
        raise ValueError("Standalone exterior faces require PEC, PMC or impedance conditions")
    from .pml_profiles import Profiles, slabs

    op.pml_profiles = profiles = Profiles(children)
    thickness = symmetry.disable_pml(_pml_thickness(children, op), planes)
    pml = NativePML(op, thickness, profile=profiles.default, slabs=slabs(children, profiles))
    if spec.hp_refinement is not None:
        from .hp import configure

        calibrated = spec.hp_refinement.cost_profile is not None
        if calibrated and not _compact_eligible(op, medium, children):
            raise ValueError(
                "DGTD hp cost_profile requires compact GPU-compatible physics and output"
            )
        hp = configure(op, children, pml.elements, pilot=pilot, pml=pml)
        solver = config.sim_config.general["solver"]
        compact_cpu = False
        if solver == "cpu" and hp.strategy == "joint":
            from gprMax.cython import dgtd

            compact_cpu = hasattr(dgtd, "hp_maxwell")
        # The LTS profile measures compact Maxwell and tier kernels even
        # when all cells happen to receive the ceiling degree.
        if (
            (hp.active or (calibrated and spec.time_integrator == "lts-ab3"))
            and (solver in ("cuda", "metal") or compact_cpu)
            and (calibrated or _compact_eligible(op, medium, children))
        ):
            hp.storage = "compact"
    if len(pml.node_ids):
        lower = op.xyz[: op.physical_count].min(axis=(0, 1)) + pml.thickness[0]
        upper = op.xyz[: op.physical_count].max(axis=(0, 1)) - pml.thickness[1]
        for obj in children:
            if isinstance(obj, output.NTFFSurface):
                points = (obj.lower_bound, obj.upper_bound)
            elif isinstance(obj, multi.EigenmodePort):
                points = (obj.kwargs["p1"], obj.kwargs["p2"])
            elif isinstance(
                obj, (multi.VoltageSource, multi.TransmissionLine, multi.MagneticFrillSource, multi.NetworkTerminal)
            ):
                from .terminal import terminal_bounds

                points = terminal_bounds(op, obj)
            else:
                continue
            if np.any(np.asarray(points) < lower - 1e-12) or np.any(
                np.asarray(points) > upper + 1e-12
            ):
                raise ValueError(f"{type(obj).__name__} enters the coordinate-stretched DGTD PML")
    ticks = 1 << (spec.lts_levels - 1) if spec.time_integrator == "lts-ab3" else 1
    if spec.time_integrator == "rk4":
        medium.dt = min(rk_step_limit(op, children), pml.dt_limit)
    else:
        limits = ab_step_limits(op, children, pml)
        medium.dt = ticks * limits.min()
    window = next((obj for obj in children if isinstance(obj, single.TimeWindow)), None)
    if window is None:
        raise ValueError("Standalone DGTD requires a TimeWindow")
    if fixed is None:
        window.build(medium)
        if window.time is not None:
            medium.dt = window.time / (medium.iterations - 1)
    else:
        fixed.apply(medium, medium.dt / ticks)
        mesh["_joint"] = (spec, fixed)
    medium.ab = None
    if spec.time_integrator != "rk4":
        h = medium.dt / ticks
        strides = dyadic_strides(limits, h, ticks)
        if getattr(op, "hp", None) is not None:
            strides[op.hp.fast] = 1
            if spec.hp_refinement.cost_profile is not None:
                from .field_monitors import FieldLocator
                from .hp_lts_work import optimize_schedule

                if op.hp.points:
                    _, cells, _ = FieldLocator(op).containing(np.asarray(op.hp.points, dtype=float))
                    strides[cells] = 1
                strides = optimize_schedule(op, strides, h)
        medium.ab = SimpleNamespace(dt=h, steps=ticks, strides=strides)
    return SimpleNamespace(
        mesh=mesh,
        op=op,
        pml=pml,
        medium=medium,
        objects=children,
        dt=medium.dt / ticks,
        strides=None if medium.ab is None else medium.ab.strides,
    )


def _refine(region, spec, base, materials, children, model_config, solver):
    from .hp_cache import evolve_pilot
    from .refinement import Pilot, pilot_objects, pilot_settings, pilot_steps, refine

    frequency = spec.mesh_sizing.max_frequency if spec.mesh_sizing else None
    policy, mesh, settings = pilot_settings(region, frequency)
    pilot_spec = replace(
        spec,
        order=settings.field_order,
        hp_refinement=None,
        hp_reference=False,
        mesh_sizing=mesh.sizing(None),
        time_integrator="rk4",
        courant=settings.courant,
    )

    def simulate(targets):
        objects = pilot_objects(children)
        plan = _prepare(pilot_spec, materials, objects, targets=targets)
        medium = plan.medium
        for obj in objects:
            if isinstance(obj, (multi.Waveform, multi.ExcitationFile)):
                obj.build(medium)
        objects = pilot_case(objects, medium, None)
        medium.study = medium.convergence = None
        steps = pilot_steps(
            policy, objects, plan.op.vertices, plan.dt, medium.iterations, op=plan.op, medium=medium
        )
        medium.iterations = steps
        medium.timewindow = (steps - 1) * plan.dt
        plan.op.prepare_walls(plan.dt, RK_C)
        medium.pilot = Pilot(policy, plan.op, steps, plan.dt, pml=plan.pml, objects=objects)
        return evolve_pilot(
            medium.pilot,
            medium,
            objects,
            steps,
            lambda: _solve(plan.op, medium, objects, plan.pml, None, model_config, solver),
        )

    def prepare(targets, pilot=None):
        return _prepare(
            spec,
            materials,
            children,
            targets=targets,
            cached_mesh=base.mesh if targets is None else None,
            pilot=pilot,
        )

    return refine(policy, spec, base, simulate, prepare)


def run_domain(scene, model_config, cached_mesh=None, *, mpi_comm=None):
    """Compile one CAD domain and write its native mesh, port traces and requested outputs."""
    from .portable import prepare_scene

    scene, spacing = prepare_scene(scene)
    region = scene.dgtd_domain
    children = _objects(scene)
    solver = config.sim_config.general["solver"]
    if solver not in ("cpu", "cuda", "metal"):
        raise ValueError("Standalone DGTD supports Cython/OpenMP, CUDA or Metal")
    study = config.sim_config.study
    mode = next((o.requested_mode for o in children if isinstance(o, single.DomainMode)), None)
    spec = region.make_spec(
        (*scene.grid_objects, *scene.output_objects),
        scene_geometry=scene.geometry_objects,
        mode=mode,
    )
    advance = None
    joint = getattr(region.solver.mesh_refinement, "hp_refinement", False)
    if (joint or spec.hp_refinement is not None) and mpi_comm is not None:
        raise ValueError("DGTD hp refinement requires a single process")
    if mpi_comm is not None:
        from .distributed import distributed_advance

        advance = distributed_advance(mpi_comm, spec, children, region.solver)
    selected = "metal" if config.sim_config.general.get("metal_fp64") else solver
    if region.solver._device not in ("auto", selected):
        raise ValueError("DGTDSolver backend conflicts with the gprMax.run device selection")
    medium = SimpleNamespace(
        materials=[],
        reference_spacing=spacing,
        surface_impedance_models={},
        waveforms=[],
        title="",
        dgtd_materials=True,
        study=study,
    )
    create_built_in_materials(medium)
    medium.convergence = region.solver.convergence
    medium.rcs_incident_floor_db = region.solver.rcs_incident_floor_db
    medium.dt = None  # The mesh and pole frequencies jointly determine the DG step.
    for obj in children:
        if isinstance(obj, (multi.Material, multi.MaterialFromDatabase, multi.SurfaceImpedance)):
            obj.build(medium)
        if isinstance(obj, (single.OutputDir, single.Title, single.OMPThreads)):
            obj.build(medium)
    if study is not None:
        children = bind_case(study, scene, children, model_config, config.sim_config.current_model)
    diagnostics.start(spec, medium, cached_mesh is not None, mpi_comm.size if mpi_comm is not None else 1)
    if spacing is not None:
        from .portable_sources import prepare_reference_objects

        prepare_reference_objects(children, spacing, spec.mode.invariant_axis if spec.mode else None)
    for obj in children:
        if isinstance(
            obj, (multi.AddDebyeDispersion, multi.AddLorentzDispersion, multi.AddDrudeDispersion)
        ):
            obj.build(medium)
    from .terrain import prepare_materials

    prepare_materials(spec, medium, children)
    for obj in children:
        if isinstance(obj, multi.MaterialDensity):
            obj.build(medium)
    if spec.mode is not None:
        from .standalone2d import run_domain_2d

        model_config.mode = spec.mode.mode
        return run_domain_2d(
            region, spec, medium, children, model_config, solver, cached_mesh, advance=advance
        )
    children = stepped_objects(children, None, model_config.model_num)
    children = plan_objects(children, medium, spec, model_config.model_num)
    from .hp_selection import needs_pilot

    plan = _prepare(spec, medium, children, cached_mesh=cached_mesh)
    if cached_mesh is None:
        if needs_pilot(region.solver):
            if not config.sim_config.geometry_only:
                plan = _refine(region, spec, plan, medium, children, model_config, solver)
        elif region.mesh.feed_refinement:
            from .feed_refinement import refine_feeds

            plan = refine_feeds(
                plan, children, lambda targets: _prepare(spec, medium, children, targets=targets)
            )
    mesh, op, pml, medium = plan.mesh, plan.op, plan.pml, plan.medium
    spec = plan.op.spec
    diagnostics.clocks(plan, pml.thickness)
    for obj in children:
        if isinstance(obj, (multi.Waveform, multi.ExcitationFile)):
            obj.build(medium)
    bind_dgtd(plan)
    children = case_objects(children, medium, None, config.sim_config.current_model)
    op.prepare_walls(plan.dt, RK_C)
    medium.modal_output_prefix = model_config.output_file_path
    if config.sim_config.geometry_only:
        from .mode_output import export_port_fields

        export_port_fields(
            children, op, medium.dt, model_config.output_file_path,
            preview=(medium.iterations, {w.ID: w for w in medium.waveforms}),
        )
    path = Path(model_config.output_file_path_ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh_output = MeshOutput(
        region.id, mesh, spec, op, medium.materials, medium.surface_impedance_models
    )
    if config.sim_config.geometry_only:
        waveforms = {w.ID: w for w in medium.waveforms}
        for source in point_sources(op, children, waveforms, plan.dt):
            source.check_pml(op, pml.node_ids)
        msh_path = path.with_suffix(".dgtd.msh")
        mesh_output.write_preview(msh_path, dt=plan.dt)
        logger.info("Written DGTD geometry: %s and %s", msh_path, msh_path.with_suffix(".vtkhdf"))
        return mesh
    with NamedTemporaryFile(suffix=".h5", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with h5py.File(temporary, "w") as h5:
            h5.attrs.update(dt=medium.dt, Iterations=medium.iterations, Title=medium.title)
            group = h5.create_group("dgtd")
            if spacing is not None:
                group.attrs["reference_spacing_m"] = spacing
            mesh_output.write(group)
            if "feed_refinement" in mesh:
                group.create_group("feed_refinement").attrs.update(mesh["feed_refinement"])
            if getattr(op, "hp", None) is not None:
                from .hp import write_hp

                write_hp(group, op)
            op.pml_profiles.write(group, pml.slabs)
            from .symmetry import write_metadata

            write_metadata(group, op.symmetry_planes)
            backend = {"cpu": "OpenMP", "cuda": "CUDA", "metal": "Metal"}[solver]
            group.attrs.update(
                field_precision=field_precision(backend),
                backend=backend,
                dt=medium.dt,
                pml_thickness_m=pml.thickness.ravel(),
                pml_formulation="Cartesian UPML" if len(pml.node_ids) else "none",
            )
            diagnostics.backend(backend, op, model_config)
            _solve(op, medium, children, pml, h5, model_config, solver, advance=advance)
            h5.attrs["time_loop_seconds"] = group.attrs["time_loop_seconds"]
            diagnostics.finished(group, h5.attrs["Iterations"], group.attrs["time_loop_seconds"])
        temporary.replace(path)
        logger.info("Written DGTD results to %s", path)
    finally:
        temporary.unlink(missing_ok=True)
    return mesh
