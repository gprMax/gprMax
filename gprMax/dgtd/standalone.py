"""Geometry-first DG Maxwell model with no owning Yee grid."""

import json
import logging
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np

import gprMax.config as config
from gprMax.materials import create_built_in_materials
from gprMax.user_objects import cmds_multiuse as multi
from gprMax.user_objects import cmds_output as output
from gprMax.user_objects import cmds_singleuse as single
from gprMax.utilities.host_info import set_omp_threads

from .backends import CUDA, OpenMP
from .lts import ABStepper
from .native_pml import NativePML
from .operator import DGOperator, read_mesh
from .plane_wave import PLANE_WAVES, bind_plane_waves
from .rk4 import RK_A, RK_B, RK_C

logger = logging.getLogger(__name__)


def _objects(scene):
    children = [
        *scene.single_use_objects,
        *scene.grid_objects,
        *scene.output_objects,
        *scene.dgtd_domain.children,
    ]
    accepted = (
        *PLANE_WAVES,
        single.TimeWindow,
        single.Title,
        single.OutputDir,
        single.OMPThreads,
        single.PMLThickness,
        single.PMLProps,
        multi.Material,
        multi.MaterialFromDatabase,
        multi.AddDebyeDispersion,
        multi.AddLorentzDispersion,
        multi.AddDrudeDispersion,
        multi.SurfaceImpedance,
        multi.Waveform,
        multi.Rx,
        multi.RxArray,
        output.Snapshot,
        output.EigenmodeFieldOutput,
        multi.VoltageSource,
        multi.RationalNetwork,
        multi.NetworkTerminal,
        multi.NetworkExcitation,
        output.NetworkPort,
        multi.TransmissionLine,
        multi.EigenmodePort,
        multi.VirtualWaveguide,
        multi.EigenmodeExcitation,
        multi.EigenmodeBand,
        output.NTFFAntennaPorts,
        output.NTFFSurface,
        output.NTFFFarField,
        output.NTFFFarFieldArray,
        output.NTFFFrequencyTransform,
    )
    for obj in children:
        if type(obj) not in accepted:
            raise ValueError(f"Unsupported standalone DGTD object: {type(obj).__name__}")
    if scene.dgtd_region is not None or scene.subgrid_objects:
        raise ValueError("A standalone DGTD domain cannot contain a Yee subgrid")
    unique = (single.TimeWindow, single.Title, single.OutputDir, single.OMPThreads)
    for cls in unique:
        if sum(isinstance(obj, cls) for obj in children) > 1:
            raise ValueError(f"Multiple standalone DGTD {cls.__name__} declarations")
    return children


def _pml_thickness(children, op):
    declarations = []
    for obj in children:
        if isinstance(obj, single.PMLProps):
            if obj.pml_formulation:
                raise ValueError("Native DGTD provides Cartesian UPML; an explicit RIPML formulation is unavailable")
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
    # No lattice exists. A legacy count measures median tetrahedral edge lengths.
    from itertools import combinations

    physical = op.xyz[: op.physical_count]
    length = np.median([np.linalg.norm(physical[:, i] - physical[:, j], axis=1) for i, j in combinations(range(4), 2)])
    return np.broadcast_to(counts, (6,)) * length


def _write_mesh(group, mesh, op):
    from .virtual_guide import write_guide_ranges

    write_guide_ranges(group, op)
    group.attrs["constitutive_axes_xyz"] = json.dumps(op.bulk.material_metadata())
    group.attrs["mesh_sha256"] = op.mesh_hash
    group.attrs["gmsh_version"] = str(mesh["gmsh_version"])
    if "mesh_sizing" in mesh:
        group.attrs["mesh_sizing"] = str(mesh["mesh_sizing"])
    for key in ("vertices", "tet", "tri", "tet_group", "tri_group"):
        group.create_dataset(key, data=mesh[key], compression="gzip", shuffle=True)
    for key in ("tet_names", "tri_names"):
        group.create_dataset(key, data=mesh[key].astype(object), dtype=h5py.string_dtype())
    group["vertices"].attrs["units"] = "m"


def _advance(backend, op, medium, children, pml, h5):
    from .native_ports import NativePorts
    from .native_ntff import NativeNTFF
    from .field_monitors import FieldMonitors

    dt, steps = medium.dt, medium.iterations
    plan = medium.ab
    h = dt if plan is None else plan.dt
    state, residual, rhs = (backend.zeros(op.size) for _ in range(3))
    waveforms = {wave.ID: wave for wave in medium.waveforms}
    ports = NativePorts(children, op, backend, state, rhs, dt, steps, waveforms, integration_dt=h)
    absorber_nodes = ports.assert_outside_pml(op, pml.node_ids)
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
    )
    ntff = NativeNTFF(op, children, dt, steps, incident, pml_nodes=absorber_nodes,
                      other_sources=ports.has_port_source, incident_floor_db=medium.rcs_incident_floor_db)
    pml_stage = pml.bind(backend, state, rhs)
    drive = backend.zeros(1)
    flux = backend.zeros(op.k * 4 * op.nf * 6) if plan or not isinstance(backend, CUDA) else None
    wall_storage = [backend.zeros(max(1, op.history_size)) for _ in range(2)]
    maxwell = backend.maxwell(op, state, drive, None if isinstance(backend, CUDA) else flux, rhs, wall_storage)
    rk = backend.integrator(state, residual, rhs)
    fields = state.reshape((op.k, op.n, 6))
    directory = (
        config.get_model_config().set_snapshots_dir() if any(isinstance(o, output.Snapshot) for o in children) else None
    )
    monitors = FieldMonitors(op, backend, state, children, dt, steps, directory)
    rk_time = 0.0
    bulk = None

    def tick():
        nonlocal rk_time
        for stage, (a, b, c) in enumerate(zip(RK_A, RK_B, RK_C)):
            ports.pre_stage(rk_time + c * h)
            maxwell(stage)
            for absorb in ports.backing_stages:
                absorb(a, b, h)
            if pml_stage is not None:
                pml_stage(a, b, h)
            if bulk:
                bulk.stage(a, b, h)
            for wave in incident:
                wave.stage(rk_time + c * h)
            ports.stage(rk_time + c * h, a, b, h)
            rk(a, b, h)
        if op.history_size:
            maxwell(5)
        rk_time += h

    if plan:
        for port in ports.lumped:
            # V=-L<E> couples all elements in the same physical terminal gap.
            plan.strides[port.elements] = 1
            if port.R and port.beta * h / port.R >= 0.5:
                raise ValueError("The terminal RC response needs a smaller DGTD AB3 Courant factor")
        stepper = ABStepper(backend, op, None, plan, state, rhs, drive, flux, None, wall_storage)
        pml.bind_ab(backend, op, stepper, plan, rhs)
        if op.bulk.blocks:
            bulk = op.bulk.bind(backend, op, state, rhs, plan)
            bulk.bind_ab(backend, stepper, plan, rhs)
        ports.bind_interval_fields(backend, stepper.mean)
        tier_time = {}

        def interval(stride):
            ports.interval(tier_time[stride], stride * h)
            tier_time[stride] += stride * h

        if ports.all:
            for stride, (_, actions, _) in stepper.groups.items():
                actions.append(partial(interval, stride))
        h5["dgtd"].create_dataset("element_time_stride", data=plan.strides, compression="gzip")
        h5["dgtd"].attrs["integration_dt"] = h
    elif op.bulk.blocks:
        bulk = op.bulk.bind(backend, op, state, rhs)
    stopping = None
    converged = False
    if getattr(medium, "convergence", None) is not None:
        from .convergence import ConvergenceMonitor

        stopping = ConvergenceMonitor(medium.convergence, op, backend, ports, incident, ntff, monitors, dt, steps)
    tic = perf_counter()
    for i in range(steps):
        time = i * dt
        ports.sample(i, time)
        monitors.sample(fields, i)
        if ntff.active:
            ntff.record(fields, time)
        if stopping is not None and i and i % stopping.stride == 0:
            converged = stopping.check(i, fields)
        if converged or i == steps - 1:
            if ports.hard or ports.networks:
                # A hard voltage constraint or network capacitance needs the
                # full unconstrained voltage derivative at the final sample.
                ports.pre_stage(time)
                maxwell(0)
                for absorb in ports.backing_stages:
                    absorb(0.0, 0.0, 0.0)
                if pml_stage is not None:
                    pml_stage(0.0, 0.0, 0.0)
                if bulk:
                    bulk.stage(0.0, 0.0, 0.0)
                for wave in incident:
                    wave.stage(time)
                ports.stage(time)
            break
        rk_time = time
        if plan:
            tier_time.update({stride: time for stride in stepper.groups})
            stepper.half_step(tick)
        else:
            tick()
    final = fields.get() if isinstance(backend, CUDA) else fields
    if not np.isfinite(final).all():
        raise FloatingPointError("Nonfinite field in standalone DGTD solution")
    h5["dgtd"].attrs["time_loop_seconds"] = perf_counter() - tic
    count = i + 1
    if stopping is not None:
        stopping.write(h5["dgtd"].create_group("convergence"), steps, count, converged)
        h5.attrs["Iterations"] = count
        for monitor in ntff.monitors.values():
            monitor.window = monitor.window[:count]
    ports.write_hdf5(h5, count)
    monitors.write(h5, count)
    study = getattr(config.sim_config, "study", None)
    selections = study.codebook.embedded_far_fields if study is not None and study.codebook is not None else ()
    embedded = ntff.write(h5, selections)
    if study is not None:
        study.collect_dgtd(h5, config.sim_config.current_model, embedded)
        study.write_hdf5(h5)
    h5["dgtd"].create_dataset("final_fields", data=final, compression="gzip", shuffle=True)


def _solve(op, medium, children, pml, h5, model_config, solver):
    if solver == "cpu":
        threads = model_config.ompthreads or set_omp_threads()
        _advance(OpenMP(threads), op, medium, children, pml, h5)
        return
    from pycuda import gpuarray
    from pycuda.compiler import SourceModule

    context = model_config.device["dev"].make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(0, dtype=np.float64), dgtd_geometry=SimpleNamespace(op=op)
        )
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        try:
            _advance(backend, op, medium, children, pml, h5)
        finally:
            del backend
    finally:
        context.pop()
        context.detach()


def run_domain(scene, model_config, cached_mesh=None):
    """Compile one CAD domain and write its native mesh, port traces and requested outputs."""
    region = scene.dgtd_domain
    children = _objects(scene)
    solver = config.sim_config.general["solver"]
    if solver not in ("cpu", "cuda"):
        raise ValueError("Standalone DGTD supports Cython/OpenMP or CUDA")
    study = config.sim_config.study
    if study is not None:
        from gprMax.studies import EigenmodeStudy

        if not isinstance(study, EigenmodeStudy):
            raise ValueError("Standalone DGTD supports EigenmodeStudy for modal channel activation")
    spec = region.make_spec((*scene.grid_objects, *scene.output_objects), scene_geometry=scene.geometry_objects)
    backend_name = region.solver.backend if region.solver is not None else "auto"
    if backend_name not in (None, "auto", "cython" if solver == "cpu" else "cuda", solver):
        raise ValueError("DGTDSolver backend conflicts with the gprMax.run device selection")
    medium = SimpleNamespace(materials=[], surface_impedance_models={}, waveforms=[], title="", dgtd_materials=True)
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
        children = study.dgtd_children(scene, children, model_config, config.sim_config.current_model)
    for obj in children:
        if isinstance(obj, (multi.AddDebyeDispersion, multi.AddLorentzDispersion, multi.AddDrudeDispersion)):
            obj.build(medium)
    mesh = cached_mesh
    if mesh is None:
        mesh = read_mesh(spec, None, materials=medium.materials, export=config.sim_config.geometry_only)
        from .virtual_guide import attach_virtual_guides

        attach_virtual_guides(mesh, spec, children)
    else:
        from .bulk import register_axes

        register_axes(spec, medium.materials)
    op = DGOperator(
        mesh, spec, medium.materials, medium.surface_impedance_models, config.sim_config.em_consts["e0"], config.m0
    )
    op.mesh = mesh
    if op.yee:
        raise ValueError("Standalone exterior faces require PEC, PMC or impedance conditions")
    pml = NativePML(op, _pml_thickness(children, op))
    if len(pml.node_ids):
        lower = op.xyz[: op.physical_count].min(axis=(0, 1)) + pml.thickness[0]
        upper = op.xyz[: op.physical_count].max(axis=(0, 1)) - pml.thickness[1]
        for obj in children:
            if isinstance(obj, output.NTFFSurface):
                points = (obj.lower_bound, obj.upper_bound)
            elif isinstance(obj, multi.EigenmodePort):
                points = (obj.kwargs["p1"], obj.kwargs["p2"])
            elif isinstance(obj, (multi.VoltageSource, multi.TransmissionLine, multi.NetworkTerminal)):
                points = (obj.point,)
            else:
                continue
            if np.any(np.asarray(points) < lower - 1e-12) or np.any(np.asarray(points) > upper + 1e-12):
                raise ValueError(f"{type(obj).__name__} enters the coordinate-stretched DGTD PML")
    ticks = 2 if spec.time_integrator == "lts-ab3" else 1
    limits = np.minimum(op.dt_limits, pml.ab_dt_limits)
    if spec.time_integrator == "rk4":
        from .vector_port import physical_backing_step_limit

        medium.dt = physical_backing_step_limit(op, children, min(op.dt_limit, pml.dt_limit))
    else:
        medium.dt = ticks * min(limits)
    window = next((obj for obj in children if isinstance(obj, single.TimeWindow)), None)
    if window is None:
        raise ValueError("Standalone DGTD requires a TimeWindow")
    window.build(medium)
    if window.time is not None:
        medium.dt = window.time / (medium.iterations - 1)
    medium.ab = None
    if spec.time_integrator != "rk4":
        h = medium.dt / ticks
        strides = np.where((ticks == 2) & (limits >= 2 * h), 2, 1).astype(np.uint8)
        medium.ab = SimpleNamespace(dt=h, steps=ticks, strides=strides, edges_slow=False)
    for obj in children:
        if isinstance(obj, multi.Waveform):
            obj.build(medium)
    op.prepare_walls(medium.dt / ticks, RK_C)
    from .mode_output import export_port_fields

    export_port_fields(children, op, medium.dt, model_config.output_file_path)
    path = Path(model_config.output_file_path_ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    if config.sim_config.geometry_only:
        msh_path = path.with_suffix(".dgtd.msh")
        if msh_path.resolve() != spec.geometry:
            msh_path.write_bytes(mesh["msh_file"])
        return mesh
    logger.info(
        "Standalone DGTD P%d: %d tetrahedra, %d samples, dt=%g s, %s",
        spec.order,
        op.k,
        medium.iterations,
        medium.dt,
        solver,
    )
    with NamedTemporaryFile(suffix=".h5", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with h5py.File(temporary, "w") as h5:
            h5.attrs.update(dt=medium.dt, Iterations=medium.iterations, Title=medium.title)
            group = h5.create_group("dgtd")
            group.attrs.update(
                backend="OpenMP" if solver == "cpu" else "CUDA",
                order=spec.order,
                geometry=str(spec.geometry) if spec.geometry else "native Gmsh solids",
                length_scale=spec.length_scale,
                origin=spec.origin,
                tetrahedra=op.k,
                physical_tetrahedra=op.physical_count,
                time_integrator=spec.time_integrator,
                courant=spec.courant,
                dt=medium.dt,
                pml_thickness_m=pml.thickness.ravel(),
                pml_formulation="Cartesian UPML" if len(pml.node_ids) else "none",
            )
            if spec.solid_cad is not None:
                group.attrs["cad_model"] = json.dumps(spec.solid_cad)
            _write_mesh(group, mesh, op)
            _solve(op, medium, children, pml, h5, model_config, solver)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return mesh
