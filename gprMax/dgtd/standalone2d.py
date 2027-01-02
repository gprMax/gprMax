"""Compile, advance and record a standalone triangular TM or TE scene."""

import logging
from copy import copy
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np

import gprMax.config as config
from gprMax.study_identity import bind_dgtd
from gprMax.user_objects import cmds_multiuse as multi
from gprMax.user_objects import cmds_output as output
from gprMax.user_objects import cmds_singleuse as single

from . import diagnostics
from .backends import field_precision
from .bulk import register_axes
from .convergence import ConvergenceMonitor, inactive, modal_envelopes, modal_reference, terminal_spectrum
from .evolution2d import Evolution2D, check_pml_mesh, pml_profile
from .hp_mesh import Proposal
from .lts import dyadic_strides
from .mesh2d import read_mesh_2d, write_mesh_2d, write_preview_2d
from .monitors2d import FieldMonitors2D, LineSources, stepped_objects
from .operator2d import DGOperator2D
from .point_sources import interval_currents
from .ports2d import Ports2D
from .refinement import pilot_objects, pilot_settings, pilot_steps, write_report
from .refinement2d import Pilot2D, refine2d
from .rk4 import RK_C
from .standalone import _pml_thickness, _solve
from .study import case_objects, pilot_case, plan_objects, write_case
from .stepping2d import PlanarStepper
from .waves2d import Waves2D

logger = logging.getLogger(__name__)


class _Stopping(ConvergenceMonitor):
    """Share the DG energy and spectral stopping test using planar trace data."""

    def __init__(self, spec, op, probes, sources, ports, waves, steps):
        self.spec, self.dt = spec, probes.dt
        self.probes, self.ports, self.waves = probes, ports, waves
        self.modal_reference = modal_reference(ports) if spec.dft_tolerance is not None else None
        self.surfaces = []
        self.energy = op.energy
        self.frequencies = np.unique(np.r_[spec.frequencies, ports.frequencies, waves.frequencies])
        recorded = getattr(probes, "study_receivers", {})
        # Both CPU read() and the concatenated device projections store all
        # three live field components first, then the optional current loops.
        self.receiver_mask = np.asarray([
            recorded.get(i, (None, True))[1] and field in outputs
            for i, (_, _, outputs) in enumerate(probes.receivers) for field in op.components
        ] + [
            recorded.get(i, (None, True))[1] for i, _ in getattr(probes, "current_rows", ())
        ], dtype=bool)
        if spec.dft_tolerance is not None and spec.frequencies and not (self.receiver_mask.any() or ports.terminals):
            raise ValueError("Explicit DGTD convergence frequencies require a receiver or voltage terminal")
        if spec.dft_tolerance is not None and not self.frequencies.size:
            raise ValueError("DGTD convergence needs receiver frequencies, a port or NTFF")
        if self.frequencies.size and self.frequencies.max() >= 0.5 / self.dt:
            raise ValueError("DGTD convergence frequencies must be below Nyquist")
        positive = self.frequencies[self.frequencies > 0]
        if not positive.size and spec.interval is None:
            raise ValueError("DC-only convergence needs a check interval")
        interval = spec.interval or 1 / positive.min()
        self.stride = max(1, int(np.ceil(interval / self.dt)))
        self.eligible = max(spec.min_time, max(probes.snapshots, default=0) * self.dt)
        self.peak_energy = 0.0
        self.network_peaks = ()
        self.previous, self.history = {}, []
        self.start = self.streak = 0
        self.terminal_dft = {}
        self.dft = 0
        self.offset = 0
        threshold = spec.drive_tolerance

        def last(values, delay=0, dt=self.dt):
            amplitude = np.abs(values)
            if not np.isfinite(amplitude).all():
                raise ValueError("Nonfinite DGTD drive in convergence check")
            ids = np.flatnonzero(amplitude > threshold * amplitude.max(initial=0))
            if len(ids):
                self.eligible = max(self.eligible, delay + dt * ids[-1])

        # A gate can open and close strictly between two receiver samples.
        # Without a gate, use the same quadrature and RK startup as the solver.
        dt = sources.dt
        ticks = round(self.dt / dt)
        intervals = (steps - 1) * ticks
        startup = intervals if op.spec.time_integrator == "rk4" else 2 * ticks
        for _, _, _, wave, start, stop, _, _ in sources.loads:
            if inactive(wave):
                continue
            if np.isfinite(stop):
                self.eligible = max(self.eligible, stop)
            else:
                values = interval_currents(wave, start, stop, dt, intervals, startup)
                last(values, delay=dt, dt=dt)
        for terminal in ports.terminals.bound:
            if inactive(terminal.drive):
                continue
            if np.isfinite(terminal.stop):
                self.eligible = max(self.eligible, terminal.stop)
                continue
            # Resistive gaps use two split relaxations. Hard gaps impose the
            # voltage on RK stages and at interval endpoints.
            values = np.empty(intervals)
            for i in range(intervals):
                if terminal.R:
                    phases = (0.25, 0.75)
                else:
                    phases = (*RK_C, 1.0) if i < startup else (0.0, 1.0)
                values[i] = max(abs(terminal.voltage((i + c) * dt)) for c in phases)
            last(values, delay=dt, dt=dt)
        self.eligible = np.ceil(self.eligible / self.dt) * self.dt
        for port in ports.modal:
            if port.drive_signals is not None:
                for envelope in modal_envelopes(port, port.drive_signals, self.dt):
                    last(envelope)
        for wave in waves.waves:
            if getattr(wave, "profile", None) is not None:
                self.eligible = max(self.eligible, wave.profile.drive_end(threshold))
                continue
            travel = np.dot(abs(wave.uv_direction), wave.hi - wave.lo) / wave.speed
            active = np.arange(len(wave.table)) * wave.dt <= wave.stop - wave.start
            last(wave.table[active], wave.start + travel, dt=wave.dt)

    def spectra(self, index):
        count = index + 1
        for i, spectrum in enumerate(self.ports.spectra(count)):
            yield ("port", i, "a"), spectrum[:, 0, :, None]
            yield ("port", i, "b"), spectrum[:, 1, :, None]
        for i, spectrum in enumerate(self.waves.spectra(count)):
            yield ("surface", i), spectrum.reshape(len(spectrum), 1, -1)
        for i, port in enumerate(self.ports.terminals.bound):
            # A hard-source reaction at index is pending until the next RHS.
            # Use the same completed interval for both voltage and current.
            block = terminal_spectrum(port, self.frequencies, self.dt, self.start, index)
            self.terminal_dft[i] = self.terminal_dft.get(i, 0) + block
            yield ("terminal", i), self.terminal_dft[i][..., None]
        if self.receiver_mask.any():
            projection = self.probes.projection
            if projection is not None and (
                hasattr(projection.history, "gpudata") or hasattr(projection.history, "trace_dft")
            ):
                block = np.hstack([
                    p.spectrum(self.frequencies, self.dt, self.offset, count)
                    for p in (projection, self.probes.current_projection) if p is not None
                ])
            else:
                t = self.dt * np.arange(self.offset, count)
                phase = np.exp(-2j * np.pi * self.frequencies[:, None] * t)
                data = self.probes.read(self.offset, count).reshape(len(t), -1)
                block = self.dt * (phase @ data)
            # The previous checkpoint still references the preceding array.
            # Updating it in place would make every receiver delta zero.
            self.dft = self.dft + block[:, self.receiver_mask]
            self.offset = count
            yield "receivers", self.dft[..., None]

    def write(self, group, steps, count, converged):
        super().write(group, steps, count, converged)
        group.move("field_energy_J", "field_energy_J_per_m")


def _prepare(spec, materials, objects, cached=None, targets=None, *, pilot=None):
    fixed = None
    if isinstance(pilot, Proposal):
        spec, fixed = pilot.spec, pilot.clock
    elif cached is not None:
        spec, fixed = getattr(cached, "_joint", None) or (spec, None)
    medium = copy(materials)
    medium.materials, medium.waveforms = list(materials.materials), []
    if cached is None:
        mesh = read_mesh_2d(
            spec,
            materials=medium.materials,
            targets=targets,
            wall_models=medium.surface_impedance_models,
            pml_widths=_pml_thickness(objects, None),
        )
    else:
        mesh = cached
        register_axes(spec, medium.materials)
    op = DGOperator2D(
        mesh,
        spec,
        medium.materials,
        medium.surface_impedance_models,
        config.sim_config.em_consts["e0"],
        config.m0,
    )
    if op.yee:
        raise ValueError("Standalone DGTD cannot contain a Yee interface")
    widths, rates = pml_profile(op, objects, _pml_thickness(objects, op))
    check_pml_mesh(op, widths)
    if spec.hp_refinement is not None:
        from .hp import configure
        from .hp_coupled import protected_planar

        protected = protected_planar(op, objects, terminals=False)
        hp = configure(
            op, objects, np.flatnonzero(op.pml_nodes.any(axis=1)), pilot=pilot,
            protected=protected, pml=rates,
        )
        hp.storage = "compact"
    limits = op.element_step_limits(rates.sum(axis=2).max(axis=1))
    if spec.time_integrator != "rk4":
        # Bound negative-real damping even when an RK-sized Courant was requested.
        limits *= min(1.0, 0.25 / spec.courant)
    ticks = 1 << (spec.lts_levels - 1) if spec.time_integrator == "lts-ab3" else 1
    medium.dt = ticks * limits.min()
    window = next((s for s in objects if isinstance(s, single.TimeWindow)), None)
    if window is None:
        raise ValueError("Standalone DGTD requires a TimeWindow")
    if fixed is None:
        window.build(medium)
        if window.time is not None:
            medium.dt = window.time / (medium.iterations - 1)
    else:
        fixed.apply(medium, medium.dt / ticks)
        mesh._joint = (spec, fixed)
    dt = medium.dt / ticks
    if op.wall_samples:
        for law in op.wall_models.values():
            if law.order:
                law.discretise(dt)  # Check passivity over the warped discrete band.
    strides = None if spec.time_integrator == "rk4" else dyadic_strides(limits, dt, ticks)
    if spec.hp_refinement is not None:
        from .hp2d import pin_terminal_clocks

        pin_terminal_clocks(op, objects, strides)
    for obj in objects:
        if isinstance(obj, (multi.Waveform, multi.ExcitationFile)):
            obj.build(medium)
    return SimpleNamespace(
        op=op,
        medium=medium,
        widths=widths,
        objects=objects,
        rates=rates,
        ticks=ticks,
        dt=dt,
        strides=strides,
        refinement=mesh.refinement,
        pilot=None,
    )


def _bind(plan, objects):
    medium, op = plan.medium, plan.op
    waveforms = {w.ID: w for w in medium.waveforms}
    plan.sources = LineSources(op, objects, waveforms, plan.dt)
    plan.sources.assign_fast_elements(plan.strides)
    plan.waves = Waves2D(
        op,
        objects,
        waveforms,
        medium.dt,
        medium.iterations,
        incident_floor_db=medium.rcs_incident_floor_db,
        integration_dt=plan.dt,
    )
    plan.waves.assign_fast_elements(plan.strides)
    plan.ports = Ports2D(
        op,
        objects,
        waveforms,
        medium.dt,
        medium.iterations,
        fields_only=config.sim_config.geometry_only,
    )
    plan.ports.terminals.assign_fast_elements(plan.strides)


def _advance(backend, op, medium, objects, plan, h5, *, timing=None):
    from .absorption import bind_absorption

    steps = medium.iterations
    directory = (
        config.get_model_config().set_snapshots_dir()
        if any(isinstance(o, output.Snapshot) for o in objects)
        else None
    )
    probes = FieldMonitors2D(op, objects, medium.dt, steps, directory)
    sources, ports, waves = plan.sources, plan.ports, plan.waves
    absorption = [] if plan.pilot is not None else bind_absorption(
        op, objects, medium, waves.waves, plan.dt,
        ab_startup=2 * plan.ticks if plan.strides is not None else None,
    )
    incident = []
    if waves.waves:
        incident.append(waves)
    if any(port.drive_signals is not None for port in ports.modal):
        incident.append(ports)
    system = getattr(plan, "hp_system", None)
    if system is None:
        system = Evolution2D(op, plan.rates)
    else:
        del plan.hp_system
    stepper = PlanarStepper(
        backend,
        system,
        incident,
        plan,
        lines=sources,
        expand_samples=bool(ports.modal or waves.monitors or absorption),
    )
    batch = max(1, 16 // plan.ticks)
    if timing is not None:
        # The host expands compact fields on every observation. Devices
        # project directly unless a monitor needs the full field.
        def update():
            if stepper.expand is not None:
                stepper.expand()
            if isinstance(stepper.field_state, np.ndarray):
                stepper.fields(expanded=True)
            stepper.step()
            if hasattr(backend, "submit") and (stepper.tick // plan.ticks) % batch == 0:
                backend.submit()

        timing.run(update)
        return
    if system.space is not None:
        system.space.release_assembly(incident=stepper.sources)
    if plan.pilot is None and getattr(op, "hp", None) is not None:
        h5["dgtd/hp"].attrs.update(
            state_dofs=system.size,
            auxiliary_dofs=system.size - system.field_size,
            operator_nnz=system.matrix.nnz,
            operator_bytes=sum(
                a.nbytes for a in (system.matrix.indptr, system.matrix.indices, system.matrix.data)
            ),
        )
    stopping = None
    if medium.convergence is not None and plan.pilot is None:
        stopping = _Stopping(medium.convergence, op, probes, sources, ports, waves, steps)
        stopping.bind_histories(stepper.state[rows] for rows in system.history_slices)
    field_state = stepper.field_state
    device = not isinstance(field_state, np.ndarray)
    full_sample = not device
    compact = system.space is not None and stepper.expand is None
    expand_observation = None
    if compact:
        probes.bind_device(
            backend, stepper.state[: system.field_size], prolong=system.space.prolong
        )
        if hasattr(field_state, "interpolate_snapshot") and (stopping or probes.snapshots):
            # Metal probes project straight from compact rows. Energy and
            # snapshots instead need full cells, only on observation ticks.
            field_state = backend.zeros(op.size)
            expand_observation = backend.matrix(
                system.space.prolong, stepper.state[: system.field_size], field_state
            )
            if probes.snapshots:
                probes.snapshot_state = field_state
        full_sample = False
    elif device and plan.pilot is not None:
        full_sample = not plan.pilot.bind_device(field_state, backend)
    elif device:
        probes.bind_device(backend, field_state)
        full_sample = not (ports.bind_device(field_state) and waves.bind_device(field_state))
    device_pilot = plan.pilot is not None and not full_sample and device
    device_energy = stopping is not None and hasattr(backend, "bind_energy")
    if device_energy:
        stopping.energy = backend.bind_energy(np.arange(op.k), op.mass, 0.5 / op.inverse_mass)
    elif stopping is not None and hasattr(field_state, "gpudata"):
        from .cuda2d import FieldView

        view = probes.snapshot_state or FieldView(
            backend, field_state, system.space.prolong if compact else None
        )
        stopping.energy = view.bind_energy(op)
        device_energy = True
    # Amortise command-buffer submission across short clocks. A readback
    # (snapshot, stopping check or final state) always flushes pending work.
    converged = False
    if plan.pilot is None:
        diagnostics.observations(
            probes, stopping, plan.strides, dipoles=len(sources.loads), waves=len(waves.waves),
            ports=len(ports.modal), terminals=len(ports.terminals.bound), surfaces=len(waves.monitors),
        )
    tic = perf_counter()
    with diagnostics.progress(steps, pilot=plan.pilot, stopping=stopping) as advance_progress:
        for i in range(steps):
            if stepper.expand is not None:
                stepper.expand()
            check = stopping and i and (i % stopping.stride == 0 or i == steps - 1)
            if expand_observation is not None and (check or i in probes.snapshots):
                expand_observation()
            state = None
            snapshot = i in probes.snapshots and not probes.device_snapshots
            sample = full_sample and (plan.pilot is None or plan.pilot.needs_fields(i))
            final = i + 1 == steps and not device_pilot
            if sample or (check and not device_energy) or snapshot or final:
                state = stepper.fields(expanded=True)
            if plan.pilot is not None:
                plan.pilot.sample(state)
            else:
                probes.sample(state, i)
                ports.sample(state, i)
                waves.sample(state, i)
                for request in absorption:
                    request.sample(field_state, i)
                if check:
                    converged = stopping.check(i, field_state if device_energy else state)
            if advance_progress is not None:
                advance_progress()
            if converged or i + 1 == steps:
                if plan.pilot is None:
                    stepper.final_current()
                break
            stepper.step()
            if hasattr(backend, "submit") and (i + 1) % batch == 0:
                backend.submit()
    if device_pilot:
        if hasattr(field_state, "bind_pilot"):
            from .metal_observations import finite

            if not finite(backend, [field_state]):
                raise FloatingPointError("Nonfinite 2D DGTD fields")
        # The CUDA score reduction checks all components too.
        return
    if state is None:  # An on-device convergence check ended the run early.
        state = stepper.fields()
    if not np.isfinite(state).all():
        raise FloatingPointError("Nonfinite 2D DGTD fields")
    if plan.pilot is not None:
        return
    count = i + 1
    group = h5["dgtd"]
    group.attrs.update(
        time_loop_seconds=perf_counter() - tic, field_energy_J_per_m=op.energy(state)
    )
    group.create_dataset("final_fields", data=state, compression="gzip", shuffle=True)
    h5.attrs["Iterations"] = count
    if stopping:
        stopping.write(group.create_group("convergence"), steps, count, converged)
    sources.write(group)
    probes.write(h5, count)
    ports.write(h5, count)
    waves.write(h5, count)
    for request in absorption:
        request.write(h5, count)
    if medium.study is not None:
        write_case(medium.study, objects, h5, config.sim_config.current_model, {})


def _refine(region, spec, medium, objects, base, model_config, solver):
    from .hp_cache import evolve_pilot

    frequency = spec.mesh_sizing.max_frequency if spec.mesh_sizing else None
    policy, mesh, options = pilot_settings(region, frequency)
    pilot_spec = replace(
        spec,
        order=options.field_order,
        hp_refinement=None,
        hp_reference=False,
        mesh_sizing=mesh.sizing(None) if mesh else None,
        time_integrator="rk4",
        courant=options.courant,
    )

    def simulate(targets):
        children = pilot_objects(objects)
        plan = _prepare(pilot_spec, medium, children, targets=targets)
        children = pilot_case(children, plan.medium, spec.mode)
        plan.medium.iterations = pilot_steps(
            policy, children, plan.op.mesh.vertices, plan.dt, plan.medium.iterations,
            op=plan.op, medium=plan.medium,
        )
        plan.pilot = Pilot2D(
            plan.op, policy, steps=plan.medium.iterations, dt=plan.dt, objects=children
        )

        def advance():
            _bind(plan, children)
            _solve(plan.op, plan.medium, children, plan, None, model_config, solver, advance=_advance)

        return evolve_pilot(plan.pilot, plan.medium, children, plan.medium.iterations, advance)

    def prepare(targets, pilot=None):
        cached = base.op.mesh if targets is None else None
        return _prepare(spec, medium, objects, cached=cached, targets=targets, pilot=pilot)

    return refine2d(policy, base, simulate, prepare)


def run_domain_2d(region, spec, medium, children, model_config, solver, cached_mesh, *, advance=None):
    """Build a 2D model, then atomically publish a completed HDF5 solution."""
    from .hp_selection import needs_pilot

    objects = stepped_objects(children, spec.mode, model_config.model_num)
    objects = plan_objects(objects, medium, spec, model_config.model_num)
    plan = _prepare(spec, medium, objects, cached_mesh)
    if needs_pilot(region.solver) and cached_mesh is None and not config.sim_config.geometry_only:
        plan = _refine(region, spec, medium, objects, plan, model_config, solver)
        plan.op.mesh.refinement = plan.refinement
    op, medium = plan.op, plan.medium
    spec = plan.op.spec
    diagnostics.clocks(plan, plan.widths)
    path = Path(model_config.output_file_path_ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    bind_dgtd(plan)
    objects = case_objects(objects, medium, spec.mode, config.sim_config.current_model)
    _bind(plan, objects)
    plan.ports.export(model_config.output_file_path)
    if config.sim_config.geometry_only:
        write_preview_2d(path.with_suffix(".dgtd.msh"), op.mesh, spec, op=op, dt=plan.dt)
        logger.info("Written DGTD geometry to %s", path.with_suffix(".dgtd.msh"))
        return op.mesh
    with NamedTemporaryFile(suffix=".h5", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with h5py.File(temporary, "w") as h5:
            h5.attrs.update(
                dt=medium.dt, Iterations=medium.iterations, Title=medium.title, Mode=op.mode.mode
            )
            group = h5.create_group("dgtd")
            if medium.reference_spacing is not None:
                group.attrs["reference_spacing_m"] = medium.reference_spacing
            write_mesh_2d(group, op.mesh, op.wall_models)
            if getattr(op, "hp", None) is not None:
                from .hp import write_hp

                write_hp(group, op)
            op.pml_profiles.write(group, op.pml_slabs)
            backend = {"cpu": "OpenMP", "cuda": "CUDA", "metal": "Metal"}[solver]
            group.attrs.update(
                id=region.id,
                backend=backend,
                field_precision=field_precision(backend),
                time_integrator=spec.time_integrator,
                courant=spec.courant,
                lts_levels=spec.lts_levels if spec.time_integrator == "lts-ab3" else 1,
                element_dt_limit=op.dt_limit,
                nodes_per_element=op.n,
                physical_triangles=op.physical_count,
                dt=medium.dt,
                integration_dt=plan.dt,
                field_components=op.components,
                pml_thickness_m=plan.widths.ravel(),
                pml_formulation="Cartesian UPML" if op.pml_nodes.any() else "none",
            )
            if plan.strides is not None:
                group["element_time_stride"] = plan.strides
                group.attrs["slow_triangles"] = np.count_nonzero(plan.strides > 1)
            if plan.refinement is not None:
                write_report(group, plan.refinement)
            diagnostics.backend(backend, op, model_config)
            _solve(op, medium, objects, plan, h5, model_config, solver, advance=advance or _advance)
            h5.attrs["time_loop_seconds"] = group.attrs["time_loop_seconds"]
            diagnostics.finished(group, h5.attrs["Iterations"], group.attrs["time_loop_seconds"])
        temporary.replace(path)
        logger.info("Written DGTD results to %s", path)
    finally:
        temporary.unlink(missing_ok=True)
    return op.mesh
