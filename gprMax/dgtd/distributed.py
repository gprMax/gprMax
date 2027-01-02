"""Partition a standalone DG domain by elements and exchange oriented face traces.

The coordinator constructs the original mesh and probe operators once. Each
worker receives a local Maxwell operator, material and PML history layouts,
and the exact shared-trace source loads for its own degrees of freedom.
"""

from copy import copy
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from gprMax import config
from gprMax.user_objects import cmds_multiuse as multi
from gprMax.user_objects import cmds_output as output

from . import diagnostics
from .backends import OpenMP
from .plane_wave import PLANE_WAVES, PlaneWave, bind_plane_waves
from .rk4 import RK_A, RK_B, RK_C


def _solver():
    settings = config.sim_config.general
    return "metal" if settings.get("metal_fp64") else settings["solver"]


def run_case(comm, scene, model_config, cached):
    """Keep meshing, waveform evaluation and all HDF5 activity on rank zero."""
    from .standalone import run_domain

    solver = _solver()
    if solver in ("cuda", "metal"):
        from mpi4py import MPI

        local = comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
        try:
            args = config.sim_config.args
            ids = config._requested_device_ids(args.gpu if solver == "cuda" else args.metal)
            if not ids:
                ids = list(config.sim_config.devices["devs"])
            device = ids[local.rank % len(ids)]
        finally:
            local.Free()
        model_config.device.update(dev=config.sim_config.set_model_device(device), deviceID=device)
    elif solver != "cpu":
        raise ValueError("Distributed DGTD requires the CPU, CUDA or Metal backend")
    if comm.rank == 0:
        return run_domain(scene, model_config, cached, mpi_comm=comm)
    if not config.sim_config.geometry_only:
        _solve(comm)
    return None


def distributed_advance(comm, spec, children, solver):
    """Validate the supported physics before the mesh is built."""
    from .user_objects import native_objects

    dims = np.asarray(config.sim_config.mpi)
    if dims.shape != (3,) or np.any(dims <= 0) or np.prod(dims) != comm.size:
        raise ValueError("DGTD mpi needs three positive partition counts matching the ranks")
    if spec.time_integrator != "rk4":
        raise ValueError("Distributed DGTD requires time_integrator='rk4'")
    if spec.precision == "mixed":
        raise ValueError("Distributed DGTD requires native-precision fields")
    if spec.mode is not None and dims[spec.mode.invariant_axis] != 1:
        raise ValueError("Planar DGTD requires one MPI partition along the invariant axis")
    if solver.convergence is not None:
        raise ValueError("Distributed DGTD requires a fixed time window without convergence stopping")
    supported = (
        multi.HertzianDipole,
        multi.MagneticDipole,
        multi.Rx,
        multi.RxArray,
        *PLANE_WAVES,
        output.Snapshot,
        output.DGTDVolumeDFT,
        output.SAR,
        output.Radiometry,
        output.NTFFSurface,
        output.NTFFFrequencyTransform,
        output.NTFFFarField,
        output.NTFFFarFieldArray,
    )
    for item in children:
        if type(item) in native_objects() and not isinstance(item, supported):
            raise ValueError(f"{type(item).__name__} is unavailable in distributed DGTD")
    return partial(_coordinator, comm, tuple(map(int, dims)))


def partition(centers, dims):
    """Stable, balanced centroid cuts along x, y and z. Global IDs break ties."""
    ranks = int(np.prod(dims))
    if ranks > len(centers):
        raise ValueError("DGTD requires at least one physical element per MPI rank")
    groups = [np.arange(len(centers))]
    for axis, parts in enumerate(dims):
        if parts == 1:
            continue
        following = []
        for cells in groups:
            ordered = cells[np.lexsort((cells, centers[cells, axis]))]
            following.extend(np.array_split(ordered, parts))
        groups = following
    return [np.sort(ids) for ids in groups]


class _LocalVolume:
    """Rank-local operator, keyed by identity in the device table cache."""

    def __init__(self, **tables):
        self.__dict__.update(tables)


def _local_operator(op, owned, ghost, lookup):
    """Renumber positive neighbour indices and compact dynamic wall state."""
    plus = op.plus[owned]
    inner = plus >= 0
    plus[inner] = lookup[plus[inner] // op.n] * op.n + plus[inner] % op.n
    wall = op.wall[owned]
    active = wall[..., 1] > 0
    sizes = 3 * op.nf * (1 + wall[..., 1][active])
    wall[..., 2][active] = np.cumsum(sizes) - sizes
    bulk = copy(op.bulk)
    for name in ("groups", "medium", "rate", "special", "law_ids"):
        setattr(bulk, name, getattr(op.bulk, name)[owned])
    return _LocalVolume(
        k=len(owned),
        n=op.n,
        nf=op.nf,
        ref=op.ref,
        size=6 * len(owned) * op.n,
        curved=None,
        plus=plus,
        inverse=op.inverse[owned],
        faces=op.faces[owned],
        medium=bulk.medium,
        face_medium=op.medium[np.r_[owned, ghost]],
        wall=wall,
        wall_coeff=op.wall_coeff,
        history_size=int(sizes.sum()),
        bulk=bulk,
    )


def _local_pml(pml, operators, owned, lookup):
    if not len(pml.elements):
        return None
    rows = np.flatnonzero(np.isin(pml.elements, owned))
    if not len(rows):
        return None
    offsets, matrices = operators
    offsets = offsets[rows]
    active = offsets >= 0
    subset = matrices[offsets[active] // pml.n**2]
    offsets[active] = np.arange(len(subset)) * pml.n**2
    result = copy(pml)
    result.elements = lookup[pml.elements[rows]].astype(np.int32)
    result.node_ids = (result.elements[:, None] * pml.n + np.arange(pml.n)).ravel()
    result.loss = pml.loss[rows]
    # Global geometry and fitted slab data are no longer needed after projection.
    result.op = result.peak = result.xyz = result.directions = result.slabs = None
    result.slab_index = None
    return result, (offsets, subset)


def _halos(op, owned, owner):
    """Request only the remote nodes present on owned upwind faces."""
    need = []
    for rank, cells in enumerate(owned):
        plus = op.plus[cells]
        nodes = np.unique(plus[plus >= 0])
        provider = owner[nodes // op.n]
        need.append({r: nodes[provider == r] for r in np.unique(provider) if r != rank})
    return need


class _Observations(OpenMP):
    """Collect just the field entries in the receiver interpolation matrix."""

    indices = np.empty(0, dtype=int)

    def matrix(self, matrix, src, dst, bias=None):
        self.indices = np.union1d(self.indices, matrix.indices)
        return super().matrix(matrix, src, dst, bias)


def _load_rows(op, sources, times, planar):
    """Only transmit the stage samples to the ranks intersecting each load."""
    if planar:
        from .drive_sampling import stage_value

        for cells, c, w, wave, start, stop, _, _ in sources.loads:
            nodes = cells[:, None] * op.n + np.arange(op.n)
            ids = (3 * nodes + c).ravel()
            row = (-w * op.inverse_mass[cells, c, None]).ravel()
            # RK_C[0] is zero. The serial stepper uses that interval start
            # to integrate a gate even when no stage falls inside it.
            signal = np.asarray([
                stage_value(wave, start, stop, sources.dt, t, stages[0])
                for stages in times for t in stages
            ])
            yield ids, row, signal.reshape(times.shape)
    else:
        for src in sources:
            signal = np.asarray([
                src.value(t, stages[0]) for stages in times for t in stages
            ])
            yield src.row.indices, src.row.data, signal.reshape(times.shape)


@dataclass(eq=False)
class _Incident:
    """Each partitioned sheet has its own delay table and resident samples."""

    start: float
    stop: float
    table: np.ndarray
    dt: float
    profile = None


def _sheet_rows(waves, planar, active, remap):
    """Restrict retarded incident-field sheets to owned rows and required samples."""
    rows = []
    for wave in waves:
        if wave.profile is not None:
            raise ValueError("Distributed DGTD plane waves require a homogeneous lossless background")
        for ids, matrix, delay in wave.lifts:
            mask = active(ids)
            if not mask.any():
                continue
            matrix = matrix[mask]
            columns = np.unique(matrix.indices)
            if planar:
                columns = (np.unique(columns // 3)[:, None] * 3 + np.arange(3)).ravel()
            delays = delay.ravel()[columns[::3] // 3] if planar else delay[columns]
            rows.append(
                (
                    remap(ids[mask]),
                    _Incident(wave.start, wave.stop, wave.table, wave.dt),
                    matrix[:, columns],
                    delays,
                    wave.field if planar else None,
                )
            )
    return rows


def _planar_parts(op, plan, owned, owner):
    """Split the complete planar operator, including PML, wall and ADE rows."""
    from .evolution2d import Evolution2D

    system = Evolution2D(op, plan.rates)
    row_owner = owner[system.owners]
    blocks, need = [], []
    for rank in range(len(owned)):
        ids = np.flatnonzero(row_owner == rank)
        matrix = system.matrix[ids]
        columns = np.unique(matrix.indices)
        provider = row_owner[columns]
        need.append({r: columns[provider == r] for r in np.unique(provider) if r != rank})
        blocks.append((ids, matrix))
    for rank, (rows, matrix) in enumerate(blocks):
        all_rows = np.concatenate([rows, *need[rank].values()])
        lookup = np.full(len(system.owners), -1, dtype=np.int32)
        lookup[all_rows] = np.arange(len(all_rows))
        # Keep the global CSR summation order to limit reordering errors.
        matrix.indices[:] = lookup[matrix.indices]
        matrix.resize(len(rows), len(all_rows))
        local = SimpleNamespace(
            k=len(owned[rank]),
            mode=op.mode,
            ref=op.ref,
            n=op.n,
            matrix=matrix,
            size=len(rows),
            history_size=0,
            volume=3 * op.n * len(owned[rank]),
            inverse=system.inverse[owned[rank]].ravel(),
        )
        recv = {r: lookup[ids] for r, ids in need[rank].items()}
        send = {r: lookup[n[rank]] for r, n in enumerate(need) if rank in n}
        yield local, recv, send, None, lookup.__getitem__


def _volume_parts(op, pml, owned, owner):
    need = _halos(op, owned, owner)
    operators = pml._operators() if len(pml.elements) else None
    for rank, cells in enumerate(owned):
        ghost = np.unique(np.concatenate(list(need[rank].values())) // op.n) if need[rank] else np.empty(0, dtype=int)
        lookup = np.full(op.k, -1, dtype=int)
        lookup[np.r_[cells, ghost]] = np.arange(len(cells) + len(ghost))

        def remap(ids, width=op.n * 6):
            return lookup[ids // width] * width + ids % width

        local = _local_operator(op, cells, ghost, lookup)
        local.volume = local.size
        recv = {peer: remap(nodes, op.n) for peer, nodes in need[rank].items()}
        send = {peer: remap(nodes[rank], op.n) for peer, nodes in enumerate(need) if rank in nodes}
        layer = _local_pml(pml, operators, cells, lookup)
        yield local, recv, send, layer, remap


def _coordinator(comm, dims, backend, op, medium, children, pml, h5):
    from gprMax.utilities.host_info import set_omp_threads

    from .absorption import bind_absorption
    from .field_monitors import FieldMonitors
    from .monitors2d import FieldMonitors2D
    from .native_ntff import NativeNTFF
    from .point_sources import point_sources

    # Global observers consume the requested host entries in global mesh order.
    # Only the local partition is advanced on the coordinator's GPU.
    solver = _solver()
    hybrid = config.sim_config.general.get("metal_fp64", False)
    device_backend = None if solver == "cpu" else backend
    if device_backend is not None:
        backend = OpenMP(config.get_model_config().ompthreads or set_omp_threads())
    planar = hasattr(op, "components")
    if not planar and op.curved is not None:
        raise ValueError("Distributed 3D DGTD requires affine tetrahedra (geometry_order=1)")
    dt, steps = medium.dt, medium.iterations
    directory = (
        config.get_model_config().set_snapshots_dir() if any(isinstance(o, output.Snapshot) for o in children) else None
    )
    observation = _Observations(backend.threads)
    state = np.empty(op.size)
    fields = state.reshape(op.k, op.n, 3 if planar else 6)
    if planar:
        # Standalone 2D supplies its compiled plan in the PML argument.
        sources, radiation = pml.sources, pml.waves
        incident = radiation.waves
        monitors = FieldMonitors2D(op, children, dt, steps, directory)
        monitors.bind_device(observation, state)
        surface = [(3 * m.dft.ids[..., None] + np.arange(3)).ravel() for m in radiation.monitors.values()]
        centers = np.zeros((op.k, 3))
        centers[:, op.axes[:2]] = op.xyz.mean(axis=1)
        pml_nodes = ()
        parts = _planar_parts
    else:
        waveforms = {w.ID: w for w in medium.waveforms}
        sources = point_sources(op, children, waveforms, dt)
        pml_nodes = pml.node_ids
        for source in sources:
            source.check_pml(op, pml_nodes)
        incident = bind_plane_waves(children, op, backend, state, waveforms, dt, steps * dt, pml_nodes=pml_nodes)
        monitors = FieldMonitors(op, observation, state, children, dt, steps, directory, pml_nodes=pml_nodes)
        radiation = NativeNTFF(
            op,
            children,
            dt,
            steps,
            incident,
            pml_nodes=pml_nodes,
            waveforms=waveforms,
            incident_floor_db=medium.rcs_incident_floor_db,
            nthreads=backend.threads,
        )
        surface = [m.indices for m in radiation.monitors.values()]
        surface.extend(v.indices for v in monitors.volumes)
        centers = op.xyz.mean(axis=1)
        parts = _volume_parts

    absorption = bind_absorption(op, children, medium, incident, dt, pml_nodes=pml_nodes)
    observed = np.unique(
        np.concatenate(
            [
                observation.indices,
                *surface,
                *(a.indices for a in absorption),
            ]
        )
    )
    owned = partition(centers, dims)
    owner = np.empty(op.k, dtype=np.int32)
    for rank, ids in enumerate(owned):
        owner[ids] = rank
    times = np.arange(steps - 1)[:, None] * dt + np.asarray(RK_C) * dt
    rows = list(_load_rows(op, sources, times, planar))
    data, order = [], []
    for rank, (local, recv, send, layer, remap) in enumerate(parts(op, pml, owned, owner)):

        def active(ids):
            return owner[ids // (op.n * fields.shape[2])] == rank

        loads = []
        for ids, values, signal in rows:
            mask = active(ids)
            if mask.any():
                loads.append((remap(ids[mask]), values[mask], signal))
        selected = observed[active(observed)]
        order.append(selected)
        data.append(
            SimpleNamespace(
                op=local,
                dt=dt,
                steps=steps,
                threads=backend.threads,
                loads=loads,
                sheets=_sheet_rows(incident, planar, active, remap),
                planar=planar,
                pml=layer,
                send=send,
                recv=recv,
                observed=remap(selected),
                observe=bool(len(observed)),
                full=set(monitors.snapshots) | {steps - 1},
            )
        )

    group = h5["dgtd"]
    name = "Metal+OpenMP" if hybrid else {"cpu": "OpenMP", "cuda": "CUDA", "metal": "Metal"}[solver]
    group.attrs.update(integration_dt=dt, backend=f"MPI+{name}")
    meta = group.create_group("mpi")
    meta.attrs.update(ranks=comm.size, partitions=dims, partitioning="balanced centroid cuts")
    meta["element_rank"] = owner
    halo = np.asarray([sum(map(len, p.recv.values())) for p in data])
    meta["halo_values"] = halo if planar else halo * 6
    elements, entries = np.concatenate(owned), np.concatenate(order)
    dtype = np.float32 if solver == "metal" and not hybrid else np.float64
    sparse = np.empty(len(entries), dtype)
    full = np.empty(op.size, dtype)
    counts = [len(part) for part in order]
    volumes = [p.op.volume for p in data]

    def sample(index, all_fields):
        if all_fields:
            fields[elements] = full.reshape(fields.shape)
        else:
            state[entries] = sparse
        monitors.sample(fields, index)
        if planar:
            radiation.sample(fields, index)
        elif radiation.active:
            radiation.record(fields, index * dt)
        for request in absorption:
            request.sample(fields, index)

        if advance_progress is not None:
            advance_progress()

    diagnostics.observations(
        monitors, None, None, dipoles=len(sources.loads if planar else sources),
        waves=len(incident), ports=0, terminals=0, surfaces=len(radiation.monitors),
    )
    start = perf_counter()
    with diagnostics.progress(steps) as advance_progress:
        devices = _solve(comm, data, sample, (sparse, counts), (full, volumes), device_backend)
    if devices is not None:
        meta.attrs[f"{solver}_device_ids"] = devices
    group.attrs["time_loop_seconds"] = perf_counter() - start
    if not np.isfinite(fields).all():
        raise FloatingPointError("Nonfinite field in distributed DGTD solution")
    if planar:
        group.attrs["field_energy_J_per_m"] = op.energy(fields)
        sources.write(group)
        radiation.write(h5, steps)
    else:
        for index, source in enumerate(sources, 1):
            source.write(group, index)
        radiation.write(h5)
    monitors.write(h5, steps)
    for request in absorption:
        request.write(h5, steps)
    if medium.study is not None:
        from .study import write_case

        write_case(medium.study, children, h5, config.sim_config.current_model, {})
    group.create_dataset("final_fields", data=fields, dtype=dtype, compression="gzip", shuffle=True)


def _sheet_drive(sheets, rhs, time):
    for ids, reference, matrix, delay, field in sheets:
        values = PlaneWave.amplitude(reference, time - delay)
        if field is not None:
            values = (values[..., None] * field).ravel()
        rhs[ids] += matrix @ values


def _solve(comm, data=None, sample=None, sparse=None, full=None, backend=None):
    from .standalone import cuda_backend

    part = comm.scatter(data, root=0)
    if data is not None:
        data.clear()  # Rank zero no longer needs the other ranks' operator blocks.
    integrate = partial(_integrate, comm, part, sample, sparse, full)
    solver = _solver()
    if solver in ("cuda", "metal"):
        model_config = config.get_model_config()
        devices = comm.gather(model_config.device["deviceID"], root=0)
        if backend is not None:
            integrate(backend)
        elif solver == "cuda":
            with cuda_backend(part.op, model_config) as worker:
                integrate(worker)
        else:
            from .metal import Metal

            worker = Metal.standalone(part.op, model_config.device["dev"])
            try:
                if config.sim_config.general.get("metal_fp64"):
                    from .metal_mixed import HybridMetal

                    integrate(HybridMetal(worker, part.threads))
                else:
                    integrate(worker)
            finally:
                worker.queue.drain()
                worker._mapped.clear()
        return devices
    integrate(OpenMP(part.threads))


def _integrate(comm, part, sample, sparse, full, backend):
    """Integrate local fields with the same low-storage RK4 stages as one rank."""
    from mpi4py import MPI

    device = not isinstance(backend, OpenMP)
    op = part.op
    width = 1 if part.planar else 6
    size = op.matrix.shape[1] if part.planar else len(op.face_medium) * op.n * width
    traces = backend.zeros(size)
    state = traces[: op.size]
    residual, rhs = backend.zeros(op.size), backend.zeros(op.size)
    update = backend.integrator(state, residual, rhs)
    if device:
        from .cuda_distributed import Transfers, bind_sources

        transfers = Transfers(backend, traces, part, width)
        inject = bind_sources(backend, part, rhs)
    else:
        host = traces.reshape(-1, width)

        def inject(i, stage, time):
            if not part.planar:
                _sheet_drive(part.sheets, rhs, time)
            for indices, weights, signal in part.loads:
                rhs[indices] += signal[i, stage] * weights

    pml = None
    if part.planar and device:
        evaluate = backend.matrix(op.matrix, traces, rhs)

        def stage_rhs(stage, time, a, b):
            evaluate()
    elif part.planar:
        matrix = op.matrix
        drive = backend.zeros(op.size)
        if config.sim_config.general.get("metal_fp64"):
            evaluate = backend.matrix(matrix, traces, rhs, bias=drive)
        else:
            evaluate = partial(
                backend.kernels.planar_rhs,
                part.threads,
                matrix.indptr,
                matrix.indices,
                matrix.data,
                traces,
                drive,
                rhs,
            )

        def stage_rhs(stage, time, a, b):
            if part.sheets:
                drive.fill(0)
                _sheet_drive(part.sheets, drive, time)
                drive[: op.volume] *= op.inverse
            evaluate()
    else:
        flux = None if hasattr(backend, "fused_affine") else backend.zeros(op.k * 4 * op.nf * 6)
        maxwell = backend.maxwell(op, traces, backend.zeros(1), flux, rhs)
        bulk = op.bulk.bind(backend, op, state, rhs)
        if part.pml is not None:
            layer, operators = part.pml
            pml = layer.bind(backend, state, rhs, operators=operators)

        def stage_rhs(stage, time, a, b):
            maxwell(stage)
            if pml is not None:
                pml(a, b, part.dt)
            bulk.stage(a, b, part.dt)

    # Reuse contiguous peer buffers. Distinct faces can read the same trace node.
    incoming = {r: np.empty((len(ids), width), state.dtype) for r, ids in part.recv.items()}
    outgoing = {r: np.empty((len(ids), width), state.dtype) for r, ids in part.send.items()}

    def exchange():
        requests = [comm.Irecv(buf, source=peer) for peer, buf in incoming.items()]
        for peer, buf in outgoing.items():
            if device:
                transfers.pack(peer, buf)
            else:
                np.take(host, part.send[peer], axis=0, out=buf)
            requests.append(comm.Isend(buf, dest=peer))
        MPI.Request.Waitall(requests)
        for peer, buf in incoming.items():
            if device:
                transfers.unpack(peer, buf)
            else:
                host[part.recv[peer]] = buf

    scalar = MPI.FLOAT if state.dtype == np.float32 else MPI.DOUBLE
    sparse_output = None if sparse is None else [sparse[0], sparse[1], scalar]
    full_output = None if full is None else [full[0], full[1], scalar]
    for i in range(part.steps):
        all_fields = i in part.full
        if all_fields:
            volume = state[: op.volume]
            comm.Gatherv(volume.get() if device else volume, full_output, root=0)
        elif part.observe:
            values = transfers.observe() if device else state[part.observed]
            comm.Gatherv(values, sparse_output, root=0)
        if sample is not None:
            sample(i, all_fields)
        if i + 1 == part.steps:
            break
        for stage, (a, b, c) in enumerate(zip(RK_A, RK_B, RK_C)):
            exchange()
            time = i * part.dt + c * part.dt
            stage_rhs(stage, time, a, b)
            inject(i, stage, time)
            update(a, b, part.dt)
        if op.history_size:
            # The final call commits only local fitted-wall memory.
            maxwell(len(RK_C))
