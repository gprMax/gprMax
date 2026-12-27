"""Dyadic local time stepping for standalone and Yee-coupled DG Maxwell operators."""

from functools import partial

import numpy as np
from scipy.linalg import eigvalsh

from .hp import bind_projection


def _trace_bound(ref, scales):
    """Upper bound on the face mass relative to the volume mass for each tet.

    Sort the four nonnegative face factors in decreasing order. The weighted
    trace mass is a sum of nested face subsets, with weights s_i - s_{i+1}.
    A permutation of the reference vertices leaves the spectrum of each
    subset unchanged. Four tiny eigenproblems therefore suffice for any mesh.
    """
    mass = np.zeros_like(ref.mass)
    peaks = []
    for nodes in ref.faces:
        mass[np.ix_(nodes, nodes)] += ref.triangle.mass
        peaks.append(eigvalsh(mass, ref.mass)[-1])
    return np.sort(scales, axis=1)[:, ::-1] @ np.diff(peaks, prepend=0.0)


def terminal_rates(op, children):
    """Estimate explicit gap loading on the tetrahedra participating in each gap."""
    from gprMax.user_objects import cmds_multiuse as multi

    from .native_networks import network_models, network_modes
    from .native_ports import _terminal_rows

    rate = np.zeros(op.k)
    models = network_models(obj for obj in children if isinstance(obj, multi.RationalNetwork))
    for obj in children:
        if isinstance(obj, (multi.VoltageSource, multi.TransmissionLine)) and obj.resistance > 0:
            elements, _, _, _, beta = _terminal_rows(op, obj)
            rate[elements] += beta / obj.resistance
        elif isinstance(obj, multi.MagneticFrillSource):
            from .frill import aperture

            elements, _, _, _, beta = aperture(op, obj).rows
            rate[elements] += beta / obj.zcoax
        elif isinstance(obj, multi.NetworkTerminal):
            if obj.network_id not in models:
                raise ValueError(f"Unknown DGTD rational network {obj.network_id!r}")
            elements, _, _, _, beta = _terminal_rows(op, obj)
            rate[elements] += np.max(np.abs(network_modes(models[obj.network_id], beta)))
    if not np.isfinite(rate).all():
        raise ValueError("Nonfinite DGTD terminal or network response rate")
    return rate


def _physical_trace_bound(op):
    peak = _trace_bound(op.ref, op.faces[:, :, 3])
    hp = getattr(op, "hp", None)
    if hp is not None and hp.active:
        from .reference import ReferenceTet

        for degree in np.unique(hp.orders):
            if degree < op.spec.order:
                group = np.flatnonzero(hp.orders == degree)
                peak[group] = _trace_bound(ReferenceTet(int(degree)), op.faces[group, :, 3])
    if getattr(op, "curved", None) is not None:
        cells = op.curved.ids
        peak[cells] = np.maximum(peak[cells], op.curved.trace_peak)
    return peak


def rk_step_limit(op, children):
    """Share the RK stability allowance between the wave and the local load."""
    from .vector_port import backing_profile

    peak, _ = backing_profile(op, children)
    limit = min(op.dt_limit, 1 / peak.max()) if peak.any() else op.dt_limit
    load = terminal_rates(op, children)
    active = load > 0
    if not np.any(active):
        return limit
    return min(limit, 1 / (1 / op.dt_limits[active] + load[active] / 2.5).max())


def ab_step_limits(op, children, pml=None):
    """Share the AB3 stability interval across local sources of damping."""
    from .native_pml import AB_DAMPING_LIMIT
    from .vector_port import backing_profile

    peak, _ = backing_profile(op, children)
    if pml is not None:
        peak += pml.peak
    speed = np.sqrt(op.medium[:, 0] * op.medium[:, 1])
    rate = speed * _physical_trace_bound(op)
    rate += op.medium[:, 2:4].max(axis=1) + op.bulk.rate
    rate += terminal_rates(op, children) + peak
    # AB3 reaches -6/11 on the negative real axis. A slow tetrahedron
    # can violate this even when its trace and PML pass separate checks.
    limits = np.minimum(op.dt_limits, 0.5 / rate)
    active = peak > 0
    limits[active] = np.minimum(limits[active], AB_DAMPING_LIMIT / peak[active])
    return limits


def _components(nodes, width):
    return (nodes[:, None] * width + np.arange(width, dtype=np.int32)).ravel()


class TierMaxwell:
    """Bind the normal DG flux and curl to a subset of output tetrahedra."""

    def __init__(self, backend, op, flux, rhs, wall_storage):
        self.backend, self.op = backend, op
        self.flux, self.rhs, self.wall_storage = flux, rhs, wall_storage
        self.mapped = op.curved is not None or getattr(backend, "mapped_affine", False)
        if flux is not None and not self.mapped:
            self.faces = tuple(map(backend.buffer, (op.ref.faces, op.plus, op.faces)))
            self.medium = backend.buffer(op.medium)
            self.wall = backend.buffer(op.wall)
            self.volume = tuple(map(backend.buffer, (op.ref.derivative, op.ref.lift, op.inverse)))

    def bind(self, group, fields, trace, dt, history=None):
        backend, op = self.backend, self.op
        if self.mapped:
            from .mapped import mapped_maxwell

            return [
                mapped_maxwell(
                    backend,
                    op,
                    fields,
                    trace,
                    self.rhs,
                    self.flux,
                    self.wall_storage,
                    group,
                    dt,
                    history,
                )
            ]
        elem = backend.buffer(group)
        if self.flux is None:
            return [
                backend.tiled_maxwell(op, fields, trace, self.rhs, self.wall_storage, elements=elem)
            ]
        # Only the AB dynamic-wall path reads these histories.
        if history is None:
            history = (fields, fields, fields)
        coeff = backend.buffer(op.ab_wall_coefficients(dt))
        faces = backend.ab_kernel(
            "ab_faces",
            len(group) * 4 * op.nf,
            "ii" + "P" * 15,
            op.n,
            op.nf,
            elem,
            *self.faces,
            self.medium,
            self.wall,
            coeff,
            fields,
            trace,
            self.flux,
            *self.wall_storage,
            *history,
        )
        volume = backend.ab_kernel(
            "ab_volume",
            len(group) * op.n,
            "ii" + "P" * 8,
            op.n,
            op.nf,
            elem,
            *self.volume,
            self.medium,
            fields,
            self.flux,
            self.rhs,
        )
        return [faces, volume]


def backing_jump_limit(op, fast):
    """Bound the local explicit midpoint jump damping on either type of feed."""
    if not fast.any():
        return np.inf
    speed = np.sqrt(op.medium[fast, 0] * op.medium[fast, 1])
    # Explicit midpoint reaches -2 on the real axis. Leave a margin for
    # the simultaneous curl and coordinate stretch on thin P1 elements.
    return 1.8 / (speed * _physical_trace_bound(op)[fast]).max()


def dyadic_strides(limits, dt, max_stride):
    """Choose the largest allowed power-of-two multiple of the fine step."""
    strides = np.ones(len(limits), dtype=np.uint8)
    stride = 2
    while stride <= max_stride:
        strides[limits >= stride * dt] = stride
        stride *= 2
    return strides


def verlet_strides(op, dt, *, fast=None, objects=(), max_stride=8):
    """Split electric columns. A lossy magnetic row must belong to just one group."""
    from .native_ports import _terminal_rows
    from .plane_wave import PLANE_WAVES, interface_faces

    strides = dyadic_strides(op.dt_limits, dt, max_stride)
    loss = (op.medium[:, 3] > 0) | (op.wall[:, :, 0] > 0).any(axis=1)
    if fast is not None:
        loss |= fast
    # The PML filters the complete curl. Keep every column contributing
    # to one of its magnetic rows on the same clock.
    strides[loss] = 1
    adjacent = op.plus[loss, :, 0]
    strides[adjacent[adjacent >= 0] // op.n] = 1
    for obj in objects:
        if type(obj).__name__ in ("VoltageSource", "TransmissionLine", "NetworkTerminal"):
            strides[_terminal_rows(op, obj)[0]] = 1
        elif isinstance(obj, PLANE_WAVES):
            strides[interface_faces(op, obj)[0]] = 1
    if np.all(strides > 1):
        # Only the Yee edge step is limiting. Avoid creating an empty DG tier.
        strides.fill(1)
    return strides


def _restrict(backend, op, group, state, restricted):
    """Mask E inputs to one tier, retaining the local H for magnetic damping."""
    return backend.ab_kernel(
        "verlet_restrict",
        len(group) * op.n * 6,
        "iPPP",
        op.n * 6,
        backend.buffer(group),
        state,
        restricted,
    )


def _shear(backend, op, group, state, rhs, offset, dt):
    return backend.ab_kernel(
        "verlet_indexed",
        len(group) * op.n * 3,
        "iPPPid",
        op.n,
        backend.buffer(group),
        state,
        rhs,
        offset,
        dt,
    )


def nested_verlet(backend, op, strides, state, rhs, trace, flux, dt, runtime):
    """Recursively sandwich each slower Verlet step between two faster blocks.

    Centered Faraday depends only on E and Ampere only on H, apart from
    local material terms. Restricting the electric columns of Faraday and
    the corresponding rows of Ampere preserves their power adjointness.
    """
    split_curl = None if runtime.backing else getattr(backend, "verlet_curl", None)
    if split_curl:
        curl = split_curl(op, state, trace, rhs, strides)
    else:
        curl = TierMaxwell(backend, op, flux, rhs, [backend.zeros(1) for _ in range(2)])
    steps = {}
    for stride in map(int, np.unique(strides)):
        h = stride * dt
        active = strides == stride
        # The lift from this E group also updates H across every shared face.
        adjacent = op.plus[active, :, 0]
        touched = active.copy()
        touched[adjacent[adjacent >= 0] // op.n] = True
        if stride == 1:
            # The shared Yee E columns drive boundary H even where the
            # element's own electric polynomial belongs to the slow tier.
            touched[np.asarray(op.yee)[:, 0]] = True
        e_ids = np.flatnonzero(active).astype(np.int32)
        h_ids = np.flatnonzero(touched).astype(np.int32)
        electric, magnetic, histories = op.bulk.bind_verlet(
            backend,
            op,
            state,
            rhs,
            h,
            active=(active, touched),
            backing=runtime.backing if stride == 1 else None,
            terminals=runtime.terminals if stride == 1 else None,
        )
        runtime.histories.extend(histories)
        faraday = []
        if not split_curl:
            restricted = backend.zeros(op.size)
            # A slow lift can touch a boundary tet from inside, but the Yee
            # electric trace belongs exclusively to the fast group.
            boundary = trace if stride == 1 else backend.zeros(trace.size)
            faraday.append(_restrict(backend, op, e_ids, state, restricted))
        if stride == 1:
            faraday.append(runtime.drive)
        if split_curl:
            magnetic_curl, ampere = curl.bind(e_ids, h_ids, stride)
            faraday.extend(magnetic_curl)
        else:
            faraday.extend(curl.bind(h_ids, restricted, boundary, h))
            ampere = curl.bind(e_ids, state, boundary, h)
        if stride == 1 and runtime.sources:
            faraday.append(runtime.sources.magnetic)
        # Element-wise mass projection commutes with the E and H masks.
        # Restrict each driven curl before the local material solves.
        project = bind_projection(backend, op, rhs, 6, elements=h_ids)
        if project:
            faraday.append(project)
        faraday.extend(magnetic)
        if stride == 1:
            faraday.extend(wall.apply for wall in runtime.walls)
        kick = [_shear(backend, op, h_ids, state, rhs, 3, h / 2)]
        if stride == 1:
            faraday.append(runtime.fast_faraday)
            kick.append(runtime.kick_h)
            ampere.extend((runtime.return_current, runtime.fast_ampere, runtime.edge_update))
            if runtime.sources:
                ampere.append(runtime.sources.electric)
        project = bind_projection(backend, op, rhs, 6, elements=e_ids)
        if project:
            ampere.append(project)
        ampere.extend(electric)
        if stride == 1 and runtime.terminals:
            ampere.append(runtime.terminals.step)
        ampere.append(_shear(backend, op, e_ids, state, rhs, 0, h))
        steps[stride] = faraday, kick, ampere

    # Keep the outer half kicks separate so adjacent blocks can share a
    # magnetic rate. Even an empty intermediate level doubles the duration.
    rate, kick, center = steps[1]
    outer = rate + kick
    stride = 2
    while stride <= max(steps):
        middle = []
        if stride in steps:
            faraday, kick_h, ampere = steps[stride]
            half = faraday + kick_h
            middle = half + ampere + half
        center = center + outer + middle + outer + center
        stride *= 2
    return rate, kick, center


def _trace_pairs(op, strides, groups):
    """Yield only the donor field components needed across each pair of levels."""
    if len(groups) == 1:
        return
    for receiver in groups:
        neighbors = op.plus[strides == receiver].ravel()
        nodes = neighbors[neighbors >= 0]
        donor_steps = strides[nodes // op.n]
        for donor in groups:
            if donor != receiver:
                shared = np.unique(nodes[donor_steps == donor])
                if shared.size:
                    yield donor, receiver, _components(shared, 6)


class ABStepper:
    """Batch operations on resident buffers. Only shared face traces cross time tiers."""

    def __init__(
        self,
        backend,
        op,
        plan,
        state,
        rhs,
        trace,
        flux,
        wall_storage,
        *,
        mixed_fields=None,
        packed=None,
    ):
        self.dt = plan.dt
        self.steps = plan.steps
        self.startup_ticks_done = 0
        self.span = int(plan.strides.max())
        if self.steps % self.span:
            raise ValueError("DGTD output interval must contain whole local steps")
        self.startup_ticks = 2 * self.span
        self.after_fast_step = None
        self.save_history = {}

        self.mean = backend.zeros(state.size)
        bind = backend.ab_kernel
        mixed = None
        if packed is not None:
            packed_predict, packed_tier = packed.ab(self.mean)
            history = None
        elif mixed_fields is None:
            past1, past2 = backend.zeros(state.size), backend.zeros(state.size)
            history = (state, past1, past2)
        else:
            from .precision import MixedTierHistory

            mixed = MixedTierHistory(backend, mixed_fields, state, rhs, self.mean, op.history_size)
            history = mixed.wall_history

        def predictor(indices, ratio=1):
            if packed is not None:
                return packed_predict(indices, ratio)
            if mixed is not None:
                return mixed.predictor(indices, ratio)
            return bind(
                "ab_mean", indices.size, "PPPPPii", indices, state, past1, past2, self.mean, ratio
            )

        maxwell = TierMaxwell(backend, op, flux, rhs, wall_storage)
        self.groups = {}
        for stride in map(int, np.unique(plan.strides)):
            group = np.flatnonzero(plan.strides == stride).astype(np.int32)
            actions = maxwell.bind(group, self.mean, trace, stride * self.dt, history=history)
            if packed is not None:
                predict, advance = packed_tier(group)
            elif mixed is not None:
                dofs = backend.buffer(_components(group, 6 * op.n))
                predict, advance = mixed.predictor(dofs), mixed.advance(dofs)
            elif hasattr(backend, "ab_tier"):
                predict, advance = backend.ab_tier(op, group, state, past1, past2, self.mean, rhs)
            else:
                dofs = backend.buffer(_components(group, 6 * op.n))
                predict = predictor(dofs)
                advance = bind("ab_advance", dofs.size, "PPPPPd", dofs, state, past1, past2, rhs)
            self.save_history[stride] = partial(advance, 0.0)
            # Consumers append body forces and material rates after this
            # constructor. Project their sum just before the field update.
            advance_project = (
                None if packed is not None else bind_projection(backend, op, rhs, 6, elements=group)
            )
            if advance_project is not None:

                def projected(dt, project=advance_project, update=advance):
                    project()
                    update(dt)

                advance = projected
            self.groups[stride] = predict, actions, advance

        # A trace node may feed several neighbors at different rates.
        # Give each pair of rates a separate register. Only restore it to
        # the shared mean buffer when that particular receiver is due.
        phase_actions = {s: [] for s in self.groups}
        publish = {s: [] for s in self.groups}
        for donor, receiver, ids in _trace_pairs(op, plan.strides, self.groups):
            indices = backend.buffer(ids)
            if donor > receiver:
                ratio = donor // receiver
                phase_actions[receiver].append((ratio, predictor(indices, ratio)))
            else:
                ratio = receiver // donor
                register = bind(
                    "ab_register",
                    len(ids),
                    "PPPii",
                    indices,
                    self.mean,
                    backend.zeros(len(ids)),
                    ratio,
                )
                phase_actions[donor].append((ratio, register))
                publish[receiver].append(partial(register, ratio))

        # At a shared endpoint finish the shorter intervals first. A
        # coarse donor then still has its old history during every fine
        # prediction, and all fine integrals are ready for the coarse RHS.
        self.schedule = []
        for tick in range(1, self.span + 1):
            for stride, (predict, actions, advance) in self.groups.items():
                if tick % stride:
                    continue
                interval = tick // stride - 1
                prepare = [partial(predict, 0), *publish[stride]]
                for ratio, action in phase_actions[stride]:
                    prepare.append(partial(action, interval % ratio))
                self.schedule.append(
                    (prepare, actions, partial(advance, stride * self.dt), stride == 1)
                )

    @property
    def started(self):
        return self.startup_ticks_done >= self.startup_ticks

    def startup(self, rk_tick):
        remaining = self.steps
        while remaining and self.startup_ticks_done < self.startup_ticks:
            for stride, save in self.save_history.items():
                if self.startup_ticks_done % stride == 0:
                    save()
            rk_tick()
            if self.after_fast_step:
                self.after_fast_step()
            self.startup_ticks_done += 1
            remaining -= 1
        return remaining

    def half_step(self, rk_tick):
        remaining = self.startup(rk_tick)
        for _ in range(remaining // self.span):
            for prepare, actions, advance, fine in self.schedule:
                for action in prepare:
                    action()
                for action in actions:
                    action()
                advance()
                if fine and self.after_fast_step:
                    self.after_fast_step()
