"""Two-rate time integration for standalone and Yee-coupled DG Maxwell operators."""

from functools import partial

import numpy as np
from scipy.linalg import eigvalsh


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
        elif isinstance(obj, multi.NetworkTerminal):
            if obj.network_id not in models:
                raise ValueError(f"Unknown DGTD rational network {obj.network_id!r}")
            elements, _, _, _, beta = _terminal_rows(op, obj)
            rate[elements] += np.max(np.abs(network_modes(models[obj.network_id], beta)))
    if not np.isfinite(rate).all():
        raise ValueError("Nonfinite DGTD terminal or network response rate")
    return rate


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
    rate = speed * _trace_bound(op.ref, op.faces[:, :, 3])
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
        if flux is not None:
            self.faces = tuple(map(backend.buffer, (op.ref.faces, op.plus, op.faces)))
            self.medium = backend.buffer(op.medium)
            self.wall = backend.buffer(op.wall)
            self.volume = tuple(map(backend.buffer, (op.ref.derivative, op.ref.lift, op.inverse)))

    def bind(self, group, fields, trace, dt, history=None):
        backend, op = self.backend, self.op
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
    return 1.8 / (speed * _trace_bound(op.ref, op.faces[fast, :, 3])).max()


def verlet_strides(op, dt, *, fast=None, objects=()):
    """Split electric columns. A lossy magnetic row must belong to just one group."""
    from .native_ports import _terminal_rows
    from .plane_wave import PLANE_WAVES, interface_faces

    strides = np.where(op.dt_limits >= 2 * dt, 2, 1).astype(np.uint8)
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
    if np.all(strides == 2):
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
    """Compose F(h) S(2h) F(h) on the same magnetic field.

    Centered Faraday depends only on E and Ampere only on H, apart from
    local material terms. Restricting the electric columns of Faraday and
    the corresponding rows of Ampere preserves their power adjointness.
    """
    curl = TierMaxwell(backend, op, flux, rhs, [backend.zeros(1) for _ in range(2)])
    steps = []
    for stride in (1, 2):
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
        restricted = backend.zeros(op.size)
        # A slow lift can touch a boundary tet from inside, but the Yee
        # electric trace belongs exclusively to the fast group.
        boundary = trace if stride == 1 else backend.zeros(trace.size)
        faraday = [_restrict(backend, op, e_ids, state, restricted)]
        if stride == 1:
            faraday.append(runtime.drive)
        faraday.extend(curl.bind(h_ids, restricted, boundary, h))
        if stride == 1 and runtime.sources:
            faraday.append(runtime.sources.magnetic)
        faraday.extend(magnetic)
        if stride == 1:
            faraday.extend(wall.apply for wall in runtime.walls)
        kick = [_shear(backend, op, h_ids, state, rhs, 3, h / 2)]
        ampere = curl.bind(e_ids, state, boundary, h)
        if stride == 1:
            faraday.append(runtime.fast_faraday)
            kick.append(runtime.kick_h)
            ampere.extend((runtime.return_current, runtime.fast_ampere, runtime.edge_update))
            if runtime.sources:
                ampere.append(runtime.sources.electric)
        ampere.extend(electric)
        if stride == 1 and runtime.terminals:
            ampere.append(runtime.terminals.step)
        ampere.append(_shear(backend, op, e_ids, state, rhs, 0, h))
        steps.append((faraday, kick, ampere))

    # Expose the two outer magnetic half kicks for reuse between pairs.
    rate, kick, electric = steps[0]
    slow_rate, slow_kick, slow_electric = steps[1]
    middle = rate + kick + slow_rate + slow_kick
    reverse = slow_rate + slow_kick + rate + kick
    return rate, kick, electric + middle + slow_electric + reverse + electric


class ABStepper:
    """Batch operations on resident buffers. Only shared face traces cross time tiers."""

    def __init__(self, backend, op, plan, state, rhs, trace, flux, wall_storage):
        self.dt = plan.dt
        self.steps = plan.steps
        self.startup_ticks_done = 0
        self.has_slow = bool(np.any(plan.strides == 2))
        self.startup_ticks = 4 if self.has_slow else 2
        self.after_fast_step = None
        self.save_history = {}

        self.mean, past1, past2 = (backend.zeros(state.size) for _ in range(3))
        bind = backend.ab_kernel

        def predictor(indices):
            return bind("ab_mean", indices.size, "PPPPPi", indices, state, past1, past2, self.mean)

        maxwell = TierMaxwell(backend, op, flux, rhs, wall_storage)
        self.groups = {}
        for stride in (1, 2):
            group = np.flatnonzero(plan.strides == stride).astype(np.int32)
            if not group.size:
                continue
            actions = maxwell.bind(
                group, self.mean, trace, stride * self.dt, history=(state, past1, past2)
            )
            indices = _components(group, 6 * op.n)
            dofs = backend.buffer(indices)
            advance = bind("ab_advance", len(indices), "PPPPPd", dofs, state, past1, past2, rhs)
            self.groups[stride] = predictor(dofs), actions, advance
            self.save_history[stride] = partial(advance, 0.0)

        # Predict only slow trace nodes needed by fast neighbors. The inverse set is
        # the compact register of fine interval means needed by the slow flux.
        self.slow_trace = self.register = None
        if len(self.groups) == 2:

            def external_nodes(stride):
                neighbors = op.plus[plan.strides == stride].ravel()
                nodes = np.unique(neighbors[neighbors >= 0])
                return _components(nodes[plan.strides[nodes // op.n] != stride], 6)

            slow_ids = external_nodes(1)
            if len(slow_ids):
                self.slow_trace = predictor(backend.buffer(slow_ids))
                fast_ids = external_nodes(2)
                self.register = bind(
                    "ab_register",
                    len(fast_ids),
                    "PPPi",
                    backend.buffer(fast_ids),
                    self.mean,
                    backend.zeros(len(fast_ids)),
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
        if not remaining:
            return
        if not self.has_slow:
            predict, actions, advance = self.groups[1]
            for _ in range(remaining):
                predict(0)
                for action in actions:
                    action()
                advance(self.dt)
                if self.after_fast_step:
                    self.after_fast_step()
            return

        slow_mean, slow_rhs, slow_advance = self.groups[2]
        for _ in range(remaining // 2):
            if 1 in self.groups:
                fast_mean, fast_rhs, fast_advance = self.groups[1]
                for phase in (1, 2):
                    fast_mean(0)
                    if self.slow_trace:
                        self.slow_trace(phase)
                    for action in fast_rhs:
                        action()
                    if self.register:
                        self.register(phase - 1)
                    fast_advance(self.dt)
                    if self.after_fast_step:
                        self.after_fast_step()
            # Maxwell's interface flux is linear in both traces. The flux from
            # their interval means is exactly the mean of the two fine fluxes.
            slow_mean(0)
            for action in slow_rhs:
                action()
            slow_advance(2 * self.dt)
