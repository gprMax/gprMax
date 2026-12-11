"""Unsplit, Cartesian coordinate-stretched PML on collocated Maxwell nodes."""

from functools import partial

import numpy as np

from .backends import CUDA

CUBIC_DAMPING = -2 * np.log(1e-6)


def axial_step_limit(width, medium):
    """Explicit RK bound for the maximum cubic damping at a guide's end cap."""
    speed = np.sqrt(medium[:, 0] * medium[:, 1]).max()
    return width / (CUBIC_DAMPING * speed)


def cubic_damping_rates(op, thickness, elements=None):
    """Directional nodal damping for a Cartesian UPML."""
    thickness = np.asarray(thickness, dtype=float).reshape(2, 3)
    cells = slice(0, op.physical_count) if elements is None else elements
    selected = op.xyz[cells]
    lower, upper = selected.min(axis=(0, 1)), selected.max(axis=(0, 1))
    if np.any(thickness.sum(axis=0) >= upper - lower):
        raise ValueError("Opposite DGTD absorbing layers must leave a positive interior width")
    if not thickness.any():
        return None
    xyz = op.ref.nodes @ op.xyz
    rates = np.zeros_like(xyz)
    media = op.medium[cells]
    speed = np.sqrt(media[:, 0] * media[:, 1]).max()
    # The integral of each cubic profile is dmax * width / 4.
    for axis in range(3):
        for distance, width in (
            (xyz[:, :, axis] - lower[axis], thickness[0, axis]),
            (upper[axis] - xyz[:, :, axis], thickness[1, axis]),
        ):
            if width:
                grade = np.clip(1 - distance / width, 0.0, 1.0) ** 3
                rates[:, :, axis] += CUBIC_DAMPING * speed / width * grade
    if elements is None:
        rates[op.physical_count :] = 0
    else:
        rates[~np.isin(np.arange(op.k), elements)] = 0
    return rates


class NativePML:
    """Apply the uniaxial constitutive tensor to the complete DG curl, including its lift.

    With s_i = 1 + d_i/s, the inverse constitutive multiplier for component i
    is s_i/(s_j s_k). Thus (s+d_j)(s+d_k)u = (s+d_i)r, where r is the
    lossless DG Maxwell right hand side. E and H obey the same stretch.
    Two first-order filters apply this transfer function to the unattenuated
    curl before the directional mass, conductivity and polarization updates.
    """

    def __init__(self, op, thickness, elements=None):
        self.thickness = np.asarray(thickness, dtype=float).reshape(2, 3)
        self.dt_limit = np.inf
        self.ab_dt_limits = np.full(op.k, np.inf)
        self.node_ids = np.empty(0, dtype=np.int32)
        rates = cubic_damping_rates(op, self.thickness, elements)
        if rates is None:
            return
        active = np.any(rates > 0, axis=2)
        self.node_ids = np.flatnonzero(active).astype(np.int32)
        if 12 * len(self.node_ids) > np.iinfo(np.int32).max:
            raise ValueError("The DGTD PML history exceeds the kernel index range")
        self.rates = np.ascontiguousarray(rates[active])
        self.rk_rates = np.column_stack((self.rates, op.medium[self.node_ids // op.n, 2:4]))
        self.dt_limit = 1.0 / self.rates.max()
        peak = rates.max(axis=(1, 2))
        np.divide(0.35, peak, out=self.ab_dt_limits, where=peak > 0)

    def bind(self, backend, state, rhs):
        if not len(self.node_ids):
            return None
        count = len(self.node_ids) * 6
        self.q = q = backend.zeros(2 * count)
        residual = backend.zeros(2 * count)
        if isinstance(backend, CUDA):
            return backend.ab_kernel(
                "native_pml",
                count,
                "PPPPPPddd",
                backend.buffer(self.node_ids),
                backend.buffer(self.rk_rates),
                state,
                rhs,
                q,
                residual,
            )
        return backend.ab_kernel(
            "native_pml", count, "", self.node_ids, self.rk_rates.ravel(), state, rhs, q, residual
        )

    def bind_ab(self, backend, op, stepper, plan, rhs):
        if not len(self.node_ids):
            return
        nodes, rates = backend.buffer(self.node_ids), backend.buffer(self.rk_rates)
        q1, q2 = backend.zeros(self.q.size), backend.zeros(self.q.size)
        for stride, (_, actions, _) in stepper.groups.items():
            rows = np.flatnonzero(plan.strides[self.node_ids // op.n] == stride)
            if not len(rows):
                continue
            ids = backend.buffer((6 * rows[:, None] + np.arange(6)).astype(np.int32))
            histories = backend.buffer((12 * rows[:, None] + np.arange(12)).astype(np.int32))
            save = backend.ab_kernel(
                "ab_advance", histories.size, "PPPPPd", histories, self.q, q1, q2, self.q
            )
            field_save = stepper.save_history[stride]

            def save_arrays(field_save=field_save, save=save):
                field_save()
                save(0.0)

            stepper.save_history[stride] = save_arrays
            correct = backend.ab_kernel(
                "native_ab_pml",
                ids.size,
                "P" * 8 + "d",
                ids,
                nodes,
                rates,
                stepper.mean,
                rhs,
                self.q,
                q1,
                q2,
            )
            actions.append(partial(correct, stride * plan.dt))
