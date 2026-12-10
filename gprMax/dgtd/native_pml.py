"""Unsplit, Cartesian coordinate-stretched PML on collocated Maxwell nodes."""

from functools import partial

import numpy as np

from .backends import CUDA


class NativePML:
    """Apply the uniaxial constitutive tensor to the complete DG curl, including its lift.

    With s_i = 1 + d_i/s, the inverse constitutive multiplier for component i
    is s_i/(s_j s_k). Thus (s+d_j)(s+d_k)u = (s+d_i)r, where r is the
    lossless DG Maxwell right hand side. E and H obey the same stretch.
    We integrate u'=r+q and q'=(d_i-d_j-d_k)r-d_j*d_k*u-(d_j+d_k)q.
    In a one-axis conductive guide the first term of q' uses the raw
    curl r+gamma*u, with gamma the local electric or magnetic loss rate.
    """

    def __init__(self, op, thickness, elements=None):
        self.thickness = np.asarray(thickness, dtype=float).reshape(2, 3)
        selected = op.xyz if elements is None else op.xyz[elements]
        lower, upper = selected.min(axis=(0, 1)), selected.max(axis=(0, 1))
        if np.any(self.thickness.sum(axis=0) >= upper - lower):
            raise ValueError("Opposite DGTD PMLs must leave a positive interior width")
        self.dt_limit = np.inf
        self.ab_dt_limits = np.full(op.k, np.inf)
        self.node_ids = np.empty(0, dtype=np.int32)
        if not self.thickness.any():
            return
        xyz = op.ref.nodes @ op.xyz
        rates = np.zeros_like(xyz)
        speed = np.sqrt(op.medium[:, 0] * op.medium[:, 1])[:, None]
        if elements is not None:
            # One axial coordinate stretch across a heterogeneous guide section.
            speed = np.max(speed[elements])
        # For a normally incident wave the PEC round-trip amplitude target is 1e-6.
        # Integral_0^L d(x) dx = dmax L/4 for a cubic grade.
        for axis in range(3):
            for distance, width in (
                (xyz[:, :, axis] - lower[axis], self.thickness[0, axis]),
                (upper[axis] - xyz[:, :, axis], self.thickness[1, axis]),
            ):
                if width:
                    grade = np.maximum(0, 1 - distance / width) ** 3
                    rates[:, :, axis] += -2 * np.log(1e-6) * speed / width * grade
        if elements is not None:
            rates[~np.isin(np.arange(op.k), elements)] = 0
        active = np.any(rates > 0, axis=2)
        if np.any(op.medium[active.any(axis=1), 2:4]) and (
            elements is None or np.count_nonzero(self.thickness) != 1
        ):
            raise ValueError("Native DGTD Cartesian PML requires lossless material in PML elements")
        self.node_ids = np.flatnonzero(active).astype(np.int32)
        self.rates = np.ascontiguousarray(rates[active])
        self.rk_rates = np.column_stack((self.rates, op.medium[self.node_ids // op.n, 2:4]))
        self.dt_limit = 1.0 / self.rates.max()
        peak = rates.max(axis=(1, 2))
        np.divide(0.35, peak, out=self.ab_dt_limits, where=peak > 0)

    def bind(self, backend, state, rhs):
        if not len(self.node_ids):
            return None
        count = len(self.node_ids) * 6
        self.q = q = backend.zeros(count)
        residual = backend.zeros(count)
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
        return backend.ab_kernel("native_pml", count, "", self.node_ids, self.rk_rates.ravel(), state, rhs, q, residual)

    def bind_ab(self, backend, op, stepper, plan, rhs):
        if not len(self.node_ids):
            return
        nodes, rates = backend.buffer(self.node_ids), backend.buffer(self.rates)
        q1, q2 = backend.zeros(self.q.size), backend.zeros(self.q.size)
        for stride, (_, actions, _) in stepper.groups.items():
            rows = np.flatnonzero(plan.strides[self.node_ids // op.n] == stride)
            if not len(rows):
                continue
            ids = backend.buffer((6 * rows[:, None] + np.arange(6)).astype(np.int32))
            save = backend.ab_kernel("ab_advance", ids.size, "PPPPPd", ids, self.q, q1, q2, self.q)
            field_save = stepper.save_history[stride]

            def save_arrays(field_save=field_save, save=save):
                field_save()
                save(0.0)

            stepper.save_history[stride] = save_arrays
            correct = backend.ab_kernel(
                "native_ab_pml", ids.size, "P" * 8 + "d", ids, nodes, rates, stepper.mean, rhs, self.q, q1, q2
            )
            actions.append(partial(correct, stride * plan.dt))
