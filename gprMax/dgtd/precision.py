"""Mixed field storage for standalone DGTD. All operator data stays in FP64."""

import numpy as np

from .backends import CUDA


def mixed_mode(op):
    """Legacy operators without an explicit storage mode keep native precision."""
    return getattr(getattr(op, "spec", None), "precision", "native") == "mixed"


def mixed_fields(backend, count):
    if hasattr(backend, "mixed_fields"):
        return backend.mixed_fields(count)
    if isinstance(backend, CUDA):
        return backend.gpuarray.zeros(count, dtype=np.float32)
    return np.zeros(count, dtype=np.float32)


def mixed_rk(backend, fields, rhs, working=None):
    """Round fields and CK residuals once at each stage boundary.

    Native FP64-only operators use a synchronized operating buffer. Including
    its value in the update also preserves hard constraints imposed between
    stages. The affine GPU and planar CSR paths read FP32 fields directly.
    """
    if hasattr(backend, "mixed_rk"):
        return backend.mixed_rk(fields, rhs, working)
    residual = mixed_fields(backend, fields.size)
    if isinstance(backend, CUDA):
        return backend.ab_kernel(
            "mixed_rk",
            fields.size,
            "PPPPddd",
            fields,
            residual,
            rhs,
            0 if working is None else working,
        )
    source = fields if working is None else working

    def update(a, b, dt):
        # Keep transient FP64 accumulators bounded for large meshes.
        for begin in range(0, fields.size, 65536):
            rows = slice(begin, begin + 65536)
            increment = dt * rhs[rows] + np.float64(a) * residual[rows]
            fields[rows] = source[rows] + b * increment
            residual[rows] = increment
        if working is not None:
            working[:] = fields

    return update


def mixed_ab(backend, ids, fields, rhs, stride):
    """Preserve FP64 rates while integrating each donor's AB3 polynomial."""
    if hasattr(backend, "mixed_ab"):
        return backend.mixed_ab(ids, fields, rhs, stride)
    if isinstance(backend, CUDA):
        return backend.ab_kernel(
            "mixed_planar_ab",
            len(ids),
            "PPPPPiid",
            backend.buffer(ids),
            fields,
            rhs,
            backend.zeros(len(ids)),
            backend.zeros(len(ids)),
            stride,
        )
    previous, older = np.zeros_like(rhs), np.zeros_like(rhs)

    def update(phase, dt):
        t = (phase + 0.5) / stride
        t2 = (phase * (phase + 1) + 1 / 3) / stride**2
        rate = rhs + t * (rhs - previous) + 0.5 * (t2 + t) * (rhs - 2 * previous + older)
        fields[ids] = fields[ids] + dt * rate
        if phase == stride - 1:
            older[:] = previous
            previous[:] = rhs

    return update


def mixed_volume(backend, op, medium, children, pml, rhs, h5):
    """Select direct FP32 GPU tetrahedral loads where all consumers allow them.

    The mapped and dynamic wall kernels, ADE, PML, terminal and radiation
    operators all share the full-precision field view in the general case.
    """
    from gprMax.user_objects import cmds_multiuse as multi

    from .plane_wave import PLANE_WAVES
    from .user_objects import native_objects

    # Opt into the direct path only for consumers that read the state
    # through mixed CSR, or inject into the double-precision rate exclusively.
    supported = (multi.HertzianDipole, multi.MagneticDipole, multi.Rx, multi.RxArray, *PLANE_WAVES)
    needs_double = set(native_objects()).difference(supported)
    fields = mixed_fields(backend, op.size)
    direct = (
        (isinstance(backend, CUDA) or getattr(backend, "direct_mixed_fields", False))
        and op.curved is None
        and not op.history_size
        and not op.bulk.blocks
        and not len(pml.node_ids)
        and not getattr(medium, "convergence", None)
        and not getattr(medium, "pilot", None)
        and not any(type(o) in needs_double for o in children)
    )
    working = None if direct else backend.zeros(op.size)
    if h5 is not None and "dgtd" in h5:
        h5["dgtd"].attrs["mixed_operator_buffer"] = "none" if direct else "double"
    return fields if direct else working, mixed_rk(backend, fields, rhs, working), fields


class MixedTierHistory:
    """FP32 donor fields with FP64 interpolation and flux registers.

    Dynamic wall kernels consume all three time levels in double precision.
    In that case retain their FP64 histories instead of silently changing the
    convolution law.
    """

    def __init__(self, backend, fields, state, rhs, mean, dynamic):
        self.backend = backend
        self.fields, self.state = fields, state
        self.rhs, self.mean = rhs, mean
        self.dynamic = bool(dynamic)
        allocate = backend.zeros if dynamic else lambda n: mixed_fields(backend, n)
        self.previous, self.older = allocate(state.size), allocate(state.size)
        self.wall_history = (state, self.previous, self.older) if dynamic else None
        self.arg = (fields, self.previous, self.older, 0 if fields is state else state)

    def predictor(self, ids, ratio=1):
        if not self.dynamic and hasattr(self.backend, "mixed_rk"):
            return self.backend.predict(self, ids, ratio)
        if isinstance(self.backend, CUDA):
            return self.backend.ab_kernel(
                "mixed_dynamic_mean" if self.dynamic else "mixed_mean",
                ids.size,
                "PPPPPPii",
                ids,
                *self.arg,
                self.mean,
                ratio,
            )

        def predict(phase):
            t = (phase + 0.5) / ratio
            t2 = (phase * (phase + 1) + 1 / 3) / ratio**2
            u = self.state[ids]
            v = self.previous[ids]
            self.mean[ids] = u + t * (u - v) + 0.5 * (t2 + t) * (u - 2.0 * v + self.older[ids])

        return predict

    def advance(self, ids):
        if not self.dynamic and hasattr(self.backend, "mixed_rk"):
            return self.backend.advance(self, ids)
        if isinstance(self.backend, CUDA):
            return self.backend.ab_kernel(
                "mixed_dynamic_advance" if self.dynamic else "mixed_advance",
                ids.size,
                "PPPPPPd",
                ids,
                *self.arg,
                self.rhs,
            )

        def update(dt):
            self.older[ids] = self.previous[ids]
            self.previous[ids] = self.state[ids]
            if dt:
                self.fields[ids] = self.state[ids] + dt * self.rhs[ids]
                self.state[ids] = self.fields[ids]

        return update
