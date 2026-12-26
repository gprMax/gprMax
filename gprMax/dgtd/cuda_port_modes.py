"""Transverse-only Arnoldi basis for the singular vector-port pencil.

Write B = J R, where J pads the transverse rows with zeros. Nonzero
eigenvalues of S^-1 J R and R S^-1 J coincide for S = A - shift B.
We iterate on transverse loads, solving the sparse mixed system without
forming a dense Schur complement. Recover all physical unknowns, including
the longitudinal field, by applying S^-1 J to each candidate.
"""

import sys
from contextlib import contextmanager

DIRECT_LIMIT = 90


def mode_capacity(transverse):
    """Only Arnoldi needs space for two additional basis vectors."""
    return transverse if transverse <= DIRECT_LIMIT else transverse - 2


@contextmanager
def _runtime_context():
    """Keep CuPy pools on a persistent primary context across PyCUDA model lifetimes."""
    import gprMax.config as config

    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "CUDA port modes require Electromagnetics-FEM 2.0.1 with its cuda12 or cuda13 extra"
        ) from exc

    driver = sys.modules.get("pycuda.driver")
    current = driver.Context.get_current() if driver is not None else None
    # Geometry previews and standalone port solves can run before the
    # PyCUDA time-stepper context is created.
    if config.sim_config is not None and config.sim_config.general["solver"] == "cuda":
        device = config.get_model_config().device["deviceID"]
    else:
        device = cp.cuda.runtime.getDevice()
    contexts = []
    try:
        while current is not None:
            current.pop()
            contexts.append(current)
            current = driver.Context.get_current()
        with cp.cuda.Device(device):
            yield
    finally:
        for previous in reversed(contexts):
            previous.push()


class _TransverseOperator:
    def __init__(self, a, rows, solve, xp):
        self.a, self.rows, self.solve, self.xp = a, rows, solve, xp
        self.shape = (rows.shape[0],) * 2
        self.load = xp.zeros(a.shape[0], dtype=complex)

    def recover(self, vector):
        self.load[: self.shape[0]] = vector
        return self.solve(self.load)

    def matvec(self, vector):
        return self.rows @ self.recover(vector)

    def fields(self, vectors):
        return self.xp.column_stack([self.recover(v) for v in vectors.T])

    def residual(self, vectors, values):
        """Evaluate the original mixed pencil, including the longitudinal rows."""
        xp = self.xp
        fields = self.fields(vectors)
        left = self.a @ fields
        right = (self.rows @ fields) * values[None, :]
        scale = xp.linalg.norm(left, axis=0) + xp.linalg.norm(right, axis=0)
        left[: self.shape[0]] -= right
        return xp.linalg.norm(left, axis=0) / xp.where(scale > 0, scale, xp.nan)


@_runtime_context()
def solve_port_modes(lhs, rhs, transverse, target, count, tolerance, half_loss):
    """Use the optional Electromagnetics-FEM CUDA backend for one aperture frequency."""
    from .vector_modes import _candidate_count

    try:
        from fem.common._gpu_resident_arnoldi import iterate_device
        from fem.common.gpu import _runtime
    except ImportError as exc:
        raise ImportError(
            "CUDA port modes require Electromagnetics-FEM 2.0.1 with its cuda12 or cuda13 extra"
        ) from exc

    if count > mode_capacity(transverse):
        raise ValueError("Refine the aperture to resolve the requested transverse modes")
    cp, csr, factor = _runtime()
    a = csr(lhs.astype(complex, copy=False))
    b = csr(rhs.astype(complex, copy=False))
    rows = b[:transverse]
    shift = target + 1e-6j * max(1, abs(target))
    with factor(a - shift * b) as lu:
        operator = _TransverseOperator(a, rows, lu.solve, cp)
        if transverse <= DIRECT_LIMIT:
            # A complete reduced solve avoids a distance-based truncation on
            # small cuts. Keep the mixed operator sparse even in this case.
            eye = cp.eye(transverse, dtype=complex)
            matrix = cp.column_stack([operator.matvec(v) for v in eye])
            roots, vectors = cp.linalg.eig(matrix)
            finite = cp.abs(roots) > 1e-14
            values = shift + 1 / roots[finite]
            vectors = vectors[:, finite]
            errors = operator.residual(vectors, values)
        else:
            candidates = min(transverse - 2, count + 4)
            while True:
                width = min(transverse, max(64, 4 * candidates + 8))
                values, vectors, errors, _ = iterate_device(
                    operator, target, shift, candidates, min(1e-8, tolerance), width, None, 0
                )
                needed = _candidate_count(
                    cp,
                    values[errors <= tolerance],
                    target,
                    half_loss,
                    count,
                    candidates,
                    transverse,
                )
                if needed == candidates:
                    break
                candidates = needed
        # Match the aperture's actual ordering. Never silently skip a failed
        # high-real-part branch in favour of a well-resolved lower mode.
        finite = cp.flatnonzero(cp.isfinite(values))
        selected = finite[cp.argsort(-values[finite].real)[:count]]
        if len(selected) < count or not bool(
            cp.all(cp.isfinite(values[selected]) & (errors[selected] <= tolerance))
        ):
            raise ValueError("CUDA port eigensolver did not converge to the requested modes")
        fields = operator.fields(vectors[:, selected])
        fields /= cp.linalg.norm(fields, axis=0)
        return cp.asnumpy(values[selected]), cp.asnumpy(fields)
