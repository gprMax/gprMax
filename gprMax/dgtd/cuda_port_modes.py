"""Transverse-only Arnoldi basis for the singular vector-port pencil.

Write B = J R, where J pads the transverse rows with zeros. Nonzero
eigenvalues of S^-1 J R and R S^-1 J coincide for S = A - shift B.
We iterate on transverse loads, solving the sparse mixed system without
forming a dense Schur complement. Recover all physical unknowns, including
the longitudinal field, by applying S^-1 J to each candidate.
"""

from contextlib import contextmanager

import numpy as np
from scipy import linalg

DIRECT_LIMIT = 90


def mode_capacity(transverse):
    """Only Arnoldi needs space for two additional basis vectors."""
    return transverse if transverse <= DIRECT_LIMIT else transverse - 2


@contextmanager
def _runtime_context():
    """Reuse a matching PyCUDA context or scope one to this aperture solve."""
    import gprMax.config as config

    try:
        import pycuda.driver as driver
    except ImportError as exc:
        raise ImportError("CUDA port modes require the gprMax cuda extra and CUDA toolkit") from exc

    driver.init()
    active = driver.Context.get_current()
    device = None
    if config.sim_config is not None and config.sim_config.general["solver"] == "cuda":
        device = driver.Device(config.get_model_config().device["deviceID"])
    if active is not None and (device is None or driver.Context.get_device() == device):
        yield
        return
    context = (device if device is not None else driver.Device(0)).make_context()
    try:
        yield
    finally:
        context.pop()
        context.detach()


class _TransverseOperator:
    def __init__(self, a, rows, solve):
        self.a, self.rows, self.solve = a, rows, solve
        self.load = np.zeros(a.shape[0], complex)

    def recover(self, vector):
        self.load[: self.rows.shape[0]] = vector
        return self.solve(self.load)

    def matvec(self, vector):
        return self.rows @ self.recover(vector)

    def fields(self, vectors):
        return np.column_stack([self.recover(v) for v in vectors.T])

    def residual(self, fields, values):
        """Evaluate the original mixed pencil, including the longitudinal rows."""
        left = self.a @ fields
        right = (self.rows @ fields) * values[None, :]
        scale = np.linalg.norm(left, axis=0) + np.linalg.norm(right, axis=0)
        left[: self.rows.shape[0]] -= right
        return np.linalg.norm(left, axis=0) / np.where(scale > 0, scale, np.nan)


def _refined_ritz(h, candidates):
    """Minimize ||(T - mu I) Q y|| over unit y using the extended Arnoldi relation."""
    m = h.shape[1]
    roots = linalg.eigvals(h[:m])
    roots = roots[np.argsort(-np.abs(roots))[:candidates]]
    coefficients = np.empty((m, len(roots)), complex)
    # Equal Ritz values share a singular subspace. Taking just its final
    # vector for each copy would silently lose a degenerate polarization.
    threshold = 128 * np.finfo(float).eps * linalg.norm(h)
    eye = np.eye(*h.shape)
    assigned = np.zeros(len(roots), bool)
    for index, root in enumerate(roots):
        if assigned[index]:
            continue
        group = np.flatnonzero(~assigned & (abs(roots - root) <= threshold))
        _, _, vh = linalg.svd(h - root * eye, full_matrices=False)
        coefficients[:, group] = vh[-len(group) :].conj().T
        assigned[group] = True
    return roots, coefficients


def _arnoldi(basis, operator, candidates, shift, tolerance):
    """Thick-restart block Arnoldi, retaining the refined loads at each restart."""
    n = basis.n
    width = min(n, max(64, 4 * candidates + 8))
    # A block can span multiple independent vectors at a repeated root.
    rng = np.random.default_rng(0)
    starts = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
    for cycle in range(8):
        seeds, _ = linalg.qr(starts, mode="economic")
        h = basis.expand(seeds.T, width)
        roots, y = _refined_ritz(h, candidates)
        finite = abs(roots) > 1e-14
        if not finite.any():
            break
        values = shift + 1 / roots[finite]
        starts = basis.lift(y[:, finite])
        fields = operator.fields(starts)
        errors = operator.residual(fields, values)
        if np.all(errors <= tolerance) or h.shape[1] == n:
            return values, fields, errors
        if cycle in (1, 4):
            width = min(n, 2 * width)
    raise ValueError("CUDA refined Arnoldi did not converge to the requested port modes")


@_runtime_context()
def solve_port_modes(lhs, rhs, transverse, target, count, tolerance, half_loss):
    """Solve one mixed aperture pencil with a shared sparse shift-invert factor."""
    from .cuda_port_basis import ArnoldiBasis
    from .cuda_port_sparse import ShiftedSolve
    from .vector_modes import _candidate_count

    if count > mode_capacity(transverse):
        raise ValueError("Refine the aperture to resolve the requested transverse modes")
    rows = rhs[:transverse]
    shift = target + 1e-6j * max(1, abs(target))
    with ShiftedSolve((lhs - shift * rhs).tocsc()) as factor:
        basis = ArnoldiBasis(rows, factor)
        operator = _TransverseOperator(lhs, rows, basis.recover)
        if transverse <= DIRECT_LIMIT:
            # Retain every finite root on small cuts, including lossy branches
            # that lie far from the shift. Only the reduced matrix is dense.
            eye = np.eye(transverse)
            matrix = np.column_stack([operator.matvec(v) for v in eye])
            roots, vectors = linalg.eig(matrix)
            finite = np.abs(roots) > 1e-14
            values = shift + 1 / roots[finite]
            fields = operator.fields(vectors[:, finite])
            errors = operator.residual(fields, values)
        else:
            candidates = min(transverse - 2, count + 4)
            while True:
                values, fields, errors = _arnoldi(
                    basis, operator, candidates, shift, min(1e-8, tolerance)
                )
                needed = _candidate_count(
                    values[errors <= tolerance], target, half_loss, count, candidates, transverse
                )
                if needed == candidates:
                    break
                candidates = needed
        # Never promote a lower branch over a failed high-real-part root.
        finite = np.flatnonzero(np.isfinite(values))
        selected = finite[np.argsort(-values[finite].real)[:count]]
        if len(selected) < count or not np.all(errors[selected] <= tolerance):
            raise ValueError("CUDA port eigensolver did not converge to the requested modes")
        fields = fields[:, selected]
        fields /= np.linalg.norm(fields, axis=0)
        return values[selected], fields
