"""Transverse-only Arnoldi basis for the singular vector-port pencil.

Write B = J R, where J pads the transverse rows with zeros. Nonzero
eigenvalues of S^-1 J R and R S^-1 J coincide for S = A - shift B.
We iterate on transverse loads, solving the sparse mixed system without
forming a dense Schur complement. Recover all physical unknowns, including
the longitudinal field, by applying S^-1 J to each candidate.
"""

from contextlib import ExitStack, contextmanager

import numpy as np
from scipy import linalg

DIRECT_LIMIT = 90


@contextmanager
def solver_context(backends):
    """Share device resources across a bank, including retries and verification."""
    requested = set(backends)
    with ExitStack() as stack:
        if "cuda" in requested:
            from .cuda_port_modes import _runtime_context

            stack.enter_context(_runtime_context())
        if "metal" in requested:
            from .metal_port_modes import metal_context

            stack.enter_context(metal_context())
        yield


def port_context(ports):
    """Initialise the aperture backends selected by DGTD port commands."""
    return solver_context(obj.kwargs.get("mode_solver", "cpu") for obj in ports)


def port_solver(backend):
    """Load only the requested device backend for a transverse solve."""
    if backend == "cuda":
        from .cuda_port_modes import solve_port_modes
    elif backend == "metal":
        from .metal_port_modes import solve_port_modes
    else:
        raise ValueError(f"Unsupported port device backend {backend!r}")
    return solve_port_modes


def mode_capacity(transverse):
    """Only Arnoldi needs space for two additional basis vectors."""
    return transverse if transverse <= DIRECT_LIMIT else transverse - 2


class _TransverseOperator:
    def __init__(self, a, rows, solve, *, yee=False):
        self.a, self.rows, self.solve = a, rows, solve
        self.yee = yee
        self.load = np.zeros(a.shape[0], complex)

    def recover(self, vector):
        self.load[: self.rows.shape[0]] = vector
        return self.solve(self.load)

    def matvec(self, vector):
        return self.rows @ self.recover(vector)

    def fields(self, vectors):
        loads = np.zeros((self.a.shape[0], vectors.shape[1]), complex)
        loads[: self.rows.shape[0]] = vectors
        return self.solve(loads)

    def residual(self, fields, values):
        """Evaluate the original mixed pencil, including the longitudinal rows."""
        left = self.a @ fields
        right = (self.rows @ fields) * values[None, :]
        if self.yee:
            # At cutoff both terms vanish. Keep the FDFD absolute floor on
            # the transverse field norm and check the static rows as well.
            from gprMax.fdfd_eigenmode_solver.residuals import normalized_defect

            target = np.zeros_like(left)
            target[: len(right)] = right
            return normalized_defect(left, target, np.linalg.norm(fields[: len(right)], axis=0))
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


def _arnoldi(basis, operator, candidates, shift, tolerance, *, nearest=None):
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
        loads, fields = basis.recover_trials(y[:, finite])
        errors = operator.residual(fields, values)
        converged = np.all(errors <= tolerance)
        if nearest is not None:
            # Keep extra Ritz vectors for subsequent restarts, but an unused
            # near-cutoff root must not hold up converged Yee modes.
            target, count = nearest
            selected = np.argsort(abs(values - target))[:count]
            converged = len(selected) == count and np.all(errors[selected] <= tolerance)
        if converged or h.shape[1] == n:
            return values, fields, errors
        starts = basis.restart_vectors(loads)
        if cycle in (1, 4):
            width = min(n, 2 * width)
    raise ValueError(
        f"{basis.backend} refined Arnoldi did not converge to the requested port modes"
    )


def solve_transverse(
    prepare_basis, lhs, rhs, transverse, target, count, tolerance, half_loss=0, *, nearest=False
):
    """Solve a mixed pencil. Yee selects roots near its guess, DGTD by real part."""
    from .vector_modes import _candidate_count

    if count > mode_capacity(transverse):
        raise ValueError("Refine the aperture to resolve the requested transverse modes")
    rows = rhs[:transverse]
    shift = target + 1e-6j * max(1, abs(target))
    with prepare_basis(rows, (lhs - shift * rhs).tocsc()) as basis:
        operator = _TransverseOperator(lhs, rows, basis.recover, yee=nearest)
        if transverse <= DIRECT_LIMIT:
            # Retain every finite root on small cuts, including lossy branches
            # that lie far from the shift. Only the reduced matrix is dense.
            matrix = rows @ operator.fields(np.eye(transverse))
            roots, vectors = linalg.eig(matrix)
            finite = np.abs(roots) > 1e-14
            values = shift + 1 / roots[finite]
            fields = operator.fields(vectors[:, finite])
            errors = operator.residual(fields, values)
        else:
            candidates = min(transverse - 2, count + 4)
            while True:
                values, fields, errors = _arnoldi(
                    basis,
                    operator,
                    candidates,
                    shift,
                    min(1e-8, tolerance),
                    nearest=(target, count) if nearest else None,
                )
                if nearest:
                    break
                needed = _candidate_count(
                    values[errors <= tolerance], target, half_loss, count, candidates, transverse
                )
                if needed == candidates:
                    break
                candidates = needed
        # Rank before applying the residual test so a bad root cannot be
        # silently replaced by a different mode.
        finite = np.flatnonzero(np.isfinite(values))
        rank = abs(values[finite] - target) if nearest else -values[finite].real
        selected = finite[np.argsort(rank)[:count]]
        if len(selected) < count or not np.all(errors[selected] <= tolerance):
            raise ValueError(
                f"{basis.backend} port eigensolver did not converge to the requested modes"
            )
        fields = fields[:, selected]
        fields /= np.linalg.norm(fields, axis=0)
        return values[selected], fields
