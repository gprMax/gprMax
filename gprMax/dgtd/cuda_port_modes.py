"""Transverse-only Arnoldi basis for the singular vector-port pencil.

Write B = J R, where J pads the transverse rows with zeros. Nonzero
eigenvalues of S^-1 J R and R S^-1 J coincide for S = A - shift B.
We iterate on transverse loads, solving the sparse mixed system without
forming a dense Schur complement. Recover all physical unknowns, including
the longitudinal field, by applying S^-1 J to each candidate.
"""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

import numpy as np
from scipy import linalg

DIRECT_LIMIT = 90
_modules = ContextVar("cuda_port_modules", default=None)


def port_context(ports):
    """Share compiled kernels across all CUDA apertures in one DGTD port bank."""
    if any(obj.kwargs.get("mode_solver") == "cuda" for obj in ports):
        return _runtime_context()
    return nullcontext()


def aperture_module(source, *, no_extern_c=False):
    """Keep compiled modules only for the lifetime of the current solve bank."""
    from pycuda import driver
    from pycuda.compiler import SourceModule

    session = _modules.get()
    if session is None or driver.Context.get_current() != session[0]:
        return SourceModule(source, no_extern_c=no_extern_c)
    cache = session[1]
    key = source, no_extern_c
    if key not in cache:
        cache[key] = SourceModule(source, no_extern_c=no_extern_c)
    return cache[key]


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
    borrowed = active is not None and (device is None or driver.Context.get_device() == device)
    session = _modules.get()
    if borrowed and session is not None and session[0] == active:
        yield
        return
    context = active if borrowed else (device if device is not None else driver.Device(0)).make_context()
    token = _modules.set((context, {}))
    try:
        yield
    finally:
        _modules.reset(token)
        if not borrowed:
            context.pop()
            context.detach()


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
            target[:len(right)] = right
            return normalized_defect(left, target, np.linalg.norm(fields[:len(right)], axis=0))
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
        starts = loads.get().T
        if cycle in (1, 4):
            width = min(n, 2 * width)
    raise ValueError("CUDA refined Arnoldi did not converge to the requested port modes")


@_runtime_context()
def solve_port_modes(lhs, rhs, transverse, target, count, tolerance, half_loss=0, *, nearest=False):
    """Solve a mixed pencil. Yee selects roots near its guess, DGTD by real part."""
    from .cuda_port_basis import ArnoldiBasis
    from .cuda_port_sparse import ShiftedSolve
    from .vector_modes import _candidate_count

    if count > mode_capacity(transverse):
        raise ValueError("Refine the aperture to resolve the requested transverse modes")
    rows = rhs[:transverse]
    shift = target + 1e-6j * max(1, abs(target))
    with ShiftedSolve((lhs - shift * rhs).tocsc()) as factor:
        basis = ArnoldiBasis(rows, factor)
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
                    basis, operator, candidates, shift, min(1e-8, tolerance),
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
            raise ValueError("CUDA port eigensolver did not converge to the requested modes")
        fields = fields[:, selected]
        fields /= np.linalg.norm(fields, axis=0)
        return values[selected], fields
