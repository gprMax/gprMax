"""GPU shift-invert solves for the scalar and full-vector Yee eigenproblems."""

import numpy as np
from scipy.sparse import bmat, diags

from gprMax.dgtd.port_modes import port_solver

from .fdfd_2d_mode_solver import _StaticConstraintOperator
from .residuals import eigenpair_residuals


def solve_gpu_modes(backend, operator, guess, count):
    """Select the same nearest roots as ARPACK, with no dense Schur complement."""
    size = operator.shape[0]
    if isinstance(operator, _StaticConstraintOperator):
        # The top block is (A - B D^-1 C) E = lambda E. Keep C E + D h = 0
        # as algebraic rows in the shifted solve. Only E enters the Krylov basis.
        lhs = bmat([[operator.A, operator.B], [operator.C, operator.D]], format="csr")
    else:
        lhs = operator.tocsr()
    diagonal = np.zeros(lhs.shape[0], dtype=np.complex128)
    diagonal[:size] = 1
    rhs = diags(diagonal, format="csr")
    values, vectors = port_solver(backend)(
        lhs, rhs, size, guess, count, tolerance=1e-9, nearest=True
    )
    vectors = vectors[:size]
    vectors /= np.linalg.norm(vectors, axis=0)
    # Check the actual reduced equations as well as the mixed pencil before
    # discarding the static variables. Later tracking can apply a tighter test.
    if not np.all(eigenpair_residuals(operator, vectors, values) <= 1e-7):
        raise ValueError(f"{backend} FDFD eigenmodes failed the reduced residual check")
    return values, vectors
