"""Nodal simplex operators with analytically integrated mass matrices."""

from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np

from . import MAX_FIELD_ORDER


def multiindices(order, dim):
    return np.array(
        [
            np.bincount(term, minlength=dim + 1)
            for term in combinations_with_replacement(range(dim + 1), order)
        ],
        dtype=int,
    )


def bernstein(bary, powers):
    scale = [factorial(int(row.sum())) / prod(factorial(int(n)) for n in row) for row in powers]
    return np.prod(np.asarray(bary)[..., None, :] ** powers, axis=-1) * scale


class Simplex:
    def __init__(self, order, dim):
        self.order = order
        self.powers = multiindices(order, dim)
        self.nodes = self.powers / order
        self.count = len(self.nodes)
        self.coeff = np.linalg.inv(bernstein(self.nodes, self.powers))
        # Integral of lambda**alpha over the unit simplex = prod(alpha_i!) / (|alpha|+dim)!.
        fac = np.array([float(factorial(i)) for i in range(2 * order + dim + 1)])
        scale = fac[order] / fac[self.powers].prod(axis=1)
        moments = fac[self.powers[:, None] + self.powers].prod(axis=-1) / fac[2 * order + dim]
        self.mass = self.coeff.T @ (scale[:, None] * moments * scale) @ self.coeff

    def basis(self, bary):
        return bernstein(bary, self.powers) @ self.coeff


class ReferenceTet(Simplex):
    def __init__(self, order):
        # C and CUDA local scratch arrays are bounded at this order.
        if not 1 <= order <= MAX_FIELD_ORDER:
            raise ValueError(f"DGTD tetrahedral order must be in [1, {MAX_FIELD_ORDER}]")
        super().__init__(order, 3)
        self.triangle = Simplex(order, 2)
        self.faces = np.array(
            [np.flatnonzero(self.powers[:, f] == 0) for f in range(4)], dtype=np.int32
        )
        self.lift = np.stack(
            [
                np.linalg.solve(self.mass, np.eye(self.count)[:, ids] @ self.triangle.mass)
                for ids in self.faces
            ]
        )
        # d B_alpha^p / dr_i = p (B_(alpha-e_i)^(p-1) - B_(alpha-e_0)^(p-1)).
        partial = np.zeros((4, self.count, self.count))
        for axis in range(4):
            used = self.powers[:, axis] > 0
            lower = self.powers[used].copy()
            lower[:, axis] -= 1
            partial[axis][:, used] = order * bernstein(self.nodes, lower)
        self.derivative = (partial[1:] - partial[0]) @ self.coeff
