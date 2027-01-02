"""Local Rayleigh-Ritz approximations for tracked waveguide modes.

The full aperture solve, including a device solve, supplies the endpoint
vectors. Only the small projected pencil is diagonalised here. Both solvers
evaluate the residual in the original space before accepting an interval.
"""

import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment


class UnresolvedSubspace(ValueError):
    """The interval needs another native anchor."""


def mode_blocks(indices, groups):
    """Include all partners of a requested channel, even across a group split."""
    remaining = set(indices)
    groups = [set(group) for group in groups]
    while remaining:
        block = {min(remaining)}
        while True:
            size = len(block)
            for group in groups:
                if block.intersection(group):
                    block.update(group)
            if len(block) == size:
                break
        remaining.difference_update(block)
        yield np.array(sorted(block), dtype=int)


def unit_columns(x):
    norms = np.linalg.norm(x, axis=0)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise UnresolvedSubspace("A modal snapshot has zero or nonfinite norm")
    return x / norms


def orientation(current, lower, upper, fraction):
    """Unitary Procrustes alignment to the transported endpoint channels."""
    target = (1 - fraction) * unit_columns(lower) + fraction * unit_columns(upper)
    left, singular, right = np.linalg.svd(current.conj().T @ target, full_matrices=False)
    if singular[-1] <= 1e-12 * singular[0]:
        raise UnresolvedSubspace("The projected modes lost a tracked polarization")
    return left @ right


def project(operator, mass, lower, upper, prediction):
    """Return native roots and columns, without averaging split eigenvalues."""
    width = len(prediction)
    old, new = unit_columns(lower), unit_columns(upper)
    basis, s, _ = np.linalg.svd(np.column_stack((old, new)), full_matrices=False)
    # Constant cross sections frequently have identical endpoint directions.
    basis = basis[:, s > s[0] * max(1e-12, np.finfo(float).eps * len(basis))]
    if basis.shape[1] < width:
        raise UnresolvedSubspace("Insufficient rank for the tracked modal subspace")
    a = basis.conj().T @ (operator @ basis)
    if mass is None:
        roots, vectors = linalg.eig(a)
    else:
        b = basis.conj().T @ (mass @ basis)
        roots, vectors = linalg.eig(a, b)
    finite = np.flatnonzero(np.isfinite(roots))
    if len(finite) < width:
        raise UnresolvedSubspace("Too few finite projected waveguide modes")
    roots = roots[finite]
    columns = basis @ vectors[:, finite]
    distance = abs(prediction[:, None] - roots) / np.maximum(1., abs(prediction[:, None]))
    overlap = (abs(old.conj().T @ columns)**2 + abs(new.conj().T @ columns)**2) / 2
    _, choice = linear_sum_assignment(distance + 0.1 * (1 - np.minimum(1, overlap)))
    return roots[choice], columns[:, choice]
