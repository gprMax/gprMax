"""Plane-wave accuracy limits for the smooth-region study in merging.md."""

import csv
import sys
from types import SimpleNamespace

import numpy as np
from scipy.linalg import eigvals
from scipy.optimize import brentq

from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.evolution2d import Evolution2D
from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry


def symbol(order):
    """Extract the two-triangle unit cell and its Bloch neighbours from a 3×3 mesh."""
    angle = 0.17 + np.arange(2) * np.pi / 3
    lattice = np.column_stack((np.cos(angle), np.sin(angle)))
    points = np.indices((4, 4)).reshape(2, -1).T @ lattice
    ids = np.arange(16).reshape(4, 4)
    starts = ids[:-1, :-1].ravel()
    tri = (starts[:, None, None] + np.array([[0, 4, 1], [5, 1, 4]])).reshape(-1, 3)
    boundary = np.r_[ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]]
    mesh = SimpleNamespace(
        points=points,
        tri=tri,
        tri_nodes=tri,
        bary=np.eye(3),
        geometry_order=1,
        edge=np.c_[boundary, np.roll(boundary, -1)],
        edge_group=["pec"] * len(boundary),
        tri_group=["free_space"] * len(tri),
    )
    spec = _RegionSpec(
        None,
        solid_cad={},
        order=order,
        courant=0.25,
        time_integrator="lts-ab3",
        lts_levels=4,
        mode=mode2d_geometry("2D TMz"),
        bounds=((0, 0, 0), (*points.max(axis=0), np.inf)),
    )
    op = DGOperator2D(mesh, spec, [Material(0, "free_space")], {}, 1.0, 1.0)
    matrix = Evolution2D(op, np.zeros_like(op.uv)).matrix
    # The centre rhombus has no boundary faces. Translate its neighbour blocks
    # to a single period with a phase factor for each lattice displacement.
    rows = 2 * 3 * op.n
    blocks = matrix[4 * rows : 5 * rows].toarray().reshape(rows, 9, rows)
    offsets = (np.indices((3, 3)).reshape(2, -1).T - 1) @ lattice

    bary, w = quadrature(2, 32)
    coords = bary @ op.xyz[0]
    basis = np.sqrt(w[:, None]) * op.ref.basis(bary)
    q = np.linalg.qr(basis, mode="reduced")[0]
    directions = angle[0] + np.deg2rad(np.arange(0, 30.01, 2.5))
    unit = np.column_stack((np.cos(directions), np.sin(directions)))

    def errors(h_over_lambda):
        kh = 2 * np.pi * h_over_lambda
        worst = np.zeros(2)
        for wave in kh * unit:
            phase = np.exp(1j * (offsets @ wave))
            rates = eigvals(np.einsum("i,kij->kj", phase, blocks), check_finite=False)
            rate = np.min(abs(rates - 1j * kh)) / kh
            field = np.sqrt(w / w.sum()) * np.exp(1j * (coords @ wave))
            projection = np.linalg.norm(field - q @ (q.T @ field))
            worst = np.maximum(worst, [projection, rate])
        return worst

    return errors


def _limit(errors, target, index, cap):
    if errors(cap)[index] <= target[index]:
        return cap
    return brentq(lambda x: errors(x)[index] - target[index], 0.025, cap, xtol=1e-7)


def limits():
    models = {p: symbol(p) for p in range(2, 7)}
    for ref, h in ((4, 0.30), (3, 0.24)):
        target = models[ref](h)
        for p, errors in models.items():
            bounds = [_limit(errors, target, i, p / 10) for i in range(2)]
            yield f"P{ref}", p, *bounds, min(bounds), *errors(min(bounds))


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "reference",
            "order",
            "projection_limit",
            "rate_limit",
            "h_over_lambda",
            "projection_error",
            "rate_error",
        ]
    )
    writer.writerows(limits())
