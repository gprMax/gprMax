"""Graded 3D PEC cavity with an analytic unit-speed TM110 mode."""

import argparse
import csv
import sys
from itertools import permutations, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.hp import bind_projection, configure
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.rk4 import RK_A, RK_B
from gprMax.materials import Material


def cube(n, order):
    """Split each graded Cartesian cell on its low-to-high body diagonal."""
    s = np.linspace(0.0, 1.0, n + 1)
    x = s * (0.5 + 0.5 * s)
    vertices = np.array(list(product(x, x, s)))
    strides = np.array([(n + 1) ** 2, n + 1, 1])
    tet = np.array(
        [
            i @ strides + np.r_[0, np.cumsum(steps)]
            for i in product(range(n), repeat=3)
            for steps in permutations(strides)
        ]
    )
    faces = np.vstack([np.delete(tet, i, axis=1) for i in range(4)])
    tri, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    tri = tri[counts == 1]
    mesh = dict(
        vertices=vertices,
        tet=tet,
        tri=tri,
        tet_names=np.array(["air"]),
        tet_group=np.zeros(len(tet), int),
        tri_names=np.array(["pec"]),
        tri_group=np.zeros(len(tri), int),
    )
    spec = SimpleNamespace(order=order, courant=0.75, boundaries={}, materials={})
    return DGOperator(mesh, spec, [Material(0, "air")], {}, 1.0, 1.0)


def exact(xyz, angle):
    x, y, _ = (np.pi * xyz).transpose(2, 0, 1)
    fields = np.zeros((*x.shape, 6))
    fields[..., 2] = np.sin(x) * np.sin(y) * np.cos(angle)
    fields[..., 3] = -np.sin(x) * np.cos(y) * np.sin(angle) / np.sqrt(2)
    fields[..., 4] = np.cos(x) * np.sin(y) * np.sin(angle) / np.sqrt(2)
    return fields


def run(n, policy, substeps):
    mixed = policy in ("small", "large")
    op = cube(n, 3 if mixed else int(policy[1]))
    if mixed:
        # Hold both degree counts identical while reversing their location.
        rank = np.argsort(1 / op.faces[:, :, 3].sum(axis=1), kind="stable")
        degrees = np.full(op.k, 2)
        ids = rank[: op.k // 3] if policy == "small" else rank[-op.k // 3 :]
        degrees[ids] = 3
        op.spec.hp_refinement = g.DGTDHPRefinement(orders=degrees)
        hp = configure(op, [])
    x, w = quadrature(3, 12)
    weights = w[None, :] / np.abs(np.linalg.det(op.inverse))[:, None]
    basis = op.ref.basis(x)
    initial = np.linalg.solve(op.ref.mass, basis.T * w) @ exact(x @ op.xyz, 0.0)
    if mixed:
        initial = (hp.projector @ initial.reshape(-1, 6)).reshape(initial.shape)
    backend = OpenMP(1)
    state = initial.flatten()
    rhs, residual = np.empty_like(state), np.zeros_like(state)
    action = backend.maxwell(op, state, np.zeros(1), np.zeros(24 * op.k * op.nf), rhs)
    project = bind_projection(backend, op, rhs, 6)
    stage = backend.integrator(state, residual, rhs)
    t = 1 / (2 * np.sqrt(2))
    steps = int(np.ceil(t / op.dt_limit)) * substeps
    dt = t / steps
    for _ in range(steps):
        for a, b in zip(RK_A, RK_B):
            action()
            if project:
                project()
            stage(a, b, dt)
    end = basis @ state.reshape(op.k, op.n, 6)
    reference = exact(x @ op.xyz, np.pi / 2)

    def norm2(values):
        return np.sum(weights * (values * values).sum(axis=2))

    return dict(
        n=n,
        policy=policy,
        substeps=substeps,
        steps=steps,
        tetrahedra=op.k,
        active_dofs=hp.offsets[-1] * 6 if mixed else op.size,
        field_error=np.sqrt(norm2(end - reference) / norm2(reference)),
        energy_ratio=norm2(end) / norm2(basis @ initial),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as file:
        for i, case in enumerate(
            product([2, 3, 4], ["P1", "P2", "P3", "P4", "small", "large"], [1, 2])
        ):
            row = run(*case)
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
