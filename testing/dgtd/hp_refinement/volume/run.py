"""Graded 3D PEC cavity with an analytic unit-speed TM110 mode."""

import argparse
import csv
import sys
from itertools import permutations, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.hp import bind_projection, configure
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.rk4 import RK_A, RK_B
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.materials import Material


def cube(n, order, *, grade=1):
    """Split each graded Cartesian cell on its low-to-high body diagonal.

    A grade above one narrows the first x and y strips for multirate tests.
    """
    s = np.linspace(0.0, 1.0, n + 1)
    x = s * (0.5 + 0.5 * s)
    if n > 1:
        x[1] /= grade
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


def exact(xyz, angle, m=1):
    x, y, _ = (np.pi * xyz).transpose(2, 0, 1)
    x = m * x
    fields = np.zeros((*x.shape, 6))
    fields[..., 2] = np.sin(x) * np.sin(y) * np.cos(angle)
    fields[..., 3] = -np.sin(x) * np.cos(y) * np.sin(angle) / np.sqrt(m * m + 1)
    fields[..., 4] = m * np.cos(x) * np.sin(y) * np.sin(angle) / np.sqrt(m * m + 1)
    return fields


def _advance_cpu(op, initial, steps, dt, *, sensor=None):
    backend = OpenMP(1)
    state = initial.flatten()
    rhs, residual = np.empty_like(state), np.zeros_like(state)
    action = backend.maxwell(op, state, np.zeros(1), np.zeros(24 * op.k * op.nf), rhs)
    project = bind_projection(backend, op, rhs, 6)
    stage = backend.integrator(state, residual, rhs)
    if sensor is not None:
        samples = set(np.linspace(0, steps, min(33, steps + 1), dtype=int))
        sensor.sample(state)
    for i in range(steps):
        for a, b in zip(RK_A, RK_B):
            action()
            if project:
                project()
            stage(a, b, dt)
        if sensor is not None and i + 1 in samples:
            sensor.sample(state)
    return state, {}


def run(n, policy, substeps, *, advance=_advance_cpu):
    """Evaluate at one quarter period, with the same end time for every map."""
    mixed = not policy.startswith("P")
    if mixed:
        low, high = (2, 3) if policy in ("small", "large") else map(int, policy[-2:])
    else:
        high = int(policy[1:])
    op = cube(n, high)
    if mixed:
        if policy.startswith("auto"):
            op.spec.hp_refinement = _DegreePolicy(
                min_order=low, refine_fraction=1 / 3, pilot=False
            )
        else:
            # Hold both degree counts identical while reversing their location.
            rank = np.argsort(1 / op.faces[:, :, 3].sum(axis=1), kind="stable")
            degrees = np.full(op.k, low)
            ids = rank[: op.k // 3] if policy.startswith("small") else rank[-op.k // 3 :]
            degrees[ids] = high
            op.spec.hp_refinement = _DegreePolicy(orders=degrees)
        configure(op, [])
    return evaluate(op, n, policy, substeps, advance=advance)


def evaluate(op, n, policy, substeps, *, advance=_advance_cpu, m=1):
    """Integrate a configured space and evaluate the TM(m,1,0) field by quadrature."""
    high = op.spec.order
    hp = getattr(op, "hp", None)
    x, w = quadrature(3, max(12, 2 * high + 4))
    weights = w[None, :] / np.abs(np.linalg.det(op.inverse))[:, None]
    basis = op.ref.basis(x)
    initial = np.linalg.solve(op.ref.mass, basis.T * w) @ exact(x @ op.xyz, 0.0, m)
    if hp is not None:
        for block in hp.blocks:
            initial[block.cells] = block.B @ (block.R @ initial[block.cells])
    t = 1 / (2 * np.sqrt(m * m + 1))
    steps = int(np.ceil(t / op.dt_limit)) * substeps
    dt = t / steps
    state, measurements = advance(op, initial, steps, dt)
    end = basis @ state.reshape(op.k, op.n, 6)
    reference = exact(x @ op.xyz, np.pi / 2, m)

    def norm2(values):
        return np.sum(weights * (values * values).sum(axis=2))

    return dict(
        n=n,
        policy=policy,
        substeps=substeps,
        steps=steps,
        tetrahedra=op.k,
        active_dofs=hp.offsets[-1] * 6 if hp is not None else op.size,
        field_error=np.sqrt(norm2(end - reference) / norm2(reference)),
        energy_ratio=norm2(end) / norm2(basis @ initial),
        **measurements,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--high-order", action="store_true", help="Include P5 and P6 placement tests"
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--policies", nargs="+", help="Run a subset of the placement policies")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    policies = ["P1", "P2", "P3", "P4", "small", "large"]
    if args.high_order:
        policies = [
            "P3",
            "P4",
            "P5",
            "P6",
            "small45",
            "large45",
            "small46",
            "large46",
            "small56",
            "large56",
            "auto36",
            "auto46",
        ]
    if args.policies:
        if not set(args.policies) <= set(policies):
            parser.error(f"Choose policies from {policies}")
        policies = args.policies
    with args.output.open("w", newline="") as file:
        for i, case in enumerate(product(args.sizes, policies, [1, 2])):
            row = run(*case)
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            file.flush()
