"""Time triangular DGTD maps with face penalties and receiver weighting.

All policies start from the same projected fields, use the same physical
end time and are compared at the same receiver. The pulse is probed inside
its final support. Each probe lies strictly inside a triangle so the
interpolated value is unique. Report the relative error
of the final three-component field at that point and over the whole domain.
"""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from gprMax import Rx
from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.planar.run import build
from testing.dgtd.hp_refinement.selection.selection_planar import (
    pilot_fields,
    problem,
    trajectory,
)


def compare(case, n, method, repeats=3):
    """Run one single-threaded comparison, timing independent field restarts."""
    grid = problem(case, n)
    x, y, family, duration, initial, exact = grid
    point = np.array([[0.437 if case == "pulse" else 0.37, 0.74]])
    receiver = Rx(p1=(*point[0], np.inf), id="obs")
    reference = exact(point[None])[0, 0]
    start = perf_counter()
    pilot, _, _ = pilot_fields(grid)
    pilot_seconds = perf_counter() - start
    base = _DegreePolicy(selector="cost", min_order=3, refine_fraction=1 / 3)
    policies = {
        "cost": base,
        "faces1": replace(base, neighbor_weight=1),
        "faces4": replace(base, neighbor_weight=4),
        "receiver": replace(base, goal="receivers"),
        "receiver_faces1": replace(base, goal="receivers", neighbor_weight=1),
        "P5": None,
        "P6": None,
    }
    for key, policy in policies.items():
        degree = 5 if key == "P5" else 6
        start = perf_counter()
        system = build(
            x,
            y,
            family,
            (degree, degree),
            method,
            policy=policy,
            pilot=pilot if policy else None,
            objects=[receiver],
        )
        build_seconds = perf_counter() - start
        op = system.op
        orders = op.hp.orders if policy else np.full(op.k, degree)
        if policy:
            report = op.hp.selection
            assert report["predicted_work"] <= report["work_budget"] * (1 + 1e-12)
        i, face = np.nonzero(op.plus > np.arange(op.k)[:, None])
        cuts = np.count_nonzero(orders[i] != orders[op.plus[i, face]])
        cells, bary = op.locate(point)
        if cells[0] < 0 or np.min(bary) <= 1e-8:
            raise ValueError("Choose an interior point away from triangle boundaries")
        times = []
        for _ in range(repeats):
            final, energy, metrics = trajectory(system, duration, initial, method, 1, 1)
            times.append(metrics["loop_seconds"])
        metrics["loop_seconds"] = np.median(times)
        sampled = (op.ref.basis(bary) @ final[cells[0]])[0]
        rx_error = np.linalg.norm(sampled - reference) / np.linalg.norm(reference)
        nodes, weights = quadrature(2, 18)
        weights = 2 * op.mass.sum(axis=(1, 2))[:, None, None] * weights[:, None]
        truth = exact(nodes @ op.xyz)
        delta = op.ref.basis(nodes) @ final - truth
        error = np.sqrt(np.sum(weights * delta**2) / np.sum(weights * truth**2))
        yield dict(
            case=case,
            method=method,
            n=n,
            policy=key,
            triangles=op.k,
            dofs=system.size,
            **{f"p{p}": np.count_nonzero(orders == p) for p in range(3, 7)},
            mixed_faces=cuts,
            relative_l2=error,
            receiver_x=point[0, 0],
            receiver_y=point[0, 1],
            receiver_degree=orders[cells[0]],
            receiver_error=rx_error,
            energy_ratio=op.energy(final) / energy,
            duration=duration,
            pilot_seconds=pilot_seconds if policy else 0,
            build_seconds=build_seconds,
            repeats=repeats,
            **metrics,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    cases = {"TM": (3, 4, 6), "TE": (3, 4, 6), "TM32": (4, 6), "TE23": (4, 6), "pulse": (8,)}
    with args.output.open("w", newline="") as file:
        writer = None
        for case, sizes in cases.items():
            for n in sizes[:1] if args.quick else sizes:
                for method in ("rk4", "lts-ab3"):
                    for row in compare(case, n, method, args.repeats):
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(
                            {k: f"{v:.12g}" if isinstance(v, float) else v for k, v in row.items()}
                        )
                        file.flush()


if __name__ == "__main__":
    main()
