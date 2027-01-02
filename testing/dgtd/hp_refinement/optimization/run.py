"""Paired native P5/P6 and adaptive FP64 RK4 runs with measured GPU costs."""

import argparse
import csv
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
from gprMax.dgtd.field_monitors import FieldLocator
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.selection.run import pilot
from testing.dgtd.hp_refinement.volume.run import _advance_cpu, cube, evaluate, exact

PROFILE = Path(__file__).parent / "results" / "calibration-titan-rtx.json"
PROBE = (0.37, 0.74, 0.55)


def measure(op, initial, steps, dt, *, repeats, m, cuda):
    timing = {}
    if cuda:
        from testing.dgtd.hp_refinement.high_order.compact import advance_cuda

        final, stats = advance_cuda(op, initial, steps, dt, repeats=repeats, timings=timing)
        timing.update(stats)
    else:
        times = []
        for _ in range(repeats):
            start = perf_counter()
            final, _ = _advance_cpu(op, initial, steps, dt)
            times.append(1000 * (perf_counter() - start))
        timing.update(loop_ms=np.median(times), repeats=repeats)
    ids, w = FieldLocator(op).locate(np.array([PROBE]))
    value = w[0] @ final.reshape(op.k, op.n, 6)[ids[0]]
    target = exact(np.array([[PROBE]]), np.pi / 2, m)[0, 0]
    timing["probe_error"] = np.linalg.norm(value - target) / np.linalg.norm(target)
    return final, timing


def study(n, m, profile, *, minimum=2, cuda=False, repeats=1, substeps=1, guard=False):
    from functools import partial

    start = perf_counter()
    indicators = pilot(n, m)
    pilot_ms = 1000 * (perf_counter() - start)
    old = _DegreePolicy(selector="cost", min_order=minimum, refine_fraction=1 / 3)
    full = replace(old, cost_profile=profile)
    rx = g.Rx(p1=PROBE, id="target")
    ceiling = cube(n, 6)
    price = WorkModel(ceiling, full)
    baseline = price.total(6)
    policies = [
        ("P5", None),
        ("P6", None),
        ("legacy", replace(old, selector="legacy")),
        ("current", old),
        ("neighbors", replace(old, neighbor_weight=1)),
        ("profile", replace(full, neighbor_weight=0)),
        ("combined", full),
        ("goal", replace(full, goal="receivers", goal_strength=32)),
    ]
    if guard:
        policies = [
            ("P5", None),
            ("P6", None),
            ("current", old),
            ("guarded", replace(full, work_reference="arithmetic")),
        ]
    # Run the selector at the measured-model cost of the previous hp
    # map as well as at its default, the repriced legacy budget.
    for label, policy in policies:
        start = perf_counter()
        op = cube(n, 5 if label == "P5" else 6)
        assembly_ms = 1000 * (perf_counter() - start)
        op.spec.hp_refinement = policy
        start = perf_counter()
        hp = configure(op, [rx], pilot=indicators if policy else None)
        selection_ms = 1000 * (perf_counter() - start)
        degrees = hp.orders if hp else np.full(op.k, op.spec.order, dtype=int)
        hist = np.bincount(degrees, minlength=7)
        work = price.total(degrees)
        if label == "current" and not guard:
            policies.append(("matched", replace(full, max_work_ratio=min(1.0, work / baseline))))
        if hp and hp.selection:
            stats = hp.selection
            assert stats["predicted_work"] <= stats["work_budget"] * (1 + 1e-12)
            if label in ("combined", "goal", "matched", "guarded"):
                np.testing.assert_allclose(stats["predicted_work"], work, rtol=1e-12)
        row = evaluate(
            op, n, label, substeps, advance=partial(measure, repeats=repeats, m=m, cuda=cuda), m=m
        )
        assert 0 < row["energy_ratio"] <= 1 + 1e-9 and np.isfinite(
            row["field_error"] + row["probe_error"]
        )
        yield dict(
            mode=f"TM{m}10",
            floor=minimum,
            **row,
            assembly_ms=assembly_ms,
            pilot_ms=pilot_ms if policy else 0,
            selection_ms=selection_ms if policy else 0,
            mixed_faces=price.neighbors.mixed_faces(degrees),
            predicted_ms=work / (2 * np.hypot(m, 1) * 1000) * substeps,
            work_ratio=work / baseline,
            **{f"p{p}": hist[p] for p in range(2, 7)},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--gpu", type=int)
    parser.add_argument(
        "--guard", action="store_true", help="Match the current arithmetic map with fallback"
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[2, 3, 4, 6])
    parser.add_argument("--modes", nargs="+", type=int, default=[1, 3])
    parser.add_argument("--floors", nargs="+", type=int, default=[2], choices=range(2, 6))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--substeps", nargs="+", type=int, default=[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.sizes, *args.modes, *args.substeps, args.repeats) < 1:
        parser.error("sizes, modes, substeps and repeat counts must be positive")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    context = None
    if args.gpu is not None:
        from pycuda import driver

        import gprMax.config as config

        driver.init()
        device = driver.Device(args.gpu)
        print(device.name(), flush=True)
        context = device.make_context()
        config.sim_config = SimpleNamespace(devices={"nvcc_opts": ["-w"]})
    try:
        with args.output.open("w", newline="") as file:
            writer = None
            for n, m, low, factor in product(args.sizes, args.modes, args.floors, args.substeps):
                for row in study(
                    n,
                    m,
                    args.profile,
                    minimum=low,
                    cuda=context is not None,
                    repeats=args.repeats,
                    substeps=factor,
                    guard=args.guard,
                ):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    print(n, m, low, row["policy"], row["loop_ms"], row["field_error"], flush=True)
    finally:
        if context is not None:
            context.pop()
            context.detach()


if __name__ == "__main__":
    main()
