"""Compare automatic hp maps against uniform P5/P6 on graded 3D PEC cavities."""

import argparse
import csv
import sys
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_selection import Sensor, error_estimates
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.volume.run import _advance_cpu, cube, evaluate, exact


def pilot(n, m, *, grade=1):
    """Sample a separate P2 solve. The selector never sees the exact final field."""
    op = cube(n, 2, grade=grade)
    x, w = quadrature(3, 12)
    initial = np.linalg.solve(op.ref.mass, op.ref.basis(x).T * w) @ exact(x @ op.xyz, 0, m)
    t = 1 / (2 * np.sqrt(m * m + 1))
    steps = max(32, int(np.ceil(t / op.dt_limit)))
    sensor = Sensor(op, np.arange(op.k))
    _advance_cpu(op, initial, steps, t / steps, sensor=sensor)
    return sensor.finish()


def policies(floors, budgets, p5_budget):
    for p in (5, 6):
        yield f"P{p}", p, None
    for low, use_pilot, selector in product(floors, (False, True), ("legacy", "cost")):
        mode = "pilot" if use_pilot else "geometry"
        yield (
            f"{mode}-{selector}{low}6",
            6,
            _DegreePolicy(
                min_order=low,
                refine_fraction=1 / 3,
                pilot=use_pilot,
                selector=selector,
            ),
        )
    limits = [(f"budget-{ratio:g}", ratio) for ratio in budgets]
    if p5_budget is not None:
        limits.append(("match-P5", p5_budget))
    for label, ratio in limits:
        yield (
            label,
            6,
            _DegreePolicy(
                min_order=2,
                refine_fraction=1 / 3,
                pilot=True,
                selector="cost",
                max_work_ratio=ratio,
            ),
        )


def cases(n, m, floors, budgets, substeps, advance, *, match_p5=False):
    start = perf_counter()
    indicators = pilot(n, m)
    pilot_ms = 1000 * (perf_counter() - start)
    op6 = cube(n, 6)
    model = WorkModel(op6, None)
    uniform = model.total(6)
    p5_budget = model.total(5) / uniform if match_p5 else None
    for label, degree, policy in policies(floors, budgets, p5_budget):
        op = op6 if degree == 6 else cube(n, degree)
        op.spec.hp_refinement = policy
        data = indicators if policy and policy.pilot else None
        start = perf_counter()
        hp = configure(op, [], pilot=data)
        setup = 1000 * (perf_counter() - start)
        orders = hp.orders if hp else np.full(op.k, degree)
        hist = np.bincount(orders, minlength=7)
        work = model.total(orders)
        estimates, _ = error_estimates(op6, policy or _DegreePolicy(), data)
        error = np.sqrt(estimates[model.cells, orders].sum())
        for factor in substeps:
            result = evaluate(op, n, label, factor, advance=advance, m=m)
            yield dict(
                mode=f"TM{m}10",
                **result,
                pilot_ms=pilot_ms if data is not None else 0,
                setup_ms=setup if hp else 0,
                work_ratio=work / uniform,
                error_proxy=error,
                **{f"p{p}": hist[p] for p in range(2, 7)},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="Use compact CUDA and record event times")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 6])
    parser.add_argument("--modes", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--floors", type=int, nargs="*", choices=range(2, 6), default=[2, 3])
    parser.add_argument(
        "--match-p5", action="store_true", help="Include a map priced at uniform P5 work"
    )
    parser.add_argument("--budgets", type=float, nargs="*", default=[0.20, 0.30, 0.40])
    parser.add_argument("--substeps", type=int, nargs="+", default=[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.sizes, *args.modes, *args.substeps, args.repeats) < 1:
        parser.error("All sizes, modes, substeps and repeat counts must be positive")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    advance, context = _advance_cpu, None
    if args.gpu is not None:
        from pycuda import driver

        import gprMax.config as config
        from testing.dgtd.hp_refinement.high_order.compact import advance_cuda

        driver.init()
        device = driver.Device(args.gpu)
        print(device.name(), flush=True)
        context = device.make_context()
        config.sim_config = SimpleNamespace(devices={"nvcc_opts": ["-w"]})
        advance = partial(advance_cuda, repeats=args.repeats)
    try:
        with args.output.open("w", newline="") as file:
            writer = None
            for n, m in product(args.sizes, args.modes):
                for row in cases(
                    n, m, args.floors, args.budgets, args.substeps, advance, match_p5=args.match_p5
                ):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    print(row["mode"], n, row["policy"], row["field_error"], flush=True)
    finally:
        if context is not None:
            context.pop()
            context.detach()


if __name__ == "__main__":
    main()
