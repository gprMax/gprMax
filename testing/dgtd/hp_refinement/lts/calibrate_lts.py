"""Measure steady-state compact FP64 tetrahedral LTS-AB3 on the target CUDA device.

Costs are in microseconds, per receiver for Maxwell, per scalar DOF for
histories and traces, and per group for fixed costs. Validation uses complete
ABStepper schedules after RK startup. Compilation, setup and I/O are excluded.
"""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import nnls

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
import gprMax.config as config
from gprMax.dgtd.backends import CUDA
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_calibration import LTSCalibration, load_profile
from gprMax.dgtd.hp_maxwell import CompactMaxwell, _compile
from gprMax.dgtd.lts import (
    ABStepper,
    _compact_tiers,
    _compact_trace_pairs,
    ab_step_limits,
    dyadic_strides,
)
from gprMax.dgtd.reference import ReferenceTet
from gprMax.dgtd.rk4 import RK_A, RK_B
from testing.dgtd.hp_refinement.optimization import calibrate
from testing.dgtd.hp_refinement.volume.run import cube


DEGREES = calibrate.DEGREES
AUXILIARY = ("history", "predict", "accumulate", "publish")


def _fields(backend, op, orders):
    op.spec.hp_refinement = g.DGTDHPRefinement(orders=orders)
    hp = configure(op, [])
    state = backend.buffer(np.random.default_rng(193).normal(size=int(hp.offsets[-1]) * 6))
    return state, backend.zeros(1), backend.zeros(state.size)


def _maxwell(backend, op, n, repeats, stages):
    """Separate Maxwell evaluation from the tier-wide history and update launches."""
    red, interior = calibrate._checkerboard(op, n)
    counts = np.unique(np.geomspace(16, op.k, 10).astype(int))
    faces = np.unique(np.geomspace(96, len(interior), 5).astype(int))
    for p in DEGREES:
        for q in (0, *DEGREES):
            orders = np.where(red, p, q) if q else np.full(op.k, p)
            fields = _fields(backend, op, orders)
            operator = CompactMaxwell(backend, op)
            for count in faces if q else counts:
                cells = interior[:count] if q else np.arange(count)
                evaluate = operator.bind(*fields, elements=cells)
                values = calibrate._timings(backend, evaluate, repeats, stages)
                yield ("face" if q else "volume", p, q or p, len(cells), 1, values)


def _auxiliary(backend, op, repeats, stages):
    """Sweep real tier chunks and deduplicated face DOFs at several transfer ratios."""
    rng = np.random.default_rng(784)
    state, _, rhs = _fields(backend, op, rng.integers(5, 7, op.k))
    old, older, mean = (backend.zeros(state.size) for _ in range(3))
    strides = rng.choice([1, 2], op.k)
    width, levels = _compact_tiers(op, strides)
    chunks = np.flatnonzero(levels == 1).astype(np.int32)
    bind = backend.ab_kernel
    for size in np.unique(np.geomspace(32, chunks.size, 12).astype(int)):
        args = backend.buffer(chunks[:size]), width, state, old, older
        count = width * size
        predict = bind("tier_mean", count, "PiPPPP", *args, mean)
        step = bind("tier_step", count, "PiPPPPd", *args, rhs)

        def history():
            predict()
            step(1.0)  # A nonzero dt executes the full update using the zero RHS.

        yield "history", 0, 0, count, 1, calibrate._timings(backend, history, repeats, stages)

    # The DOF lists depend on the tier partition, not the ratio. Reuse
    # the same lists for all three ratios. Average over a complete set of
    # phases so accumulation includes both overwrite and read-modify-write.
    for donor, receiver, dofs in _compact_trace_pairs(op, strides, [1, 2]):
        for count in np.unique(np.geomspace(128, dofs.size, 12).astype(int)):
            ids = backend.buffer(dofs[:count])
            for ratio in (2, 4, 8):
                if donor > receiver:
                    kernel = bind("ab_mean", count, "PPPPPii", ids, state, old, older, mean, ratio)
                    name = "predict"
                else:
                    kernel = bind(
                        "ab_register", count, "PPPii", ids, mean, backend.zeros(count), ratio
                    )
                    name = "accumulate"

                def interval():
                    for phase in range(ratio):
                        kernel(phase)

                samples = calibrate._timings(backend, interval, repeats, stages) / ratio
                yield name, 0, 0, count, ratio, samples
                if donor < receiver:
                    publish = partial(kernel, ratio)
                    samples = calibrate._timings(backend, publish, repeats, stages)
                    yield "publish", 0, 0, count, ratio, samples


def fit(name, rows):
    """Fit Maxwell coefficients and independent per-DOF slopes and fixed costs."""
    volume = []
    auxiliary = {key: [] for key in AUXILIARY}
    for kind, p, q, count, ratio, values in rows:
        if count <= 0 or not len(values) or not np.isfinite(values).all() or np.min(values) <= 0:
            raise ValueError("Expected positive finite LTS calibration observations")
        if kind in ("volume", "face"):
            volume.append((kind, p, q, count, values))
        elif kind in auxiliary:
            auxiliary[kind].append((count, np.median(values)))
        else:
            raise ValueError(f"Unknown LTS calibration kernel {kind!r}")
    maxwell = calibrate.fit(name, volume)
    slopes, overhead = np.zeros(4), np.zeros(4)
    for i, kind in enumerate(AUXILIARY):
        if len({x for x, _ in auxiliary[kind]}) < 2:
            raise ValueError(f"Insufficient LTS {kind} observations")
        counts, times = np.asarray(auxiliary[kind]).T
        design = np.column_stack((counts, np.ones_like(counts)))
        (slopes[i], overhead[i]), _ = nnls(design / times[:, None], np.ones_like(times))
    return LTSCalibration(
        name, maxwell.volume, maxwell.face, maxwell.launch, slopes[0], slopes[1:], overhead
    )


def predict(profile, op, strides):
    """Independently enumerate the exact steady-state schedule in µs per fine tick."""
    groups = np.unique(strides)
    orders = op.hp.orders
    other = op.plus[:, :, 0] // op.n
    k, f = np.nonzero(other >= 0)
    maxwell = np.sum(profile.volume[orders] / strides)
    face = np.sum(profile.face[orders[k], orders[other[k, f]]] / strides[k])
    launches = sum(profile.launch[np.unique(orders[strides == s])].sum() / s for s in groups)
    history = np.sum(6 * np.diff(op.hp.offsets) * profile.history / strides)
    launches += np.sum(profile.overhead[0] / groups)
    exchange = 0.0
    for donor, receiver, ids in _compact_trace_pairs(op, strides, groups):
        rates = [(0, receiver)] if donor > receiver else [(1, donor), (2, receiver)]
        for part, interval in rates:
            exchange += ids.size * profile.exchange[part] / interval
            launches += profile.overhead[1 + part] / interval
    return dict(maxwell=maxwell, face=face, history=history, exchange=exchange, launches=launches)


def _schedule(backend, op, fields, strides, dt, repeats, stages):
    """Warm up with the actual two coarse intervals of RK4, then time AB cycles."""
    state, drive, rhs = fields
    span = int(strides.max())
    plan = SimpleNamespace(dt=dt, steps=span, strides=strides)
    compact = CompactMaxwell(backend, op)
    stepper = ABStepper(backend, op, plan, state, rhs, drive, None, None, compact=compact)
    evaluate = compact.bind(*fields)
    update = backend.integrator(state, backend.zeros(state.size), rhs)

    def rk_tick():
        for a, b in zip(RK_A, RK_B):
            evaluate()
            update(a, b, dt)

    cycle = partial(stepper.half_step, rk_tick)
    while not stepper.started:
        cycle()
    samples = calibrate._timings(backend, cycle, repeats, stages) / span
    if not np.isfinite(state.get()).all():
        raise FloatingPointError("Nonfinite LTS-AB3 validation fields")
    return samples


def validation_orders(op, choices, layout):
    """Pair graded and shuffled placements with identical degree histograms."""
    rank = np.argsort(1 / op.faces[:, :, 3].sum(axis=1), kind="stable")
    orders = np.empty(op.k, dtype=int)
    orders[rank] = np.repeat(choices, op.k // len(choices))
    if layout == "shuffled":
        np.random.default_rng(775).shuffle(orders)
    return orders


def holdout(backend, profile, sizes, repeats, stages, caps=(1, 8)):
    """Test degree placement and dyadic clocks on meshes excluded from fitting."""
    for n in sizes:
        op = cube(n, 6)
        for choices, layout in product(
            ((1, 2), (2, 4), (5, 6), (4, 5, 6), tuple(DEGREES)), ("graded", "shuffled")
        ):
            orders = validation_orders(op, choices, layout)
            for cap in caps:
                fields = _fields(backend, op, orders)
                limits = ab_step_limits(op, [])
                dt = limits.min()
                strides = dyadic_strides(limits, dt, cap)
                parts = predict(profile, op, strides)
                values = _schedule(backend, op, fields, strides, dt, repeats, stages)
                prediction = sum(parts.values())
                measured = np.median(values)
                yield dict(
                    n=n,
                    layout=layout,
                    degrees="".join(map(str, choices)),
                    cap=cap,
                    **{f"stride{s}": np.count_nonzero(strides == s) for s in (1, 2, 4, 8)},
                    **{f"{k}_us": v for k, v in parts.items()},
                    predicted_us=prediction,
                    measured_us=measured,
                    relative_error=abs(prediction / measured - 1),
                    cycles=stages,
                    **{f"sample{i + 1}_us": v for i, v in enumerate(values)},
                )


def compare_levels(rows):
    """Compare predicted and measured best caps on identical spatial maps.

    Cap values are maximum strides. Different caps can produce identical
    schedules, so only compare distinct schedules. Keep the highest cap
    for duplicates, preserving the four-level control for ties.
    """
    groups = {}
    for row in rows:
        key = row["n"], row["degrees"], row["layout"]
        counts = tuple(int(row[f"stride{s}"]) for s in (1, 2, 4, 8))
        schedules = groups.setdefault(key, {})
        if counts not in schedules or int(row["cap"]) > int(schedules[counts]["cap"]):
            schedules[counts] = row
    for schedules in groups.values():
        if len(schedules) == 1:
            continue
        candidates = sorted(schedules.values(), key=lambda r: -int(r["cap"]))
        baseline = float(candidates[0]["measured_us"])
        chosen = min(candidates, key=lambda r: float(r["predicted_us"]))
        best = min(candidates, key=lambda r: float(r["measured_us"]))
        yield chosen, best, baseline


def validate(backend, profile, args, path, caps):
    rows = []
    with path.open("w", newline="") as file:
        writer = None
        for row in holdout(backend, profile, args.validate, args.repeats, args.stages, caps):
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            rows.append(row)
    errors = [r["relative_error"] for r in rows]
    print(
        "Absolute relative fine-tick time error, median and maximum", np.median(errors), max(errors)
    )
    choices = list(compare_levels(rows))
    if choices:
        ratios = [chosen["measured_us"] / base for chosen, _, base in choices]
        best = [fastest["measured_us"] / base for _, fastest, base in choices]
        print("Maps with distinct clocks", len(choices))
        print(
            "Median selected and fastest measured time relative to four levels",
            np.median(ratios),
            np.median(best),
        )


def measure(device, args):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    config.sim_config = SimpleNamespace(devices={"nvcc_opts": ["-w"]})
    op = cube(args.n, 6)
    grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(0), dgtd_geometry=SimpleNamespace(op=op))
    backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
    _compile(backend, {p: ReferenceTet(p) for p in DEGREES})
    path = args.output
    path.parent.mkdir(exist_ok=True, parents=True)
    print(device.name(), driver.get_driver_version(), flush=True)
    if getattr(args, "levels_profile", None) is not None:
        profile = load_profile(args.levels_profile)
        if not isinstance(profile, LTSCalibration):
            raise ValueError("Level validation requires an LTS-AB3 calibration profile")
        validate(backend, profile, args, path, (1, 2, 4, 8))
        return
    rows = []
    with path.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "kind",
                "receiver",
                "donor",
                "count",
                "ratio",
                "stages",
                *(f"sample{i + 1}_us" for i in range(args.repeats)),
            ]
        )
        for batches in (
            _maxwell(backend, op, args.n, args.repeats, args.stages),
            _auxiliary(backend, op, args.repeats, args.stages),
        ):
            for row in batches:
                rows.append(row)
                writer.writerow([*row[:-1], args.stages, *row[-1]])
                file.flush()
    profile = fit(device.name(), rows)
    profile.save(path)
    print(profile, flush=True)
    check = path.with_name(path.stem + "-validation.csv")
    validate(backend, profile, args, check, (1, 8))


def main():
    from pycuda import driver

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--n", type=int, default=10, help="Calibration cube width in cells")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--stages", type=int, default=12, help="Units per timed CUDA graph")
    parser.add_argument("--validate", nargs="+", type=int, default=[2, 3, 4, 6, 8])
    parser.add_argument(
        "--levels-profile",
        type=Path,
        help="Skip fitting and compare one through four levels with this LTS profile",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Profile JSON path or a comparison CSV with --levels-profile",
    )
    args = parser.parse_args()
    if args.n < 5 or args.repeats < 3 or args.stages < 2 or min(args.validate) < 1:
        parser.error("Use n>=5, repeats>=3, stages>=2 and positive validation sizes")
    suffix = ".csv" if args.levels_profile is not None else ".json"
    if args.output.suffix.lower() != suffix:
        parser.error(f"Output must have a {suffix} extension")
    driver.init()
    device = driver.Device(args.gpu)
    context = device.make_context()
    try:
        measure(device, args)
    finally:
        context.pop()
        context.detach()


if __name__ == "__main__":
    main()
