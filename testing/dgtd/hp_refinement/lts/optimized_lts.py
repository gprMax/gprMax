"""FP64 LTS-AB3 cavity comparisons at the same analytic quarter period.

The real ABStepper evolves each uniform or mixed space, including RK startup.
A repeated trajectory restarts the state, counters and all tier histories.
CUDA events time only the integration. Setup, graph capture and the CPU P2
pilot are recorded separately. Half-step controls retain the nominal tiers.
"""

import argparse
import csv
import sys
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.field_monitors import FieldLocator
from gprMax.dgtd.hp import bind_projection, configure
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.lts import ABStepper, ab_step_limits, dyadic_strides
from gprMax.dgtd.rk4 import RK4Stepper
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.optimization.run import PROBE
from testing.dgtd.hp_refinement.selection.run import pilot
from testing.dgtd.hp_refinement.volume.run import cube, evaluate, exact

PROFILE = Path(__file__).parent / "results" / "calibration-lts-titan-rtx.json"


def _pack(hp, initial):
    """Project to cell-ordered coefficients, sharing the solver's mass operators."""
    result = np.empty((hp.offsets[-1], 6))
    native = np.flatnonzero(np.diff(hp.offsets) == hp.n)
    result[hp.offsets[native, None] + np.arange(hp.n)] = initial[native]
    for block in hp.blocks:
        values = block.R @ initial[block.cells]
        result[hp.offsets[block.cells, None] + np.arange(values.shape[1])] = values
    return result.ravel()


def _integrate(op, initial, plan, windows, *, repeats, cuda):
    hp = op.hp
    compact = layout = None
    start = perf_counter()
    if cuda:
        from pycuda import driver, gpuarray
        from pycuda.compiler import SourceModule

        from gprMax.dgtd.cuda_graph import driven
        from gprMax.dgtd.hp_maxwell import CompactMaxwell
        from gprMax.dgtd.hp_volume import PackedVolume
        from testing.dgtd.hp_refinement.high_order.compact import MeteredCUDA

        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(0), dgtd_geometry=SimpleNamespace(op=op)
        )
        backend = MeteredCUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        if hp is not None and (hp.active or op.spec.hp_refinement.cost_profile is not None):
            layout = PackedVolume(op)
            compact = CompactMaxwell(backend, op)
            initial = _pack(hp, initial)
    else:
        backend = OpenMP(1)
    initial = np.ascontiguousarray(initial).ravel()
    state = backend.buffer(initial.copy())
    rhs = backend.zeros(state.size)
    drive = backend.zeros(1)
    storage = [backend.zeros(1), backend.zeros(1)]
    flux = None if cuda else backend.zeros(op.k * op.nf * 24)
    update = backend.integrator(state, backend.zeros(state.size), rhs)
    if compact is None:
        maxwell = backend.maxwell(op, state, drive, flux, rhs, storage)
        project = bind_projection(backend, op, rhs, 6)
    else:
        maxwell = compact.bind(state, drive, rhs)
        project = None

    def stage(a, b, dt):
        if project is not None:
            project()
        update(a, b, dt)

    rk = RK4Stepper(maxwell, stage, None, (), None, dynamic_wall=False)
    tick = partial(rk.step, 0.0, plan.dt)
    ab = ABStepper(backend, op, plan, state, rhs, drive, flux, storage, compact=compact)
    step = partial(ab.half_step, tick)
    startup = min(windows, (ab.startup_ticks + plan.steps - 1) // plan.steps)
    if cuda:
        driver.Context.synchronize()
    setup_ms = 1000 * (perf_counter() - start)
    graph = None
    if cuda:
        before, split, after = driver.Event(), driver.Event(), driver.Event()
        # Capture only the repeatable schedule, as in standalone._advance.
        for _ in range(startup):
            step()
        driver.Context.synchronize()
        if ab.started:
            start = perf_counter()
            graph = driven(backend, step, None, windows - startup)
            setup_ms += 1000 * (perf_counter() - start)
    advance = graph or step
    samples, steady, wall = [], [], []
    final = None
    try:
        for _ in range(repeats):
            # Two complete startup spans overwrite both past fields on every tier.
            # The first accumulation phase overwrites each cross-tier register.
            ab.startup_ticks_done = 0
            if cuda:
                state.set(initial)
                before.record()
            else:
                state[:] = initial
            started = perf_counter()
            for _ in range(startup):
                step()
            if cuda:
                split.record()
            else:
                split = perf_counter()
            for _ in range(windows - startup):
                advance()
            if cuda:
                after.record()
                after.synchronize()
            end = perf_counter()
            wall.append(1000 * (end - started))
            samples.append(after.time_since(before) if cuda else wall[-1])
            steady.append(after.time_since(split) if cuda else 1000 * (end - split))
            values = state.get() if cuda else state.copy()
            if final is not None:
                np.testing.assert_array_equal(values, final)
            final = values
    finally:
        if graph:
            graph.close()
    if layout:
        final = layout.expand(final, 0, op.k).ravel()
    return final, dict(
        backend="CUDA" if cuda else "OpenMP",
        compact=compact is not None,
        graph=graph is not None,
        repeats=repeats,
        setup_ms=setup_ms,
        startup_windows=startup,
        rk_ticks=min(windows * plan.steps, ab.startup_ticks),
        loop_ms=np.median(samples),
        loop_min_ms=min(samples),
        loop_max_ms=max(samples),
        loop_wall_ms=np.median(wall),
        steady_ms=np.median(steady),
        array_bytes=backend.array_bytes if cuda else "",
        register_bytes=getattr(ab, "register_bytes", ""),
    )


def _advance(op, initial, steps, dt, *, limits, m, cuda, repeats, factor):
    ticks = 1 << (op.spec.lts_levels - 1)
    h = dt / ticks
    strides = dyadic_strides(limits, h * factor, ticks)
    if op.hp is not None:
        strides[op.hp.fast] = 1
        if getattr(op.spec.hp_refinement, "auto_lts_levels", False):
            from gprMax.dgtd.hp_lts_work import optimize_schedule

            strides = optimize_schedule(op, strides, h * factor)
    assert (strides * h <= limits * (1 + 1e-12)).all()
    plan = SimpleNamespace(dt=h, steps=ticks, strides=strides)
    final, timing = _integrate(op, initial, plan, steps, repeats=repeats, cuda=cuda)
    ids, w = FieldLocator(op).locate(np.array([PROBE]))
    value = w[0] @ final.reshape(op.k, op.n, 6)[ids[0]]
    target = exact(np.array([[PROBE]]), np.pi / 2, m)[0, 0]
    probe_error = np.linalg.norm(value - target) / np.linalg.norm(target)
    other = op.plus[:, :, 0] // op.n
    i, f = np.nonzero(other > np.arange(op.k)[:, None])
    j = other[i, f]
    orders = op.hp.orders if op.hp is not None else np.full(op.k, op.spec.order)
    return final, dict(
        **timing,
        probe_error=probe_error,
        fine_dt=h,
        fine_ticks=steps * ticks,
        mixed_faces=np.count_nonzero(orders[i] != orders[j]),
        cross_tier_faces=np.count_nonzero(strides[i] != strides[j]),
        **{f"stride{s}": np.count_nonzero(strides == s) for s in (1, 2, 4, 8)},
    )


def _operator(n, order, levels, grade):
    op = cube(n, order, grade=grade)
    op.spec.time_integrator = "lts-ab3"
    op.spec.lts_levels = levels
    return op


def study(
    n,
    m,
    profile=PROFILE,
    *,
    minimum=2,
    levels=4,
    grade=4,
    cuda=False,
    repeats=1,
    factors=(1,),
    auto=False,
):
    """Compare degree maps or isolate the effect of a post-selection tier cap."""
    start = perf_counter()
    indicators = pilot(n, m, grade=grade)
    pilot_ms = 1000 * (perf_counter() - start)
    current = _DegreePolicy(selector="cost", min_order=minimum, refine_fraction=1 / 3)
    full = replace(current, cost_profile=profile, work_reference="arithmetic")
    price = WorkModel(_operator(n, 6, levels, grade), full)
    baseline = price.total(6)
    policies = {
        "P5": None,
        "P6": None,
        "current": current,
        "calibrated": replace(full, work_reference="legacy"),
        "guarded": full,
    }
    if auto:
        policies = {"guarded": full, "auto": replace(full, auto_lts_levels=True)}
    reference = None
    for label, policy in policies.items():
        start = perf_counter()
        op = _operator(n, 5 if label == "P5" else 6, levels, grade)
        assembly_ms = 1000 * (perf_counter() - start)
        op.spec.hp_refinement = policy
        start = perf_counter()
        hp = configure(op, [], pilot=indicators if policy else None)
        selection_ms = 1000 * (perf_counter() - start)
        orders = hp.orders if hp else np.full(op.k, op.spec.order, dtype=int)
        hist = np.bincount(orders, minlength=7)
        work = price.total(orders)
        if hp:
            stats = hp.selection
            assert stats["predicted_work"] <= stats["work_budget"] * (1 + 1e-12)
            if label == "current":
                reference = orders.copy()
            elif label in ("guarded", "auto"):
                if reference is None:
                    reference = hp.estimates["arithmetic_orders"]
                np.testing.assert_array_equal(hp.estimates["arithmetic_orders"], reference)
                np.testing.assert_allclose(stats["work_budget"], price.total(reference), rtol=1e-12)
                assert stats["predicted_error"] <= stats["arithmetic_error"] * (1 + 1e-12)
                if label == "guarded":
                    guarded = orders.copy()
                else:
                    np.testing.assert_array_equal(guarded, orders)
        limits = ab_step_limits(op, [])
        # Reprice every map with one device model. For uniform controls,
        # timings use the native uniform kernels while this estimate uses
        # the equivalent one-degree compact operator.
        info, estimates = {}, {}
        price.lts.report(price, orders, info, estimates)
        nominal = dyadic_strides(limits, limits.min(), price.ticks)
        np.testing.assert_array_equal(estimates["predicted_stride"], nominal)
        details = dict(
            degree_tiers=info["active_degree_tiers"],
            launch_fraction=info["launch_work"] / work,
            history_fraction=info["history_work_total"] / work,
            exchange_fraction=info["exchange_work_total"] / work,
        )
        if policy is not None and policy.cost_profile is not None:
            np.testing.assert_allclose(stats["predicted_work"], work, rtol=1e-12)
            np.testing.assert_array_equal(hp.estimates["predicted_stride"], nominal)
        # evaluate rounds the number of output intervals up and holds the
        # analytic end time fixed. One interval spans 2**(levels-1) fine ticks.
        op.dt_limit = limits.min() * price.ticks
        for factor in factors:
            advance = partial(
                _advance, limits=limits, m=m, cuda=cuda, repeats=repeats, factor=factor
            )
            row = evaluate(op, n, label, factor, advance=advance, m=m)
            assert np.isfinite(row["field_error"] + row["probe_error"])
            assert 0 < row["energy_ratio"] <= 1 + 1e-8
            # Half-step controls keep the nominal tiers, so halve the
            # time step only after evaluating the discrete schedule.
            clock = 1 / (row["fine_dt"] * factor)
            work_rate = price.local(orders, clock=clock).sum()
            if auto:
                details["selected_lts_levels"] = levels
                if label == "auto":
                    cap = hp.selection["selected_lts_levels"]
                    costs = hp.estimates["level_work"]
                    np.testing.assert_allclose(costs[-1], work_rate, rtol=1e-12)
                    work_rate = hp.selection["scheduled_work"]
                    np.testing.assert_allclose(costs[cap - 1], work_rate, rtol=1e-12)
                    assert work_rate <= costs[-1] * (1 + 1e-12)
                    details["selected_lts_levels"] = cap
            scale = factor / (2000 * np.hypot(m, 1))
            yield dict(
                mode=f"TM{m}10",
                floor=minimum,
                levels=levels,
                grade=grade,
                **row,
                assembly_ms=assembly_ms,
                pilot_ms=pilot_ms if policy else 0,
                selection_ms=selection_ms if policy else 0,
                predicted_ms=work * scale,
                scheduled_ms=work_rate * scale,
                work_ratio=work / baseline,
                **details,
                **{f"p{p}": hist[p] for p in range(2, 7)},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--gpu", type=int)
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Compare guarded degrees with and without the automatic tier cap",
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 6])
    parser.add_argument("--modes", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--floors", type=int, choices=range(2, 6), nargs="+", default=[2, 3])
    parser.add_argument("--levels", type=int, choices=range(1, 5), nargs="+", default=[4])
    parser.add_argument("--grades", type=int, nargs="+", default=[4])
    parser.add_argument("--substeps", type=int, nargs="+", default=[1])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.sizes, *args.modes, *args.substeps, *args.grades, args.repeats) < 1:
        parser.error("Use positive mesh sizes, modes, time subdivisions and repeat counts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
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
            for n, m, low, levels, grade in product(
                args.sizes, args.modes, args.floors, args.levels, args.grades
            ):
                for row in study(
                    n,
                    m,
                    args.profile,
                    minimum=low,
                    levels=levels,
                    grade=grade,
                    auto=args.auto,
                    cuda=context is not None,
                    repeats=args.repeats,
                    factors=args.substeps,
                ):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    print(
                        n,
                        m,
                        low,
                        levels,
                        row["policy"],
                        row["substeps"],
                        row["loop_ms"],
                        row["field_error"],
                        flush=True,
                    )
    finally:
        if context is not None:
            context.pop()
            context.detach()


if __name__ == "__main__":
    main()
