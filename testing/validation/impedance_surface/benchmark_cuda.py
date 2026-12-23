"""Measure complete Yee solves and isolated surface updates on the same box.

Run from the checkout with

    python -m testing.validation.impedance_surface.benchmark_cuda --gpu 0 --cpu

The first solve warms up each model. GPU timings use synchronized CUDA events.
CPU timings use a monotonic clock. Sparse trials repeat just the boundary
update with fixed magnetic fields after the last solve, measuring throughput.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import gprMax as g
from gprMax.solvers import Solver
from testing.benchmarking.benchmark_impedance_box import SurfaceCase, build_scene


def _sparse_us(updates, count, gpu):
    """Measure a batch in the solver's active CUDA context or OpenMP process."""
    if gpu:
        start, end = updates.drv.Event(), updates.drv.Event()
        start.record()
    else:
        started = perf_counter()
    for _ in range(count):
        updates.update_impedance_surfaces()
    if gpu:
        end.record()
        end.synchronize()
        return 1e3 * start.time_till(end) / count
    return 1e6 * (perf_counter() - started) / count


def _measure(case, args, directory, gpu):
    scene = build_scene(
        args.cells,
        args.iterations,
        args.threads,
        case,
        fit_fmin_hz=1e9,
        fit_fmax_hz=200e9,
        fit_tolerance=0.03,
    )
    # Drive the wall after a short propagation through vacuum, outside the PML.
    mid = args.cells * 0.5e-3
    face = mid / 2
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=15e9, id="pulse"))
    scene.add(g.HertzianDipole(p1=(face - 0.003, mid, mid), polarisation="z", waveform_id="pulse"))
    scene.add(g.Rx(p1=(face - 0.001, mid, mid), id="probe", outputs=["Ez"]))
    backend = "cuda" if gpu else "cpu"
    result = dict(backend=backend, case=case.key, full_solve_s=[], sparse_update_us=[])
    solve = Solver._solve

    def record(solver, iterator):
        # Record the ordinary solve before Solver.solve releases the device.
        solve(solver, iterator)
        updates = solver.updates
        result["full_solve_s"].append(float(solver.solvetime))
        if len(result["full_solve_s"]) != args.repeats + 1:
            return
        if gpu:
            result["device"] = updates.dev.name()
        system = updates.grid.impedance_surfaces
        if system is None:
            if case.kind != "none":
                raise RuntimeError("Expected a compiled impedance boundary")
            return
        model = updates.grid.surface_impedance_models[system.model_ids[0]]
        result.update(edges=system.edge_count, ports=system.port_count, poles=model.order)
        if case.requested_order and model.order != case.requested_order:
            raise RuntimeError(f"Expected {case.requested_order} poles, got {model.order}")
        for _ in range(10):
            updates.update_impedance_surfaces()
        result["sparse_update_us"] = [
            _sparse_us(updates, args.batch, gpu) for _ in range(args.repeats)
        ]

    with patch.object(Solver, "_solve", record), patch(
        "gprMax.user_objects.cmds_multiuse.plot_good_conductor_surface_impedance_fit"
    ):
        g.run(
            scenes=[scene],
            n=args.repeats + 1,
            geometry_fixed=True,
            gpu=[args.gpu] if gpu else None,
            outputfile=directory / f"{backend}_{case.key}",
            cpu_precision=args.precision,
            gpu_precision=args.precision,
            hide_progress_bars=True,
            log_level=40,
        )
    result["warmup_s"] = result["full_solve_s"].pop(0)
    result["step_us"] = median(result["full_solve_s"]) * 1e6 / args.iterations
    if result["sparse_update_us"]:
        result["sparse_median_us"] = median(result["sparse_update_us"])
        result["million_edges_per_s"] = result["edges"] / result["sparse_median_us"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Also time the CPU Cython solver")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--precision", choices=("single", "double"), default="single")
    parser.add_argument("--cells", type=int, default=80)
    parser.add_argument("--orders", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--batch", type=int, default=200, help="Sparse calls per timing trial")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("cuda_impedance.json"))
    args = parser.parse_args()
    if args.cells < 40 or args.cells % 4:
        parser.error("--cells must be a multiple of four, at least 40")
    if min(args.threads, args.iterations, args.batch, args.repeats) <= 0:
        parser.error("Thread, iteration, batch and repeat counts must be positive")
    if any(not 1 <= order <= 64 for order in args.orders):
        parser.error("Use Foster orders from 1 through 64")
    if args.cpu:
        from gprMax.impedance_surfaces import _cython_update

        if _cython_update is None:
            raise RuntimeError("Build the Cython impedance extension for CPU timings")
    cases = [
        SurfaceCase("baseline", "none"),
        SurfaceCase("resistance", "resistance"),
        *(SurfaceCase(f"order_{n}", "metal", n) for n in dict.fromkeys(args.orders)),
    ]
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        for gpu in [True, False] if args.cpu else [True]:
            for case in cases:
                row = _measure(case, args, Path(tmp), gpu)
                rows.append(row)
                print(
                    f"{row['backend']:4s} {case.key:12s}  step {row['step_us']:9.2f} us  "
                    f"sparse {row.get('sparse_median_us', 0):8.2f} us",
                    flush=True,
                )
    report = dict(settings={**vars(args), "output": str(args.output)}, results=rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
