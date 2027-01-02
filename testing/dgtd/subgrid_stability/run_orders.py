"""Long-time energy test for a curved PEC inclusion and broadband matching."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from testing.dgtd.subgrid_stability.run_dgtd import run


def sweep(output, gpu, orders, steps, interval, geometry_order="auto", refine=True):
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        pid=os.getpid(),
        command=sys.argv,
        gpu=gpu,
        steps=steps,
        interval=interval,
        orders=orders,
        geometry_order=geometry_order,
        mesh_refinement=refine,
        status="running",
        completed=[],
    )
    path = output / "manifest.json"

    def save():
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False))

    save()
    try:
        for p in orders:
            q = min(p, 3) if geometry_order == "auto" else geometry_order
            tag = f"p{p}_q{q}"
            print(f"Starting {tag}", flush=True)
            report = run(
                output / tag,
                p,
                steps,
                interval,
                gpu,
                sphere=True,
                wide=True,
                host_courant=1.0,
                interface_matching="auto",
                geometry_order=geometry_order,
                integrator="auto",
                mesh_refinement=refine,
            )
            if (
                report["outcome"] != "completed"
                or report["last_sample_step"] != steps
                or report["geometry_order"] != q
                or report["interface_matching"] != "broadband"
                or report["time_integrator"] != "lts-verlet"
                or report["lts_levels"] != 4
            ):
                raise ValueError(f"Incomplete stability run for {tag}")
            data = np.genfromtxt(output / tag / f"dgtd_subgrid_p{p}.csv", delimiter=",", names=True)
            time = data["time_s"]
            invariant = data["modified_energy_J"]
            early = (time >= 2e-9) & (time <= 6e-9)
            if not np.isfinite(invariant).all() or not early.any() or time[-1] < 10e-9:
                raise ValueError("Need a finite energy record spanning at least 10 ns")
            deviation = np.max(abs(invariant[time >= 2e-9] / np.median(invariant[early]) - 1))
            if not np.isfinite(deviation) or deviation > 1.0e-9:
                raise ValueError(f"Unexpected energy deviation {deviation:g} for {tag}")
            report["max_relative_invariant_deviation"] = float(deviation)
            manifest["completed"].append(report)
            save()
            print(tag, "max relative drift", deviation, flush=True)
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--orders", type=int, choices=range(1, 5), nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--geometry-order", choices=("auto", "1", "2", "3"), default="auto")
    parser.add_argument("--no-refinement", action="store_true")
    args = parser.parse_args()
    q = "auto" if args.geometry_order == "auto" else int(args.geometry_order)
    if len(args.orders) != len(set(args.orders)):
        parser.error("Provide each order only once")
    sweep(args.output, args.gpu, args.orders, args.steps, args.interval, q, not args.no_refinement)
