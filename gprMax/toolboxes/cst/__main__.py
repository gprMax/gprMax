"""Read a CST project offline, run gprMax DGTD and publish a new CST copy."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import gprMax as g

from . import build_scene, publish, read_project
from .diagnostics import compare_scattering, write_summary
from .publish import check_target
from .scene import transient_settings


def _compare_levels(directory, report, solve):
    """Run only the predecessors of the actual, accepted final mesh."""
    accepted = [step["mesh_sha256"] for step in report["refinement"] if step["accepted"]]
    if not accepted:
        print("No refinement accepted. No mesh comparison is available.")
        return
    previous = None
    comparisons = []
    for level, mesh in enumerate([report["base_mesh_sha256"], *accepted]):
        if level == len(accepted):
            current, summary = directory, report
        else:
            current = directory / f"level_{level}"
            solve(current, level)
            summary = write_summary(current)
        if summary["mesh_sha256"] != mesh:
            raise ValueError(f"DGTD did not reproduce mesh level {level} for comparison")
        path = current / "simulation_sparameters.csv"
        if previous is not None:
            changes = compare_scattering(previous, path)
            comparisons.append(
                dict(
                    level=level,
                    both_transients_converged=last_reason == summary["reason"] == "converged",
                    channels=changes,
                )
            )
            for channel in changes:
                print(
                    f"Mesh {level-1} -> {level}, {channel['source']} to {channel['destination']}, "
                    f"max |delta S| = {channel['max_abs_delta_s']} on {channel['common_points']} frequencies"
                )
        previous, last_reason = path, summary["reason"]
    (directory / "mesh_comparison.json").write_text(
        json.dumps(comparisons, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--inspect", action="store_true", help="Print the evaluated model in SI units"
    )
    action.add_argument("--output", type=Path, help="New, unused .cst project path")
    parser.add_argument(
        "--modes-only", action="store_true", help="Mesh and solve the port cross sections"
    )
    parser.add_argument(
        "--viewer", type=Path, help="Matching HF frequency domain .cst for the published copy"
    )
    parser.add_argument("--gpu", type=int, help="CUDA device index (default CPU)")
    parser.add_argument("--order", type=int, default=2, help="DGTD polynomial order")
    parser.add_argument("--points", type=int, default=51, help="Number of S-parameter frequencies")
    parser.add_argument(
        "--anchors-ghz", type=float, nargs="+", default=(), help="Extra modal anchors"
    )
    parser.add_argument(
        "--duration-ns", type=float, help="Override the pulse-count time limit in ns"
    )
    parser.add_argument(
        "--refinements",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Maximum number of automatic local mesh refinement passes",
    )
    parser.add_argument(
        "--compare-refinements",
        action="store_true",
        help="Also solve each coarser level to measure the complex S-parameter change",
    )
    parser.add_argument("--source", type=int, nargs=2, metavar=("PORT", "MODE"))
    parser.add_argument("--volume-shape", type=int, nargs=3, default=(65, 65, 33))
    parser.add_argument(
        "--ntff-trace",
        choices=("interior", "upwind"),
        default="interior",
        help="Use the interior trace or a synchronized two-sided upwind trace for farfields",
    )
    parser.add_argument(
        "--angular-step", type=int, default=5, help="Farfield angular spacing in degrees"
    )
    args = parser.parse_args(argv)
    if args.modes_only and args.refinements:
        parser.error("Automatic mesh refinement requires a transient solve")
    if args.compare_refinements and not args.refinements:
        parser.error("--compare-refinements needs --refinements 1 or 2")
    model = read_project(args.project)
    duration, _ = transient_settings(
        model, None if args.duration_ns is None else args.duration_ns * 1e-9
    )
    if args.inspect:
        fields = asdict(model)
        del fields["settings"]
        fields["time_limit_s"] = duration
        print(json.dumps(fields, indent=2))
        return
    target = check_target(args.output)
    if args.viewer is not None and read_project(args.viewer) != replace(
        model, solver="HF Frequency Domain"
    ):
        parser.error("The frequency domain viewer must match the saved model and monitors")

    def solve(folder, level):
        scene = build_scene(
            model,
            duration=duration,
            refinements=level,
            ntff_trace=args.ntff_trace,
            order=args.order,
            points=args.points,
            anchors=[hz * 1e9 for hz in args.anchors_ghz],
            source=args.source,
            volume_shape=args.volume_shape,
            angular_step=args.angular_step,
        )
        folder.mkdir(parents=True)
        g.run(
            scenes=[scene],
            outputfile=folder / "simulation",
            geometry_only=args.modes_only,
            gpu=None if args.gpu is None else [args.gpu],
        )

    directory = target.with_name(target.stem + "_dgtd")
    solve(directory, args.refinements)
    if not args.modes_only:
        report = write_summary(directory)
    if read_project(args.project) != model:
        raise ValueError("The CST input changed during the simulation")
    output = publish(
        args.project,
        target,
        viewer=args.viewer,
        modes=directory / "cst.modes.h5",
        solution=None if args.modes_only else directory / "simulation.h5",
        scattering=[] if args.modes_only else [directory / "simulation_sparameters.csv"],
    )
    print(f"Open {output} in CST. Raw gprMax data in {directory}")
    if args.compare_refinements:
        _compare_levels(directory, report, solve)


if __name__ == "__main__":
    main()
