"""Run DGTD on a saved CST project. Results go in a folder named after
the project. For example, antenna.cst uses antenna/Result for CST data
and antenna/DGTD for solver files. DGTD uses its own mesh,
time window and stopping criteria. Existing results are never replaced.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .project import read_project
from .runner import run_project
from .scene import DEFAULT_ROUND_TRIPS, _resolve_transient
from .terminals import feed_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Path to your existing .cst file")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--inspect", action="store_true", help="Print the model and DGTD settings without running"
    )
    action.add_argument("--output", type=Path, help="Write a separate project at an unused .cst path")
    parser.add_argument(
        "--modes-only",
        action="store_true",
        help="Mesh and solve the port cross sections",
    )
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--energy-db", type=float, default=-40, help="Residual energy relative to its peak (default -40 dB)"
    )
    policy.add_argument("--no-convergence", action="store_true", help="Use the full time window")
    parser.add_argument(
        "--dft-tolerance", type=float, default=1e-3,
        help="Maximum relative change in the complex DFT (default 0.001)",
    )
    parser.add_argument(
        "--consecutive", type=int, default=3,
        help="Successive checks that must meet both thresholds (default 3)",
    )
    parser.add_argument("--pml-mm", type=float, default=20)
    parser.add_argument("--curvature-points", type=int, help="Target mesh edges per circle")
    parser.add_argument("--max-size-mm", type=float, help="Maximum tetrahedron size")
    parser.add_argument("--precision", default="native", choices=("native", "mixed"))
    parser.add_argument("--gpu", type=int, help="CUDA device index (default CPU)")
    parser.add_argument("--order", type=int, default=2, help="DGTD polynomial order")
    parser.add_argument(
        "--points",
        type=int,
        help="Override the saved uniform sweep (fallback 51 points)",
    )
    parser.add_argument(
        "--anchors-ghz", type=float, nargs="+", default=(), help="Extra modal anchors"
    )
    parser.add_argument(
        "--duration-ns", type=float,
        help="Override the automatic time limit in ns (the longer of 20 pulse widths and the round-trip estimate)",
    )
    parser.add_argument(
        "--round-trips", type=int, default=DEFAULT_ROUND_TRIPS,
        help="Number of round trips along the physical domain diagonal for the automatic limit (default %(default)s)",
    )
    parser.add_argument(
        "--refinements",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Maximum number of automatic local mesh refinement passes (default 0)",
    )
    parser.add_argument(
        "--compare-refinements",
        action="store_true",
        help="Also solve each coarser level to measure the complex S-parameter change",
    )
    excitation = parser.add_mutually_exclusive_group()
    excitation.add_argument("--source", type=int, nargs=2, metavar=("PORT", "MODE"))
    excitation.add_argument(
        "--drive",
        type=float,
        nargs=5,
        action="append",
        metavar=("PORT", "MODE", "AMPLITUDE", "PHASE_DEG", "DELAY_NS"),
    )
    parser.add_argument(
        "--angular-step",
        type=int,
        default=5,
        help="Farfield angular spacing in degrees",
    )
    feeds = parser.add_argument_group(
        "DGTD line, sheet and volume feeds",
        "For line terminals, radius starts at c/(100*fmax) in SI units, "
        "limited by PEC contact size and parallel terminal spacing. "
        "Face ports use fitted sheets of the picked width. Supply a thickness for a volume. "
        "Override one dimension per terminal in mm. Loads are numbered from 1 in history order.",
    )
    feeds.add_argument(
        "--fixed-feed-mesh",
        action="store_true",
        help="Skip automatic local sizing around feeds for fixed-mesh comparisons",
    )
    feeds.add_argument(
        "--face-thickness-mm",
        type=float,
        nargs=2,
        action="append",
        default=[],
        metavar=("PORT", "SIZE"),
        help="Extrude a CST face port into a volume of this total thickness in mm (default: fitted sheet)",
    )
    for kind, number, help_text in (
        ("feed", "PORT", "Discrete line port"),
        ("load", "LOAD", "Lumped element"),
    ):
        for dimension, shape in (("width", "square"), ("radius", "line"), ("cylinder-radius", "volume")):
            feeds.add_argument(
                f"--{kind}-{dimension}-mm",
                type=float,
                nargs=2,
                action="append",
                default=[],
                metavar=(number, dimension.upper()),
                help=f"{help_text} {shape} {dimension} in mm",
            )
    args = parser.parse_args(argv)
    if args.modes_only and args.refinements:
        parser.error("Automatic mesh refinement requires a transient solve")
    if args.compare_refinements and not args.refinements:
        parser.error("--compare-refinements needs --refinements 1 or 2")
    time_options = dict(
        duration=None if args.duration_ns is None else args.duration_ns * 1e-9,
        round_trips=args.round_trips,
        energy_db=None if args.no_convergence else args.energy_db,
        dft_tolerance=args.dft_tolerance,
        consecutive=args.consecutive,
    )

    def dimensions(entries):
        values = {}
        for number, size in entries:
            if not number.is_integer() or number < 1 or number in values:
                parser.error("Use distinct positive integer port or load numbers")
            values[int(number)] = size * 1e-3
        return values

    feed_options = dict(
        feed_widths=dimensions(args.feed_width_mm),
        feed_radii=dimensions(args.feed_radius_mm),
        feed_cylinder_radii=dimensions(args.feed_cylinder_radius_mm),
        load_cylinder_radii=dimensions(args.load_cylinder_radius_mm),
        face_thicknesses=dimensions(args.face_thickness_mm),
        load_radii=dimensions(args.load_radius_mm),
        load_widths=dimensions(args.load_width_mm),
    )
    if args.inspect:
        model = read_project(args.project)
        duration, stopping, limits = _resolve_transient(model, **time_options, **feed_options)
        fields = asdict(model)
        del fields["settings"]
        fields["sweep_points"] = args.points if args.points is not None else model.sweep_points
        fields["time_limit_s"] = duration
        fields["automatic_limits"] = limits
        fields["dgtd"] = dict(
            field_order=args.order,
            refinements=args.refinements,
            max_size_m=None if args.max_size_mm is None else args.max_size_mm * 1e-3,
            pml_m=args.pml_mm * 1e-3,
            convergence=asdict(stopping) if stopping and not args.modes_only else None,
        )
        fields["feed_refinement"] = not args.fixed_feed_mesh
        fields["volume_feeds"] = feed_report(
            model, curvature_points=args.curvature_points, **feed_options
        )
        print(json.dumps(fields, indent=2))
        return
    drives = None
    if args.drive:
        drives = {}
        for port, mode, amplitude, phase, delay in args.drive:
            if not port.is_integer() or not mode.is_integer() or (port, mode) in drives:
                parser.error("Use distinct integer port and mode pairs")
            drives[int(port), int(mode)] = amplitude, phase, delay * 1e-9
    output = run_project(
        args.project,
        args.output,
        gpu=args.gpu,
        modes_only=args.modes_only,
        source=args.source,
        drives=drives,
        points=args.points,
        order=args.order,
        refinements=args.refinements,
        compare_refinements=args.compare_refinements,
        anchors=tuple(hz * 1e9 for hz in args.anchors_ghz),
        angular_step=args.angular_step,
        **time_options,
        pml=args.pml_mm * 1e-3,
        max_size=None if args.max_size_mm is None else args.max_size_mm * 1e-3,
        precision=args.precision,
        curvature_points=args.curvature_points,
        feed_refinement=not args.fixed_feed_mesh,
        **feed_options,
    )
    print(f"DGTD files in {output.with_suffix('') / 'DGTD'}")
    print(f"Open {output} in CST.")


if __name__ == "__main__":
    main()
