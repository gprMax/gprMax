"""Read a CST project offline, run gprMax DGTD and publish a new CST copy."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import gprMax as g

from . import build_scene, publish, read_project
from .publish import check_target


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
    parser.add_argument("--duration-ns", type=float, default=8.0)
    parser.add_argument("--source", type=int, nargs=2, metavar=("PORT", "MODE"))
    parser.add_argument("--volume-shape", type=int, nargs=3, default=(65, 65, 33))
    parser.add_argument(
        "--angular-step", type=int, default=5, help="Farfield angular spacing in degrees"
    )
    args = parser.parse_args(argv)
    model = read_project(args.project)
    if args.inspect:
        fields = asdict(model)
        del fields["settings"]
        print(json.dumps(fields, indent=2))
        return
    target = check_target(args.output)
    if args.viewer is not None and read_project(args.viewer) != replace(
        model, solver="HF Frequency Domain"
    ):
        parser.error("The frequency domain viewer must match the saved model and monitors")
    scene = build_scene(
        model,
        duration=args.duration_ns * 1e-9,
        order=args.order,
        points=args.points,
        anchors=[hz * 1e9 for hz in args.anchors_ghz],
        source=args.source,
        volume_shape=args.volume_shape,
        angular_step=args.angular_step,
    )
    directory = target.with_name(target.stem + "_dgtd")
    directory.mkdir(parents=True)
    g.run(
        scenes=[scene],
        outputfile=directory / "simulation",
        geometry_only=args.modes_only,
        gpu=None if args.gpu is None else [args.gpu],
    )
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


if __name__ == "__main__":
    main()
