"""Command-line conventions shared by the standalone validation cases."""

import argparse
import logging
from pathlib import Path

import gprMax as g
from gprMax.dgtd import INTERFACE_MATCHING, STANDALONE_INTEGRATORS, SUBGRID_INTEGRATORS


def case_parser(script, description):
    default = Path("runs") / Path(script).resolve().parent.name
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output", type=Path, default=default, help=f"Output directory (default: {default})"
    )
    parser.add_argument(
        "--gpu", type=int, metavar="INDEX", help="CUDA device index (default: Cython/OpenMP)"
    )
    parser.add_argument(
        "--geometry-only", action="store_true", help="Build geometry without time stepping"
    )
    return parser


def add_interface_matching(parser, default="none"):
    parser.add_argument(
        "--interface-matching",
        choices=INTERFACE_MATCHING,
        default=default,
        help="Yee interface matching (default: %(default)s)",
    )


def add_lts_levels(parser):
    parser.add_argument(
        "--lts-levels",
        type=int,
        choices=range(1, 5),
        default=4,
        help="Maximum number of local step sizes for LTS (default 4, 1 for uniform steps)",
    )


def dgtd_parser(script, description, *, allow_subgrid=False):
    parser = case_parser(script, description)
    choices = ("auto",) + STANDALONE_INTEGRATORS
    add_lts_levels(parser)
    parser.add_argument(
        "--mesh-refinement",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the default mesh refinement pilot before the main solve",
    )
    if allow_subgrid:
        choices += SUBGRID_INTEGRATORS
    parser.add_argument(
        "--integrator",
        choices=choices,
        default="auto",
        help="Standalone default is lts-ab3"
        + (". Coupled default is lts-verlet" if allow_subgrid else ""),
    )
    return parser


def run_case(scene, args, stem, *, yee_subgrid=False):
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.output / stem
    # Keep the model's original solve timer alongside the data for refinement studies.
    logger = logging.getLogger("gprMax.model")
    handler = logging.FileHandler(args.output / (stem + ".log"), mode="w", encoding="utf-8")
    logger.addHandler(handler)
    try:
        g.run(
            scenes=[scene],
            outputfile=prefix,
            geometry_only=args.geometry_only,
            cpu_precision="double",
            gpu_precision="double",
            hide_progress_bars=True,
            **({"subgrid": True, "autotranslate": True} if yee_subgrid else {}),
            **({} if args.gpu is None else {"gpu": [args.gpu]}),
        )
    finally:
        logger.removeHandler(handler)
        handler.close()
    return prefix
