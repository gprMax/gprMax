"""Run the 3D example with trial meshes for the connectivity controls."""

import argparse
import json
from pathlib import Path

import gprMax as g
from examples.dgtd.hp_refinement.volume import compare, scene, solve

__all__ = ["compare", "scene", "solve"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=int)
    parser.add_argument(
        "--large", action="store_true", help="Use a 100 mm cube and a longer pilot"
    )
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--gpu", type=int)
    backend.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    if args.resolution is None:
        args.resolution = 16 if args.large else 14
    hp = g.DGTDHPRefinement(calibration="refresh", save_trial_meshes=True)
    print(json.dumps(solve(hp=hp, **vars(args)), indent=2))
