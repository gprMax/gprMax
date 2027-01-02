"""Compare a fine inset-fed patch mesh with automatic local refinement."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.dgtd.mesh_refinement.inset import build_scene
from examples.dgtd._shared.runner import case_parser, run_case

if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument("--case", choices=("base", "refined", "both"), default="both")
    args = parser.parse_args()
    cases = ("base", "refined") if args.case == "both" else (args.case,)
    for name in cases:
        if not args.geometry_only and (args.output / (name + ".h5")).exists():
            raise FileExistsError(f"Choose a new --output directory for {name}")
        run_case(build_scene(mesh_refinement=name == "refined"), args, name)
