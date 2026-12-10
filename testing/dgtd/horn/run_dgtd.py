"""Run the standalone WR-90 horn on its fitted tetrahedral mesh."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from testing.dgtd.runner import case_parser, run_case

import gprMax as g
from examples.features.subgrids.dgtd_horn import build_scene


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument("--preset", choices=g.DGTDMesh.presets, default="coarse", help="DG mesh preset")
    args = parser.parse_args()
    run_case(build_scene(preset=args.preset), args, "dgtd")
