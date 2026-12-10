"""PEC sphere on a Yee host with either direct-flux or two-surface DGTD coupling."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import gprMax as g
from testing.dgtd.pec_sphere.sampling import RADIUS
from testing.dgtd.runner import case_parser, run_case
from testing.dgtd.subgrid.host import CENTER, INNER_HI, INNER_LO, build_host


def build_scene(coupling, order=2, empty=False):
    scene = build_host()
    region = g.SubGridDGTD(p1=INNER_LO, p2=INNER_HI, id="sphere", coupling=coupling)
    region.add(g.Sphere(p1=CENTER, r=RADIUS, material_id="free_space" if empty else "pec"))
    region.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, max_size=0.008, boundary_size=0.004))
    region.add(g.DGTDSolver(field_order=order))
    if coupling == "huygens":
        region.add(g.PMLThickness(thickness_m=0.015))
    scene.add(region)

    return scene


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument("--coupling", choices=("direct", "huygens"), default="direct")
    parser.add_argument("--order", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--empty", action="store_true", help="Fill the sphere with vacuum")
    args = parser.parse_args()
    name = f"{args.coupling}_p{args.order}" + ("_empty" if args.empty else "")
    run_case(build_scene(args.coupling, args.order, args.empty), args, name)
