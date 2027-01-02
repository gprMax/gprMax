"""PEC sphere voxelized on a 3:1 refined Yee Huygens subgrid."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import gprMax as g
from examples.dgtd.pec_sphere.sampling import RADIUS
from examples.dgtd._shared.runner import case_parser, run_case
from examples.dgtd_subgrid.pec_sphere.host import CENTER, INNER_HI, INNER_LO, SPACING, build_host


def build_scene(empty=False, geometry_only=False):
    scene = build_host()
    fine = g.SubGridHSG(
        id="sphere", p1=INNER_LO, p2=INNER_HI, ratio=3, is_os_sep=2, subgrid_pml_thickness=18
    )
    if not empty:
        fine.add(g.Sphere(p1=CENTER, r=RADIUS, material_id="pec", averaging="n"))
    # Sample just beyond the sphere in the fine grid's total-field region.
    fine.add(g.Rx(p1=(0.0775, CENTER[1], CENTER[2]), id="fine_probe", outputs=("Ez",)))
    if geometry_only:
        fine.add(
            g.GeometryView(
                p1=INNER_LO,
                p2=INNER_HI,
                dl=(SPACING / 3,) * 3,
                filename="fdtd_hsg_working_volume",
                output_type="n",
            )
        )
    scene.add(fine)
    return scene


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument("--empty", action="store_true", help="Leave the refined Yee grid in vacuum")
    args = parser.parse_args()
    stem = "fdtd_hsg_r3_empty" if args.empty else "fdtd_hsg_r3"
    run_case(build_scene(args.empty, args.geometry_only), args, stem, yee_subgrid=True)
