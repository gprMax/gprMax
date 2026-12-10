"""Run PEC sphere scattering with gprMax DGTD."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from testing.dgtd.runner import case_parser

import gprMax as g
from testing.dgtd.pec_sphere.sampling import CENTER, receivers, run_sphere


def build_scene(folder, case, size):
    scene = g.Scene()
    scene.add(g.TimeWindow(time=2.4e-9))
    geo = folder / (case + ".geo")
    geo.write_text(f"h={size:g};\n" + Path(__file__).with_name("pec_sphere_p2.geo").read_text())
    region = g.DGTDDomain(p1=(0.036,) * 3, p2=(0.126,) * 3, id="sphere")
    region.add(g.GmshGeometry(geo, length_scale=1e-3))
    region.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, max_size=size * 1e-3))
    region.add(g.DGTDSolver(field_order=2))
    region.add(g.PMLThickness(thickness_m=0.015))
    region.add(g.ScatteredRickerPlaneWave(frequency=3.5e9, origin=(CENTER,) * 3, delay=0.55e-9))
    receivers(region, True)
    scene.add(region)
    return scene


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument("--size-mm", type=float, default=6, help="DG bulk mesh cap in mm (default: 6)")
    args = parser.parse_args()
    run_sphere(build_scene, args, "dg")
