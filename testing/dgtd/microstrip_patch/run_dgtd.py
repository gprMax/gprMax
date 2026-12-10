"""Run the coax-fed microstrip patch antenna with gprMax DGTD."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from testing.dgtd.runner import case_parser, run_case

import gprMax as g
from testing.dgtd.microstrip_patch.antenna import add_antenna


def build_scene():
    model = g.Scene()
    model.add(g.TimeWindow(time=5e-9))
    model.add(g.OMPThreads(n=4))
    region = g.DGTDDomain(p1=(0,) * 3, p2=(0.080,) * 3)
    region.add(g.DGTDMesh(preset="coarse", max_frequency=5.5e9, max_size=0.005, curvature_points=20))
    region.add(g.PMLThickness(thickness_m=0.009))
    add_antenna(region, port_options=dict(pml_backing=0.004, launch_offset=0.0015))
    model.add(region)
    return model


if __name__ == "__main__":
    args = case_parser(__file__, __doc__).parse_args()
    run_case(build_scene(), args, "dgtd")
