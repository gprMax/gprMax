"""Run the coax-fed microstrip patch antenna with gprMax FDTD."""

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
    model.add(g.Domain(p1=(0.080,) * 3))
    model.add(g.Discretisation(p1=(0.0005,) * 3))
    model.add(g.PMLThickness(thickness=18))
    add_antenna(model, port_options={})
    model.add(g.VirtualWaveguide(port=1, length_cells=42, pml_cells=16, source_clearance_cells=8))
    model.add(g.EigenmodeFieldOutput(filename="patch_feed", ports=(1,)))
    model.add(g.GeometryObjectsWrite(p1=(0.014, 0.018, 0.026), p2=(0.064, 0.062, 0.045), filename="patch_voxels"))
    return model


if __name__ == "__main__":
    args = case_parser(__file__, __doc__).parse_args()
    run_case(build_scene(), args, "fdtd")
