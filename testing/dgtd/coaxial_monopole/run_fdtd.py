"""Run the finite-ground coax-fed monopole on a 0.5 mm Yee grid."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from testing.dgtd.runner import case_parser, run_case

import gprMax as g
import numpy as np
from examples.antennas.dgtd_monopole import add_conductors, add_radiation_cut


def build_scene():
    model = g.Scene()
    model.add(g.TimeWindow(time=1.2e-9))
    model.add(g.OMPThreads(n=4))

    def position(*v):
        return tuple(0.030 + 0.001 * np.asarray(v))

    model.add(g.Domain(p1=(0.060,) * 3))
    model.add(g.Discretisation(p1=(0.0005,) * 3))
    model.add(g.PMLThickness(thickness=18))
    add_conductors(model, position)
    model.add(g.EigenmodeBand(id="band", fmin=0.15e9, fmax=18e9, points=2, frequencies=tuple(np.linspace(3e9, 6e9, 7))))
    model.add(g.EigenmodePort(port=1, modes=(1,), direction="+", p1=position(-5, -5, -6), p2=position(5, 5, -6)))
    model.add(g.VirtualWaveguide(port=1, length_cells=42, pml_cells=16, source_clearance_cells=8))
    model.add(g.EigenmodeFieldOutput(filename="monopole_feed", ports=(1,)))
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=4.5e9, id="pulse"))
    model.add(g.EigenmodeExcitation(port=1, mode=1, waveform="pulse"))
    add_radiation_cut(model, position)
    return model


if __name__ == "__main__":
    args = case_parser(__file__, __doc__).parse_args()
    run_case(build_scene(), args, "fdtd")
