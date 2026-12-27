"""Run the finite-ground coax-fed monopole on a 0.5 mm Yee grid."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import gprMax as g
from examples.dgtd._shared.runner import case_parser, run_case
from examples.dgtd.coaxial_monopole.monopole import add_radiation_cut


def build_scene(*, geometry_only=False):
    model = g.Scene()
    model.add(g.TimeWindow(time=1.2e-9))
    model.add(g.OMPThreads(n=4))

    def position(*v):
        return tuple(0.030 + 0.001 * np.asarray(v))

    extent = (0.060,) * 3
    step = (0.0005,) * 3
    model.add(g.Domain(p1=extent))
    model.add(g.Discretisation(p1=step))
    if geometry_only:
        model.add(g.GeometryView(
            p1=(0, 0, 0), p2=extent, dl=step, filename="fdtd_geometry", output_type="n"
        ))
    model.add(g.PMLThickness(thickness=18))

    def cylinder(radius, bottom, top, material):
        model.add(g.Cylinder(p1=position(0, 0, bottom), p2=position(0, 0, top),
                              r=radius * 1e-3, material_id=material))

    # The built-in materials are vacuum and perfect electric conductor.
    cylinder(7, -15, 0, "pec")           # Feed housing
    cylinder(14, -1, 0, "pec")           # Ground disk
    cylinder(4.6, -14, 0, "free_space")  # Bore through housing and disk
    cylinder(2, -15, 12, "pec")          # Centre conductor and radiator
    # Keep the low-frequency mode ambiguity in the spectral guard. An
    # in-band failure there forces a single anchor across all seven bins.
    model.add(g.EigenmodeBand(id="band", fmin=1e9, fmax=18e9, points=2, frequencies=tuple(np.linspace(3e9, 6e9, 7))))
    model.add(g.EigenmodePort(port=1, modes=(1,), direction="+", p1=position(-5, -5, -6), p2=position(5, 5, -6)))
    model.add(g.VirtualWaveguide(port=1, length_cells=42, pml_cells=16, source_clearance_cells=8))
    model.add(g.EigenmodeFieldOutput(filename="monopole_feed", ports=(1,)))
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=4.5e9, id="pulse"))
    model.add(g.EigenmodeExcitation(port=1, mode=1, waveform="pulse"))
    add_radiation_cut(model, position)
    return model


if __name__ == "__main__":
    args = case_parser(__file__, __doc__).parse_args()
    run_case(build_scene(geometry_only=args.geometry_only), args, "fdtd")
