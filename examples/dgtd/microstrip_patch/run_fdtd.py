"""Run the coax-fed microstrip patch antenna with gprMax FDTD."""

import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.dgtd._shared.runner import case_parser, run_case

import gprMax as g
import numpy as np


def build_scene(*, geometry_only=False):
    model = g.Scene()
    model.add(g.TimeWindow(time=5e-9))
    model.add(g.OMPThreads(n=4))
    extent = (0.080,) * 3
    step = (0.0005,) * 3
    model.add(g.Domain(p1=extent))
    model.add(g.Discretisation(p1=step))
    if geometry_only:
        model.add(g.GeometryView(
            p1=(0, 0, 0), p2=extent, dl=step, filename="fdtd_geometry", output_type="n"
        ))
    model.add(g.PMLThickness(thickness=18))
    p = json.loads(Path(__file__).with_name("geometry.json").read_text())

    def point(v):
        return tuple((np.asarray(v) + 40) * 0.001)

    model.add(g.Material(er=p["relative_permittivity"], se=p["conductivity_S_per_m"], mr=1, sm=0, id="board"))

    def box(lo, hi, material):
        model.add(g.Box(p1=point(lo), p2=point(hi), material_id=material))

    def cylinder(radius, lo, hi, material):
        model.add(
            g.Cylinder(
                p1=point([*p["feed_axis_xy"], lo]),
                p2=point([*p["feed_axis_xy"], hi]),
                r=radius * 0.001,
                material_id=material,
            )
        )

    a, b = p["board_min"], p["board_max"]
    box([*a[:2], p["ground_bottom"]], [*b[:2], a[2]], "pec")
    box(a, b, "board")
    cylinder(p["housing_radius"], p["housing_bottom"], a[2], "pec")
    cylinder(p["bore_radius"], p["bore_bottom"], a[2], "free_space")
    cylinder(p["pin_radius"], p["housing_bottom"], b[2], "pec")
    box(p["patch_min"], p["patch_max"], "pec")
    freq = np.array(p["frequencies_GHz"]) * 1e9
    model.add(
        g.EigenmodeBand(
            id="band",
            fmin=freq[0],
            fmax=freq[-1],
            points=len(freq),
            frequencies=tuple(np.array(p["reflection_detail_GHz"]) * 1e9),
        )
    )
    aperture = 5.0  # lies within the shield
    centre = np.array(p["feed_axis_xy"])
    model.add(
        g.EigenmodePort(
            port=1,
            modes=(1,),
            direction="+",
            p1=point([*(centre - aperture), p["port_z"]]),
            p2=point([*(centre + aperture), p["port_z"]]),
        )
    )
    model.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
    model.add(g.NTFFSurface(id="box", p1=point([-27, -25, -18]), p2=point([27, 25, 19]), origin=point([0, 0, 0])))
    model.add(g.NTFFFrequencyTransform("box", "ff", freq, save_surface_dft=False))
    theta = np.arange(0, 181, 5)
    model.add(
        g.NTFFFarField(
            id="cuts",
            transform_id="ff",
            theta=np.tile(theta, 2),
            phi=np.repeat([0, 90], len(theta)),
            outputs=("Etheta", "Ephi"),
        )
    )
    model.add(g.VirtualWaveguide(port=1, length_cells=42, pml_cells=16, source_clearance_cells=8))
    model.add(g.EigenmodeFieldOutput(filename="patch_feed", ports=(1,)))
    model.add(g.GeometryObjectsWrite(p1=(0.014, 0.018, 0.026), p2=(0.064, 0.062, 0.045), filename="patch_voxels"))
    return model


if __name__ == "__main__":
    args = case_parser(__file__, __doc__).parse_args()
    run_case(build_scene(geometry_only=args.geometry_only), args, "fdtd")
