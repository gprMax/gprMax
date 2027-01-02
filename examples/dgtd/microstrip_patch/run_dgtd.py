"""Run the coax-fed microstrip patch antenna with gprMax DGTD."""

import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import gprMax as g
from examples.dgtd._shared.runner import dgtd_parser, run_case


def build_scene(integrator="auto", lts_levels=4, mesh_refinement=True):
    model = g.Scene()
    model.add(g.TimeWindow(time=5e-9))
    model.add(g.OMPThreads(n=4))
    region = g.DGTDDomain(p1=(0,) * 3, p2=(0.080,) * 3)
    region.add(
        g.DGTDSolver(
            time_integrator=integrator, lts_levels=lts_levels, mesh_refinement=mesh_refinement
        )
    )
    region.add(g.PMLThickness(thickness_m=0.009))
    p = json.loads(Path(__file__).with_name("geometry.json").read_text())

    def point(v):
        return tuple((np.asarray(v) + 40) * 0.001)

    region.add(
        g.Material(
            er=p["relative_permittivity"], se=p["conductivity_S_per_m"], mr=1, sm=0, id="board"
        )
    )

    def box(lo, hi, material):
        region.add(g.Box(p1=point(lo), p2=point(hi), material_id=material))

    def cylinder(radius, lo, hi, material):
        region.add(
            g.Cylinder(
                p1=point([*p["feed_axis_xy"], lo]),
                p2=point([*p["feed_axis_xy"], hi]),
                r=radius * 0.001,
                material_id=material,
            )
        )

    # Keep radiation-surface tetrahedra clear of the PML starting at 31 mm.
    box([-29, -28, -25], [29, 28, 26], "free_space")
    a, b = p["board_min"], p["board_max"]
    box([*a[:2], p["ground_bottom"]], [*b[:2], a[2]], "pec")
    box(a, b, "board")
    cylinder(p["housing_radius"], p["housing_bottom"], a[2], "pec")
    # The matched guide continues the coax below the measurement plane.
    cylinder(p["bore_radius"], p["port_z"], a[2], "free_space")
    cylinder(p["pin_radius"], p["port_z"], b[2], "pec")
    box(p["patch_min"], p["patch_max"], "pec")
    freq = np.array(p["frequencies_GHz"]) * 1e9
    region.add(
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
    region.add(
        g.EigenmodePort(
            port=1,
            modes=(1,),
            direction="+",
            p1=point([*(centre - aperture), p["port_z"]]),
            p2=point([*(centre + aperture), p["port_z"]]),
            matched=True,
        )
    )
    region.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
    region.add(
        g.NTFFSurface(
            id="box", p1=point([-27, -25, -18]), p2=point([27, 25, 19]), origin=point([0, 0, 0])
        )
    )
    region.add(g.NTFFFrequencyTransform("box", "ff", freq, save_surface_dft=False))
    theta = np.arange(0, 181, 5)
    region.add(
        g.NTFFFarField(
            id="cuts",
            transform_id="ff",
            theta=np.tile(theta, 2),
            phi=np.repeat([0, 90], len(theta)),
            outputs=("Etheta", "Ephi"),
        )
    )
    region.add(
        g.DGTDMesh(preset="coarse", max_frequency=5.5e9, max_size=0.005, curvature_points=20)
    )
    model.add(region)
    return model


if __name__ == "__main__":
    args = dgtd_parser(__file__, __doc__).parse_args()
    run_case(build_scene(args.integrator, args.lts_levels, args.mesh_refinement), args, "dgtd")
