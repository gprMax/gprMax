"""Run the standalone WR-90 horn on its fitted tetrahedral mesh."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import gprMax as g
from examples.dgtd._shared.runner import dgtd_parser, run_case


def build_scene(preset="coarse", integrator="auto", lts_levels=4, mesh_refinement=True):
    scene = g.Scene()
    scene.add(g.TimeWindow(time=3e-9))
    horn = g.DGTDDomain(p1=(-0.044, -0.040, -0.042), p2=(0.044, 0.040, 0.046), id="horn")
    # Split the vacuum between the radiation box and the outer absorber.
    # No tetrahedron used for a far-field trace may extend into the PML.
    horn.add(g.Box(p1=(-0.029, -0.025, -0.027), p2=(0.029, 0.025, 0.031), material_id="free_space"))

    # Half-width, half-height and axial position in mm at feed, throat and mouth.
    def ring(a, b, z):
        return 1e-3 * np.array([[-a, -b, z], [a, -b, z], [a, b, z], [-a, b, z]])

    feed = ring(11.43, 5.08, -20)
    throat = ring(11.43, 5.08, -8)
    mouth = ring(21, 16, 22)
    horn.add(g.Plate(p1=feed[0], p2=feed[2], material_id="pec"))
    for lower, upper in ((feed, throat), (throat, mouth)):
        for i in range(4):
            j = (i + 1) % 4
            # Each planar side is a pair of zero-thickness PEC triangles.
            for p, q, r in ((lower[i], lower[j], upper[j]), (lower[i], upper[j], upper[i])):
                horn.add(g.Triangle(p1=p, p2=q, p3=r, thickness=0, material_id="pec"))

    frequencies = np.arange(8, 13) * 1e9
    horn.add(g.EigenmodeBand(id="band", fmin=8e9, fmax=12e9, points=41, frequencies=frequencies))
    horn.add(
        g.EigenmodePort(
            port=1, p1=feed[0], p2=feed[2], direction="+", modes=(1,),
            matched={"length_cells": 24, "pml_cells": 10, "source_clearance_cells": 5},
        )
    )
    horn.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
    horn.add(g.PMLThickness(thickness_m=0.012))

    horn.add(g.NTFFSurface(p1=(-0.026, -0.021, -0.025), p2=(0.026, 0.021, 0.028), id="surface"))
    horn.add(g.NTFFFrequencyTransform("surface", "band", frequencies, save_surface_dft=False))
    horn.add(g.NTFFAntennaPorts(transform_id="band", port_ids=("port1",)))
    horn.add(
        g.NTFFFarFieldArray(
            theta_start=0,
            theta_stop=180,
            theta_step=5,
            phi_start=0,
            phi_stop=355,
            phi_step=5,
            transform_id="band",
            id="pattern",
            outputs=(
                "Etheta",
                "Ephi",
                "directivity_dbi",
                "realized_gain_dbi",
                "radiation_efficiency",
            ),
        )
    )
    horn.add(g.DGTDMesh(preset=preset, max_frequency=12e9))
    horn.add(
        g.DGTDSolver(
            field_order=2,
            time_integrator=integrator,
            lts_levels=lts_levels,
            mesh_refinement=mesh_refinement,
        )
    )
    scene.add(horn)
    return scene


if __name__ == "__main__":
    parser = dgtd_parser(__file__, __doc__)
    parser.add_argument(
        "--preset", choices=g.DGTDMesh.presets, default="coarse", help="DG mesh preset"
    )
    args = parser.parse_args()
    run_case(
        build_scene(
            preset=args.preset,
            integrator=args.integrator,
            lts_levels=args.lts_levels,
            mesh_refinement=args.mesh_refinement,
        ),
        args,
        "dgtd",
    )
