"""Run the WR-90 pyramidal horn on a Cartesian Yee grid."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.dgtd._shared.runner import case_parser, run_case

import numpy as np
import gprMax as g


def build_scene(*, geometry_only=False):
    # A 0.635 mm transverse lattice resolves both WR-90 dimensions exactly.
    # Keep the signed coordinate convention of the CAD when defining the flare.
    dx, dz = 0.000635, 0.001
    center = np.array((70, 64, 42))
    spacing = np.array((dx, dx, dz))

    def point(x, y, z):
        return tuple((center + (x, y, z)) * spacing)

    scene = g.Scene()
    scene.add(g.Title(name="WR-90 horn, independent Cartesian Yee reference"))
    extent = tuple(np.array((140, 128, 88)) * spacing)
    step = tuple(spacing)
    scene.add(g.Domain(p1=extent))
    scene.add(g.Discretisation(p1=step))
    if geometry_only:
        scene.add(g.GeometryView(
            p1=(0, 0, 0), p2=extent, dl=step, filename="fdtd_geometry", output_type="n"
        ))
    scene.add(g.TimeWindow(time=3e-9))
    scene.add(g.PMLThickness(thickness=(19, 19, 12, 19, 19, 12)))

    def plate(corner1, corner2):
        scene.add(g.Plate(p1=point(*corner1), p2=point(*corner2), material_id="pec"))

    previous = (18, 8)
    # Sample each sloped side at the slice midpoint. The last slice has
    # 66 x 50 transverse cells, a 41.91 x 31.75 mm aperture at z=22 mm.
    # DG and FEM use the continuous 42 x 32 mm aperture at this plane.
    for z in range(-20, 22):
        fraction = np.clip((z + 0.5 + 8) / 30, 0, 1)
        a, b = np.rint((np.array((11.43, 5.08)) + fraction * np.array((9.57, 10.92))) / 0.635).astype(int)
        for sign in (-1, 1):
            plate((sign * a, -b, z), (sign * a, b, z + 1))
            plate((-a, sign * b, z), (a, sign * b, z + 1))
        old_a, old_b = previous
        if a > old_a:
            plate((-a, -b, z), (-old_a, b, z))
            plate((old_a, -b, z), (a, b, z))
        if b > old_b:
            plate((-old_a, -b, z), (old_a, -old_b, z))
            plate((-old_a, old_b, z), (old_a, b, z))
        previous = a, b

    freqs = (8e9, 9e9, 10e9, 11e9, 12e9)
    scene.add(g.EigenmodeBand(id="band", fmin=8e9, fmax=12e9, points=41, frequencies=freqs))
    scene.add(g.EigenmodePort(port=1, p1=point(-18, -8, -20), p2=point(18, 8, -20), direction="+", modes=(1,)))
    # The auxiliary port replaces the rear aperture column. On the main
    # lattice the solver zeros E and H inside the 22.86 x 10.16 mm column
    # between the feed and the rear domain face. The horn's exterior there
    # differs from a finite PEC-backed port with free space behind it.
    scene.add(g.VirtualWaveguide(port=1, length_cells=40, pml_cells=16, source_clearance_cells=8))
    scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
    scene.add(g.NTFFSurface(p1=point(-41, -33, -25), p2=point(41, 33, 28), id="surface"))
    scene.add(g.NTFFFrequencyTransform(surface_id="surface", id="band", frequencies=freqs, save_surface_dft=False))
    scene.add(g.NTFFAntennaPorts(transform_id="band", port_ids=("port1",)))
    scene.add(
        g.NTFFFarFieldArray(
            theta_start=0,
            theta_stop=180,
            theta_step=5,
            phi_start=0,
            phi_stop=355,
            phi_step=5,
            transform_id="band",
            id="pattern",
            outputs=("Etheta", "Ephi", "directivity_dbi", "realized_gain_dbi", "radiation_efficiency"),
        )
    )
    return scene


if __name__ == "__main__":
    args = case_parser(__file__, __doc__).parse_args()
    run_case(build_scene(geometry_only=args.geometry_only), args, "fdtd")
