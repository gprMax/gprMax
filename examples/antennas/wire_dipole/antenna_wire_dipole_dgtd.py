"""Run the wire-dipole examples with standalone DGTD or the original Yee inputs."""

import argparse
from pathlib import Path

import gprMax as g

HERE = Path(__file__).resolve().parent
WINDOW = {"fs": 60e-9, "pattern": 40e-9, "tl": 10e-9}
RADIUS = 0.23e-3  # Effective wire radius for the 1 mm Yee mesh.
IMAGES = 4


def build_scene(case="fs", mesh="baseline", *, mesh_path=None):
    """Keep the original coordinates and model the x+, y+ quadrant around the wire."""
    pattern = case == "pattern"
    axis = 0.040 if pattern else 0.025
    centre = 0.110 if pattern else 0.100

    def wire(z):
        return (axis, axis, z)

    scene = g.Scene()
    scene.add(g.TimeWindow(time=WINDOW[case]))
    scene.add(g.OMPThreads(n=4))
    domain = g.DGTDDomain(
        id="dipole", p1=wire(0), p2=(2 * axis, 2 * axis, 2 * centre)
    )
    domain.add(g.SymmetryBoundary(face="x0", type="pmc"))
    domain.add(g.SymmetryBoundary(face="y0", type="pmc"))
    domain.add(g.PMLThickness(thickness_m=0.010))
    if mesh == "graded":
        if mesh_path is None:
            raise ValueError("The graded wire mesh needs a mesh_path")
        if __package__:
            from .graded_wire_mesh import write_wire_mesh
        else:
            from graded_wire_mesh import write_wire_mesh

        write_wire_mesh(mesh_path, pattern)
        domain.add(g.GmshGeometry(mesh_path, length_scale=1e-3, materials={"feed_gap": "feed_gap"}))
    elif mesh == "baseline":
        if pattern:
            # Keep vacuum elements on both sides of the Huygens faces clear of the PML.
            domain.add(g.Box(p1=wire(0.015), p2=(0.066, 0.066, 0.205), material_id="free_space"))
        # The gap starts at the domain centre, leaving unequal 75 mm and 74 mm arms.
        for lo, hi in ((centre - 0.075, centre), (centre + 0.001, centre + 0.075)):
            domain.add(g.ThinWire(p1=wire(lo), p2=wire(hi), radius=RADIUS))
        domain.add(
            g.Cylinder(
                p1=wire(centre), p2=wire(centre + 0.001), r=RADIUS, material_id="feed_gap"
            )
        )
        domain.add(
            g.DGTDMesh(
                preset="coarse", max_frequency=3e9, min_size=0.0012, max_size=0.008,
                curvature_points=8, geometry_order=1,
            )
        )
    else:
        raise ValueError("Choose the baseline or graded DGTD mesh")
    domain.add(g.Material(id="feed_gap", er=1, se=0, mr=1, sm=0))
    domain.add(g.Waveform(wave_type="gaussian", amp=1, freq=1e9, id="mypulse"))
    # Each image sees the full voltage and carries one quarter of the total current.
    feed = dict(gap="feed_gap", polarisation="z", waveform_id="mypulse")
    if case == "tl":
        domain.add(g.TransmissionLine(**feed, resistance=IMAGES * 73))
    else:
        domain.add(g.VoltageSource(**feed, resistance=IMAGES * 50, id="feed"))

    if pattern:
        domain.add(g.NTFFSurface(p1=wire(0.020), p2=(0.062, 0.062, 0.200), id="dipole_surface"))
        domain.add(
            g.NTFFFrequencyTransform(
                surface_id="dipole_surface", id="dipole_pattern", frequencies=(0.95e9,),
                window="rectangular", save_surface_dft=False,
            )
        )
        domain.add(g.NTFFAntennaPorts(transform_id="dipole_pattern", port_ids=("feed",)))
        domain.add(
            g.NTFFFarFieldArray(
                theta_start=0, theta_stop=180, theta_step=5,
                phi_start=0, phi_stop=355, phi_step=5,
                transform_id="dipole_pattern", id="full_sphere",
                outputs=(
                    "Etheta", "Ephi", "radiation_intensity", "directivity_dbi",
                    "gain_dbi", "realized_gain_dbi", "radiation_efficiency", "total_efficiency",
                ),
            )
        )

    domain.add(g.DGTDSolver(field_order=1, time_integrator="lts-ab3", lts_levels=4))
    scene.add(domain)
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=WINDOW, default="fs")
    parser.add_argument("--mesh", choices=("baseline", "graded", "yee"), default="graded")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/wire_dipole"))
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--gpu", type=int, help="CUDA device index. Omit for CPU.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mesh != "yee":
        mesh_path = args.output_dir / f"graded_{args.case}.msh"
        scene = build_scene(args.case, args.mesh, mesh_path=mesh_path)
        model = dict(scenes=[scene])
    elif args.case == "tl":
        if __package__:
            from .antenna_wire_dipole_transmission_line import scene
        else:
            from antenna_wire_dipole_transmission_line import scene

        model = dict(scenes=[scene])
    else:
        model = dict(inputfile=HERE / f"antenna_wire_dipole_{args.case}.in")
    if args.gpu is not None:
        model["gpu"] = [args.gpu]
    g.run(
        **model, outputfile=args.output_dir / f"{args.mesh}_{args.case}",
        geometry_only=args.geometry_only,
    )


if __name__ == "__main__":
    main()
