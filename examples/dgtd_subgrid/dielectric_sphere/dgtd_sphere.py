"""A dielectric sphere in a DGTD subgrid illuminated by a Yee dipole.

From the repository root, run python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --order 2 --output sphere.
Add --gpu 0 for CUDA or --metal for Apple Silicon (single precision).
Use --conductivity 0.005 for a lossy sphere.
The defaults select broadband matching and LTS-Verlet on this geometry.
Try --interface-matching broadband-phase to correct near-axial transmission,
or --interface-matching none for the geometric Whitney reference.
"""

import argparse
from pathlib import Path

import gprMax
from gprMax.dgtd import INTERFACE_MATCHING


def scene(
    order=2,
    match_yee=False,
    mesh_frequency=18e9,
    *,
    conductivity=0.0,
    integrator="auto",
    geometry_order="auto",
    lts_levels=4,
    interface_matching="auto",
):
    model = gprMax.Scene()
    model.add(gprMax.Domain(p1=(0.09,) * 3))
    model.add(gprMax.Discretisation(p1=(0.003,) * 3))
    model.add(gprMax.TimeWindow(iterations=200))
    model.add(gprMax.PMLThickness(thickness=5))
    model.add(gprMax.OMPThreads(4))
    model.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=6e9, id="pulse"))
    model.add(
        gprMax.HertzianDipole(p1=(0.021, 0.042, 0.042), polarisation="z", waveform_id="pulse")
    )
    model.add(gprMax.Rx(p1=(0.063, 0.042, 0.042), id="transmitted"))
    subgrid = gprMax.SubGridDGTD(
        p1=(0.036,) * 3, p2=(0.048,) * 3, interface_matching=interface_matching
    )
    subgrid.add(gprMax.GmshGeometry(Path(__file__).with_suffix(".geo"), length_scale=1e-3))
    subgrid.add(
        gprMax.DGTDMesh(
            preset="normal" if mesh_frequency is not None else None,
            max_frequency=mesh_frequency,
            geometry_order=geometry_order,
            match_yee=match_yee,
        )
    )
    subgrid.add(
        gprMax.DGTDSolver(field_order=order, time_integrator=integrator, lts_levels=lts_levels)
    )
    subgrid.add(gprMax.Material(er=3, se=conductivity, mr=1, sm=0, id="dielectric"))
    subgrid.add(gprMax.Rx(p1=(0.042,) * 3, id="inside"))
    model.add(subgrid)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--integrator", choices=("auto", "verlet", "lts-verlet"), default="auto")
    parser.add_argument("--geometry-order", choices=("auto", "1", "2", "3"), default="auto")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="CUDA device ID")
    device.add_argument("--metal", action="store_true", help="Use Apple Metal in single precision")
    parser.add_argument(
        "--conductivity", type=float, default=0.0, help="Sphere electric conductivity in S/m"
    )
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument(
        "--mesh-frequency", type=float, default=18e9, help="Upper mesh frequency in Hz."
    )
    sizing.add_argument(
        "--cad-mesh",
        dest="mesh_frequency",
        action="store_const",
        const=None,
        help="Use the original CAD-only mesh sizes.",
    )
    parser.add_argument("--output", type=Path, default=Path("dgtd_sphere"))
    parser.add_argument(
        "--match-yee", action="store_true", help="Split each main Yee face into two triangles."
    )
    parser.add_argument(
        "--geometry-only", action="store_true", help="Write the Gmsh and VTKHDF meshes and exit."
    )
    parser.add_argument(
        "--lts-levels",
        type=int,
        choices=range(1, 5),
        default=4,
        help="Maximum number of local step sizes for LTS (default 4)",
    )
    parser.add_argument(
        "--interface-matching", choices=INTERFACE_MATCHING, default="auto",
        help="auto tries broadband, compact, then none. Phase correction requires broadband-phase.",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    backend = {}
    if args.metal:
        backend["metal"] = True
    elif args.gpu is not None:
        backend["gpu"] = [args.gpu]
    gprMax.run(
        scenes=[
            scene(
                args.order,
                args.match_yee,
                args.mesh_frequency,
                conductivity=args.conductivity,
                integrator=args.integrator,
                geometry_order=(
                    "auto" if args.geometry_order == "auto" else int(args.geometry_order)
                ),
                lts_levels=args.lts_levels,
                interface_matching=args.interface_matching,
            )
        ],
        outputfile=args.output,
        autotranslate=True,
        cpu_precision="double",
        gpu_precision="single" if args.metal else "double",
        geometry_only=args.geometry_only,
        **backend,
    )
