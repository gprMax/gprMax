"""A conforming dielectric sphere in a DGTD subgrid on a main or refined Yee grid.

From the repository root, run python -m examples.features.subgrids.dgtd_sphere --order 2 --output sphere.
Add --gpu 0 to run the same geometry with CUDA.
"""

import argparse
from pathlib import Path

import gprMax


def scene(
    order=2,
    match_yee=False,
    time_integrator="rk4",
    mesh_frequency=18e9,
    *,
    direct=False,
    interface_flux="alternating",
    interface_time="held"
):
    model = gprMax.Scene()
    model.add(gprMax.Domain(p1=(0.09,) * 3))
    model.add(gprMax.Discretisation(p1=(0.003,) * 3))
    model.add(gprMax.TimeWindow(iterations=100))
    model.add(gprMax.PMLThickness(thickness=5))
    model.add(gprMax.OMPThreads(4))
    model.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=6e9, id="pulse"))
    model.add(
        gprMax.HertzianDipole(p1=(0.024, 0.042, 0.042), polarisation="z", waveform_id="pulse")
    )
    model.add(gprMax.Rx(p1=(0.060, 0.042, 0.042), id="transmitted"))
    subgrid = gprMax.SubGridDGTD(interface_flux=interface_flux, interface_time=interface_time)
    subgrid.add(gprMax.GmshGeometry(Path(__file__).with_suffix(".geo"), length_scale=1e-3))
    subgrid.add(gprMax.DGTDMesh(
        preset="normal" if mesh_frequency is not None else None,
        max_frequency=mesh_frequency, match_yee=match_yee,
    ))
    subgrid.add(gprMax.DGTDSolver(field_order=order, time_integrator=time_integrator))
    owner = (
        model
        if direct
        else gprMax.SubGridHSG(p1=(0.030,) * 3, p2=(0.054,) * 3, ratio=3, id="fine", dgtd=subgrid)
    )
    owner.add(gprMax.Material(er=3, se=0.005, mr=1, sm=0, id="dielectric"))
    owner.add(gprMax.Rx(p1=(0.042,) * 3, id="inside"))
    model.add(subgrid if direct else owner)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--direct", action="store_true", help="Attach DGTD to the main Yee grid.")
    parser.add_argument(
        "--interface-flux", choices=("alternating", "characteristic"), default="alternating"
    )
    parser.add_argument("--interface-time", choices=("held", "symmetric"), default="held")
    parser.add_argument("--time-integrator", choices=("rk4", "ab3", "lts-ab3"), default="rk4")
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
        "--match-yee", action="store_true", help="Split each fine Yee face into two triangles."
    )
    parser.add_argument(
        "--geometry-only", action="store_true", help="Write the Gmsh mesh and exit."
    )
    args = parser.parse_args()
    backend = {} if args.gpu is None else {"gpu": [args.gpu]}
    gprMax.run(
        scenes=[
            scene(
                args.order,
                args.match_yee,
                args.time_integrator,
                args.mesh_frequency,
                direct=args.direct,
                interface_flux=args.interface_flux,
                interface_time=args.interface_time,
            )
        ],
        outputfile=args.output,
        subgrid=not args.direct,
        autotranslate=True,
        cpu_precision="double",
        gpu_precision="double",
        geometry_only=args.geometry_only,
        **backend
    )
