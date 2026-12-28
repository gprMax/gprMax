"""PEC or dielectric sphere in a DGTD subgrid."""

import argparse
import math
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import gprMax as g
from examples.dgtd.pec_sphere.sampling import RADIUS
from examples.dgtd._shared.runner import add_interface_matching, add_lts_levels, case_parser, run_case
from examples.dgtd_subgrid.pec_sphere.host import (
    CENTER,
    INNER_HI,
    INNER_LO,
    SPACING,
    build_host,
    default_courant,
)


def build_scene(
    order=2,
    empty=False,
    *,
    spacing=SPACING,
    boundary_size=None,
    mesh_refinement=True,
    geometry_order="auto",
    host_courant=None,
    integrator="auto",
    lts_levels=4,
    match_yee=False,
    interface_matching="auto",
    azimuth=0,
    polar_angle=90,
    polarisation=90,
    dielectric=None,
    conductivity=0.0,
    debye=None,
):
    if not math.isfinite(conductivity) or conductivity < 0:
        raise ValueError("Electric conductivity must be finite and nonnegative")
    if conductivity and dielectric is None:
        raise ValueError("Specify --dielectric with --conductivity")
    if debye is not None:
        if dielectric is None or not all(math.isfinite(v) and v > 0 for v in debye):
            raise ValueError("A Debye pole requires --dielectric and positive, finite Δε and τ")
        delta_er, tau_ps = debye
    scene = build_host(
        spacing,
        azimuth,
        polar_angle,
        polarisation,
        duration=1.6e-9 if dielectric is None else 3.2e-9,
    )
    if host_courant is None:
        host_courant = default_courant(dielectric=dielectric is not None)
    scene.add(g.TimeStepStabilityFactor(f=host_courant))
    region = g.SubGridDGTD(INNER_LO, INNER_HI, id="sphere", interface_matching=interface_matching)
    material = "free_space" if empty else "pec"
    if dielectric is not None:
        if empty or not math.isfinite(dielectric) or dielectric <= 1:
            raise ValueError(
                "The dielectric sphere requires relative permittivity above one and a filled target"
            )
        material = "dielectric"
        region.add(g.Material(id=material, er=dielectric, mr=1, se=conductivity, sm=0))
        if debye is not None:
            region.add(
                g.AddDebyeDispersion(
                    poles=1, er_delta=[delta_er], tau=[tau_ps * 1e-12], material_ids=[material]
                )
            )
    region.add(g.Sphere(p1=CENTER, r=RADIUS, material_id=material))
    sizing = (
        dict(preset="coarse")
        if boundary_size is None
        else dict(preset="coarser", max_size=0.008, boundary_size=boundary_size)
    )
    region.add(
        g.DGTDMesh(
            **sizing,
            max_frequency=6e9,
            geometry_order=geometry_order,
            match_yee=match_yee,
        )
    )
    region.add(
        g.DGTDSolver(
            field_order=order,
            time_integrator=integrator,
            lts_levels=lts_levels,
            mesh_refinement=mesh_refinement,
        )
    )
    scene.add(region)

    return scene


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument("--order", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--geometry-order", choices=("auto", "1", "2", "3"), default="auto")
    parser.add_argument("--empty", action="store_true", help="Fill the sphere with vacuum")
    parser.add_argument("--spacing-mm", type=float, default=2.5)
    parser.add_argument(
        "--boundary-mm",
        type=float,
        help="Override the coarse preset with an 8 mm bulk cap and this wall size",
    )
    parser.add_argument(
        "--host-courant", type=float, help="DGTD host factor (PEC 1.0, dielectric 0.5)"
    )
    parser.add_argument("--integrator", choices=("auto", "verlet", "lts-verlet"), default="auto")
    parser.add_argument("--match-yee", action="store_true")
    parser.add_argument("--mesh-refinement", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--azimuth",
        type=float,
        default=0.0,
        help="Rotate illumination and both cuts about z (degrees)",
    )
    parser.add_argument(
        "--polar-angle", type=float, default=90.0, help="Incident polar angle from +z in degrees"
    )
    parser.add_argument(
        "--polarisation",
        type=float,
        default=90.0,
        help="Incident electric polarisation angle in degrees",
    )
    parser.add_argument(
        "--dielectric",
        type=float,
        help="High-frequency relative permittivity of the sphere (3.2 ns)",
    )
    parser.add_argument(
        "--conductivity",
        type=float,
        default=0.0,
        help="Electric conductivity in S/m for --dielectric",
    )
    parser.add_argument(
        "--debye",
        type=float,
        nargs=2,
        metavar=("DELTA_ER", "TAU_PS"),
        help="Debye permittivity increment and relaxation time in ps for --dielectric",
    )
    add_lts_levels(parser)
    add_interface_matching(parser, default="auto")
    args = parser.parse_args()
    name = f"dgtd_subgrid_p{args.order}" + ("_empty" if args.empty else "")
    if not args.geometry_only and (args.output / (name + ".h5")).exists():
        raise FileExistsError(f"Choose a new --output directory for {name}")
    scene = build_scene(
        args.order,
        args.empty,
        spacing=1e-3 * args.spacing_mm,
        boundary_size=None if args.boundary_mm is None else 1e-3 * args.boundary_mm,
        geometry_order="auto" if args.geometry_order == "auto" else int(args.geometry_order),
        host_courant=args.host_courant,
        integrator=args.integrator,
        lts_levels=args.lts_levels,
        match_yee=args.match_yee,
        mesh_refinement=args.mesh_refinement,
        interface_matching=args.interface_matching,
        azimuth=args.azimuth,
        polar_angle=args.polar_angle,
        polarisation=args.polarisation,
        dielectric=args.dielectric,
        conductivity=args.conductivity,
        debye=args.debye,
    )
    run_case(scene, args, name)
