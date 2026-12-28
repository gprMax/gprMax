"""A WR-90-fed pyramidal horn in a standalone DGTD domain or a DGTD subgrid."""

import argparse
from pathlib import Path

import numpy as np

import gprMax as g
from gprMax.dgtd import STANDALONE_INTEGRATORS, SUBGRID_INTEGRATORS


def build_scene(
    *,
    hybrid=False,
    preset="coarser",
    duration=3e-9,
    yee_ntff=None,
    mesh_file=None,
    integrator="auto",
    lts_levels=4,
    copper=False,
):
    if yee_ntff not in (None, "ramahi", "equivalent-current"):
        raise ValueError("Choose ramahi or equivalent-current for the exterior Yee NTFF")
    if yee_ntff and not hybrid:
        raise ValueError("Yee NTFF requires the hybrid domain")

    def point(*coords):
        return tuple(v + (0.064 if hybrid else 0.0) for v in coords)

    scene = g.Scene()
    scene.add(g.Title(name="WR-90 pyramidal horn with a tetrahedral DG interior"))
    scene.add(g.TimeWindow(time=duration))
    bounds = dict(p1=point(-0.044, -0.040, -0.042), p2=point(0.044, 0.040, 0.046), id="horn")
    if hybrid:
        scene.add(g.Domain(p1=(0.128,) * 3))
        scene.add(g.Discretisation(p1=(0.002,) * 3))
        scene.add(g.TimeStepStabilityFactor(f=0.5))
        scene.add(g.PMLThickness(thickness=5))
        region = g.SubGridDGTD(**bounds)
    else:
        region = g.DGTDDomain(**bounds)
        region.add(g.PMLThickness(thickness_m=0.012))
    cad = "dgtd_horn_hybrid.geo" if hybrid else "dgtd_horn.geo"
    boundaries = {"outer": "yee" if hybrid else "pec", "feed": "pec"}
    if copper:
        boundaries["pec"] = "copper"
        region.add(
            g.SurfaceImpedance(
                id="copper", preset="copper", fit_frequency_range=(8e9, 12e9), fit_order=4
            )
        )
    region.add(
        g.GmshGeometry(
            mesh_file or Path(__file__).with_name(cad),
            boundaries=boundaries,
        )
    )
    if mesh_file is None:
        region.add(g.DGTDMesh(preset=preset, max_frequency=12e9))
    region.add(g.DGTDSolver(time_integrator=integrator, lts_levels=lts_levels))
    region.add(
        g.EigenmodeBand(
            id="band", fmin=8e9, fmax=12e9, points=41, frequencies=tuple(np.linspace(8e9, 12e9, 9))
        )
    )
    region.add(
        g.EigenmodePort(
            port=1,
            p1=point(-0.01143, -0.00508, -0.020),
            p2=point(0.01143, 0.00508, -0.020),
            direction="+",
            modes=(1,),
            matched={"length_cells": 24, "pml_cells": 10, "source_clearance_cells": 5},
        )
    )
    region.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
    observer = scene if yee_ntff else region
    surface_bounds = (point(-0.026, -0.021, -0.025), point(0.026, 0.021, 0.028))
    if yee_ntff:
        # Leave free-space Yee cells on both sides for the normal-derivative stencil.
        surface_bounds = ((0.014, 0.018, 0.016), (0.114, 0.110, 0.114))
    observer.add(g.NTFFSurface(p1=surface_bounds[0], p2=surface_bounds[1], id="surface"))
    ramahi = yee_ntff == "ramahi"
    transform = g.KSIRFrequencyTransform if ramahi else g.NTFFFrequencyTransform
    observer.add(
        transform(
            surface_id="surface",
            id="band",
            frequencies=(8e9, 9e9, 10e9, 11e9, 12e9),
            save_surface_dft=False,
        )
    )
    outputs = ("Etheta", "Ephi", "directivity_dbi")
    if not yee_ntff:
        region.add(g.NTFFAntennaPorts(transform_id="band", port_ids=("port1",)))
        outputs += ("realized_gain_dbi", "radiation_efficiency")
    far_field = g.KSIRFarFieldArray if ramahi else g.NTFFFarFieldArray
    observer.add(
        far_field(
            theta_start=0,
            theta_stop=180,
            theta_step=5,
            phi_start=0,
            phi_stop=355,
            phi_step=5,
            transform_id="band",
            id="pattern",
            outputs=outputs,
        )
    )
    scene.add(region)
    return scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hybrid", action="store_true", help="Run the horn in a DGTD subgrid on a Yee host"
    )
    parser.add_argument(
        "--yee-ntff",
        nargs="?",
        const="ramahi",
        choices=("ramahi", "equivalent-current"),
        help="Sample exterior Yee fields using the selected transform (default Ramahi)",
    )
    parser.add_argument("--mesh-file", type=Path, help="Reuse an existing physical-group Gmsh mesh")
    parser.add_argument("--geometry-only", action="store_true")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="CUDA device index (default is Cython/OpenMP)")
    device.add_argument("--metal", action="store_true", help="Run on Apple Metal in single precision")
    parser.add_argument("--output", type=Path, default=Path("dgtd_horn"))
    parser.add_argument("--preset", choices=g.DGTDMesh.presets, default="coarser")
    parser.add_argument(
        "--copper", action="store_true", help="Fit copper impedance on the horn and guide walls"
    )
    parser.add_argument(
        "--integrator",
        choices=("auto",) + STANDALONE_INTEGRATORS + SUBGRID_INTEGRATORS,
        default="auto",
        help="Use verlet or lts-verlet with --hybrid",
    )
    parser.add_argument("--ns", type=float, default=3.0, help="time window in nanoseconds")
    parser.add_argument(
        "--lts-levels",
        type=int,
        choices=range(1, 5),
        default=4,
        help="Maximum number of local step sizes for LTS (default 4)",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = build_scene(
        hybrid=args.hybrid,
        preset=args.preset,
        duration=args.ns * 1e-9,
        yee_ntff=args.yee_ntff,
        mesh_file=args.mesh_file,
        integrator=args.integrator,
        lts_levels=args.lts_levels,
        copper=args.copper,
    )
    options = {}
    if args.metal:
        options["metal"] = True
    elif args.gpu is not None:
        options["gpu"] = [args.gpu]
    if args.hybrid:
        # Only the Yee host takes a precision setting on g.run.
        if args.metal or args.gpu is not None:
            options["gpu_precision"] = "single" if args.metal else "double"
        else:
            options["cpu_precision"] = "double"
    g.run(
        scenes=[model],
        outputfile=args.output,
        geometry_only=args.geometry_only,
        **options,
    )
