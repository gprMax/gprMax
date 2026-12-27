"""Run PEC sphere scattering with gprMax DGTD."""

import sys
from functools import partial
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import gprMax as g
from examples.dgtd.pec_sphere.sampling import run_sphere
from examples.dgtd._shared.runner import dgtd_parser


def build_scene(
    size=None,
    order=2,
    empty=False,
    integrator="auto",
    lts_levels=4,
    geometry_order="auto",
    mesh_refinement=True,
):
    scene = g.Scene()
    scene.add(g.TimeWindow(time=2.4e-9))
    center = 0.081
    region = g.DGTDDomain(p1=(0.036,) * 3, p2=(0.126,) * 3, id="sphere")
    # Partition the vacuum 5 mm before the PML to keep injection-face elements outside the absorber.
    region.add(g.Box(p1=(center - 0.025,) * 3, p2=(center + 0.025,) * 3, material_id="free_space"))
    region.add(g.Sphere(p1=(center,) * 3, r=0.016, material_id="free_space" if empty else "pec"))
    # The order study starts from the unmodified coarse preset. The original
    # mesh sweep sets both the bulk cap and the PEC surface target in metres.
    sizing = (
        dict(preset="coarse")
        if size is None
        else dict(preset="coarser", max_size=size * 1e-3, boundary_size=size * 0.5e-3)
    )
    region.add(g.DGTDMesh(max_frequency=6e9, geometry_order=geometry_order, **sizing))
    region.add(
        g.DGTDSolver(
            field_order=order,
            time_integrator=integrator,
            lts_levels=lts_levels,
            mesh_refinement=mesh_refinement,
        )
    )
    region.add(g.PMLThickness(thickness_m=0.015))
    region.add(g.Waveform(wave_type="ricker", freq=3.5e9, amp=1, id="incident"))
    region.add(
        g.DiscretePlaneWaveAxial(
            p1=(center - 0.020,) * 3,
            p2=(center + 0.020,) * 3,
            axis="x",
            psi=90,
            waveform_id="incident",
        )
    )
    # Principal-plane cuts from forward scatter (0 degrees) to backscatter (180).
    angles = np.deg2rad(np.arange(0, 181, 3))
    theta = np.r_[np.full(len(angles), 90.0), np.rad2deg(np.arccos(np.clip(np.sin(angles), -1, 1)))]
    phi = np.r_[np.rad2deg(angles), np.where(angles > np.pi / 2, 180.0, 0.0)]
    frequencies = np.arange(2, 5.01, 0.5) * 1e9
    region.add(
        g.NTFFSurface(
            p1=(center - 0.021,) * 3, p2=(center + 0.021,) * 3, origin=(center,) * 3, id="box"
        )
    )
    region.add(
        g.NTFFFrequencyTransform(
            "box", "band", frequencies, save_surface_dft=False, plane_wave_index=0
        )
    )
    region.add(
        g.NTFFFarField(
            theta=theta, phi=phi, transform_id="band", id="cuts", outputs=("Etheta", "Ephi", "rcs")
        )
    )
    scene.add(region)
    return scene


if __name__ == "__main__":
    parser = dgtd_parser(__file__, __doc__)
    parser.add_argument(
        "--size-mm",
        type=float,
        help="Override the coarse preset with a bulk cap in mm and half that size at the wall",
    )
    parser.add_argument(
        "--order",
        type=int,
        choices=range(1, 5),
        default=2,
        help="DG field order (default: 2)",
    )
    parser.add_argument(
        "--empty",
        action="store_true",
        help="Measure residual RCS with the PEC sphere replaced by vacuum",
    )
    parser.add_argument("--geometry-order", choices=("auto", "1", "2", "3"), default="auto")
    args = parser.parse_args()
    run_sphere(
        partial(
            build_scene,
            order=args.order,
            mesh_refinement=args.mesh_refinement,
            geometry_order="auto" if args.geometry_order == "auto" else int(args.geometry_order),
            empty=args.empty,
            integrator=args.integrator,
            lts_levels=args.lts_levels,
        ),
        args,
        "dg",
    )
