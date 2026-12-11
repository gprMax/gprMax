"""Straight coax and finite-ground monopole, with all dimensions specified in mm."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import gprMax as g
from testing.dgtd.runner import case_parser, run_case


def point(x, y, z):
    """Antenna dimensions in mm, relative to the top centre of the ground disk."""
    return tuple(0.048 + 0.001 * v for v in (x, y, z))


def build_scene(antenna=True, coupled=False, order=None):
    model = g.Scene()
    model.add(g.TimeWindow(time=1.2e-9 if antenna else 0.7e-9))
    model.add(g.OMPThreads(n=4))
    if coupled:
        model.add(g.Domain(p1=(0.096,) * 3))
        model.add(g.Discretisation(p1=(0.002,) * 3))
        model.add(g.TimeStepStabilityFactor(f=0.5))
        model.add(g.PMLThickness(thickness=6))
    ext = (30, 30, 30) if antenna else (12, 12, 18)
    bounds = dict(p1=point(*(-np.array(ext))), p2=point(*ext), id="feed")
    region = g.SubGridDGTD(**bounds) if coupled else g.DGTDDomain(**bounds)
    if order is not None:
        region.add(g.DGTDSolver(field_order=order))

    def cylinder(radius, bottom, top, material):
        region.add(
            g.Cylinder(
                p1=point(0, 0, bottom), p2=point(0, 0, top), r=radius * 1e-3, material_id=material
            )
        )

    if antenna:
        # The built-in materials are vacuum and perfect electric conductor.
        cylinder(7, -15, 0, "pec")  # Feed housing
        cylinder(14, -1, 0, "pec")  # Ground disk
        cylinder(4.6, -14, 0, "free_space")  # Bore through housing and disk
        cylinder(2, -15, 12, "pec")  # Centre conductor and radiator
    else:
        cylinder(7, -15, 15, "pec")
        cylinder(4.6, -14, 14, "free_space")
        cylinder(2, -15, 15, "pec")

    frequencies = tuple(np.linspace(3e9, 6e9, 7))
    region.add(
        g.EigenmodeBand(id="band", fmin=0.15e9, fmax=18e9, points=2, frequencies=frequencies)
    )
    planes = [(-6, "+")] if antenna else [(-6, "+"), (6, "-")]
    for number, (z, direction) in enumerate(planes, start=1):
        region.add(
            g.EigenmodePort(
                port=number,
                direction=direction,
                modes=(1,),
                p1=point(-4.65, -4.65, z),
                p2=point(4.65, 4.65, z),
                pml_backing=0.005,
                launch_offset=0.002,
            )
        )
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=4.5e9, id="pulse"))
    region.add(g.EigenmodeExcitation(port=1, mode=1, waveform="pulse"))
    if antenna:
        region.add(
            g.NTFFSurface(
                id="box", p1=point(-18, -18, -18), p2=point(18, 18, 18), origin=point(0, 0, 0)
            )
        )
        region.add(g.NTFFFrequencyTransform("box", "ff", (3e9, 4.5e9, 6e9), save_surface_dft=False))
        region.add(
            g.NTFFFarField(
                id="cut",
                transform_id="ff",
                theta=np.arange(0, 181, 5),
                phi=np.zeros(37),
                outputs=("directivity_dbi", "Etheta", "Ephi"),
            )
        )
        if not coupled:
            region.add(g.PMLThickness(thickness_m=0.009))
    region.add(g.DGTDMesh(preset="coarse", max_frequency=7e9, max_size=0.005, curvature_points=20))
    model.add(region)
    return model


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument(
        "--through",
        action="store_true",
        help="Replace the monopole with the matched coaxial through-line",
    )
    parser.add_argument(
        "--coupled",
        action="store_true",
        help="Couple the DGTD feed to a Yee host through a magnetic collar",
    )
    parser.add_argument(
        "--order", type=int, choices=range(1, 5), help="DG polynomial order (default: 2)"
    )
    args = parser.parse_args()
    stem = "dgtd_subgrid" if args.coupled else "dgtd"
    if args.through:
        stem = ("subgrid_" if args.coupled else "") + (
            "through_cpu" if args.gpu is None else "through_cuda"
        )
    run_case(build_scene(not args.through, args.coupled, args.order), args, stem)
