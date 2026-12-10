"""Straight coax and finite-ground monopole, with all dimensions specified in mm."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from testing.dgtd.runner import case_parser, run_case


import gprMax as g
import numpy as np

from examples.antennas.dgtd_monopole import add_monopole, point


def build_scene(antenna=True, coupled=False, order=None):
    model = g.Scene()
    model.add(g.TimeWindow(time=1.2e-9 if antenna else 0.7e-9))
    model.add(g.OMPThreads(n=4))
    if coupled:
        model.add(g.Domain(p1=(0.096,) * 3))
        model.add(g.Discretisation(p1=(0.002,) * 3))
        model.add(g.PMLThickness(thickness=6))
    ext = (30, 30, 30) if antenna else (12, 12, 18)
    bounds = dict(p1=point(*(-np.array(ext))), p2=point(*ext), id="feed")
    r = (
        g.SubGridDGTD(**bounds, interface_flux="characteristic", interface_time="symmetric")
        if coupled
        else g.DGTDDomain(**bounds)
    )
    if order is not None:
        r.add(g.DGTDSolver(field_order=order))
    if antenna:
        add_monopole(r)
        if not coupled:
            r.add(g.PMLThickness(thickness_m=0.009))
        model.add(r)
        return model

    def cyl(radius, z1, z2, material):
        r.add(g.Cylinder(p1=point(0, 0, z1), p2=point(0, 0, z2), r=0.001 * radius, material_id=material))

    cyl(7, -15, 15, "pec")
    cyl(4.6, -14, 14, "free_space")
    cyl(2, -15, 15, "pec")
    r.add(g.DGTDMesh(preset="coarse", max_frequency=7e9, max_size=0.005, curvature_points=20))
    r.add(g.EigenmodeBand(id="band", fmin=0.15e9, fmax=18e9, points=2, frequencies=tuple(np.linspace(3e9, 6e9, 7))))
    for i, z in enumerate((-6, 6)):
        r.add(
            g.EigenmodePort(
                port=i + 1,
                p1=point(-4.65, -4.65, z),
                p2=point(4.65, 4.65, z),
                direction="-" if i else "+",
                modes=(1,),
                pml_backing=0.005,
                launch_offset=0.002,
            )
        )
    r.add(g.Waveform(wave_type="ricker", amp=1, freq=4.5e9, id="pulse"))
    r.add(g.EigenmodeExcitation(port=1, mode=1, waveform="pulse"))
    model.add(r)
    return model


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument(
        "--through", action="store_true", help="Replace the monopole with the matched coaxial through-line"
    )
    parser.add_argument("--coupled", action="store_true", help="Place a DGTD subgrid on a Yee host")
    parser.add_argument("--order", type=int, choices=range(1, 5), help="DG polynomial order (default: 2)")
    args = parser.parse_args()
    stem = "dgtd_subgrid" if args.coupled else "dgtd"
    if args.through:
        stem = ("subgrid_" if args.coupled else "") + ("through_cpu" if args.gpu is None else "through_cuda")
    run_case(build_scene(not args.through, args.coupled, args.order), args, stem)
