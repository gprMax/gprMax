"""GSSI-like antenna and a buried cylinder in one standalone DGTD domain."""

import argparse
from pathlib import Path

import gprMax as g

if __package__:
    from . import cylinder_Bscan_GSSI_1500 as model
else:
    import cylinder_Bscan_GSSI_1500 as model


# Field order, maximum design frequency (Hz), minimum and maximum
# size targets (m), and requested points around the cylinder.
MESHES = {
    "base": (1, 2e9, 0.004, 0.014, 16),
    "refined": (2, 2e9, 0.004, 0.014, 16),
    "curved": (2, 2.8e9, 0.0025, 0.012, 20),
}


def build_scene(shot=model.CENTRE, *, mesh="base"):
    """Fit both antenna sheets, the horizontal soil surface and the circular wall."""
    order, frequency, minimum, maximum, curvature = MESHES[mesh]
    x_mm = model.centre_mm(shot)
    scene = g.Scene()
    scene.add(g.OMPThreads(n=2))
    scene.add(g.TimeWindow(time=6e-9))
    region = g.DGTDDomain(p1=model.DOMAIN)
    region.add(g.PMLThickness(thickness_m=0.010))
    region.add(
        g.DGTDSolver(
            field_order=order, time_integrator="lts-ab3", receiver_trace="average"
        )
    )
    model.add_target(region)
    # Keep the physical enclosure, PCB and absorber dimensions. The
    # two fitted sheets and the 925 ohm load replace all Yee-only edges.
    for obj in model.antenna(x_mm):
        if isinstance(obj, (g.Box, g.Waveform)) or (
            isinstance(obj, g.Material) and obj.kwargs["id"] != "rxres"
        ):
            region.add(obj)
    model.add_bowtie(region, "tx", x_mm + 29)
    model.add_bowtie(region, "rx", x_mm - 30)
    # SOIL_PROBE gives the lower end of the Ey edge on the host grid.
    x, y, z = model.SOIL_PROBE
    region.add(g.Rx((x, y + model.DL / 2, z), id="soil", outputs=["Ey"]))
    region.add(
        g.DGTDMesh(
            "coarse",
            min_size=minimum,
            max_size=maximum,
            max_frequency=frequency,
            curvature_points=curvature,
            geometry_order=order,
        )
    )
    scene.add(region)
    return scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shot", type=int, default=model.CENTRE)
    p.add_argument("--gpu", type=int)
    p.add_argument("--mesh", choices=MESHES, default="base")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--geometry-only", action="store_true")
    args = p.parse_args()
    scene = build_scene(args.shot, mesh=args.mesh)
    g.run(
        scenes=[scene],
        gpu=None if args.gpu is None else [args.gpu],
        geometry_only=args.geometry_only,
        outputfile=args.output,
    )


if __name__ == "__main__":
    main()
