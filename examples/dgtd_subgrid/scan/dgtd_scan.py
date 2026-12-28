"""Preview three source positions and optionally hold one matching profile."""

import argparse
from math import inf

import gprMax as g


def scene(mode="TM", matching="auto"):
    """A 5 mm step leaves four, three and two clear Yee rows in successive shots."""
    model = g.Scene()
    planar = mode != "3D"
    height = inf if planar else 0.12
    if planar:
        model.add(g.DomainMode(mode=mode))
    model.add(g.Domain(p1=(0.12, 0.12, height)))
    model.add(g.Discretisation(p1=(0.005,) * 3))
    model.add(g.TimeWindow(time=1.5e-9))
    model.add(g.PMLThickness(thickness=3))
    model.add(g.OMPThreads(n=2))

    axial = inf if planar else 0.06
    drive = g.MagneticDipole if mode == "TE" else g.HertzianDipole
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
    model.add(drive(p1=(0.025, 0.035, axial), polarisation="z", waveform_id="pulse"))
    model.add(g.SrcSteps(p1=(0.005, 0, 0)))
    model.add(g.Rx(p1=(0.09, 0.06, axial), outputs=["Hz" if mode == "TE" else "Ez"]))

    subgrid = g.SubGridDGTD(
        p1=(0.05, 0.05, 0 if planar else 0.05),
        p2=(0.07, 0.07, inf if planar else 0.07),
        interface_matching=matching,
    )
    subgrid.add(g.DGTDMesh(preset="coarser", max_frequency=6e9))
    subgrid.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
    model.add(subgrid)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["TM", "TE", "3D"], default="TM")
    parser.add_argument("--preview", action="store_true", help="Write geometry and scan JSON only")
    parser.add_argument("--common", action="store_true", help="Choose a single matching profile")
    args = parser.parse_args()
    matching = "auto-scan" if args.common else "auto"
    g.run(
        scenes=[scene(args.mode, matching)],
        n=3,
        geometry_fixed=True,
        geometry_only=args.preview,
        outputfile=f"scan_{args.mode}_{matching}",
        cpu_precision="double",
    )
