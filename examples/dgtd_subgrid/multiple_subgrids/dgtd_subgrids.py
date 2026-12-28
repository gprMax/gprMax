"""Observe a pulse propagating between two DGTD subgrids on one Yee grid."""

from math import inf

import gprMax as g


def scene(mode="TM", reverse=False, *, refine=False):
    """Optionally select local mesh sizes with one pilot shared by both subgrids."""
    model = g.Scene()
    planar = mode != "3D"
    if planar:
        model.add(g.DomainMode(mode=mode))
    height = inf if planar else 0.12
    axial = inf if planar else 0.06
    model.add(g.Domain(p1=(0.24, 0.12, height)))
    model.add(g.Discretisation(p1=(0.005,) * 3))
    model.add(g.TimeWindow(time=1.5e-9))
    model.add(g.PMLThickness(thickness=3))
    model.add(g.OMPThreads(n=2))
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
    drive = g.MagneticDipole if mode == "TE" else g.HertzianDipole
    field = "Hz" if mode == "TE" else "Ez"
    model.add(drive(p1=(0.025, 0.06, axial), polarisation="z", waveform_id="pulse"))
    model.add(g.Rx(p1=(0.21, 0.06, axial), outputs=[field]))

    sites = [("near", 0.06), ("far", 0.16)]
    for name, centre in reversed(sites) if reverse else sites:
        subgrid = g.SubGridDGTD(
            p1=(centre - 0.01, 0.05, 0 if planar else 0.05),
            p2=(centre + 0.01, 0.07, inf if planar else 0.07),
            id=name,
        )
        subgrid.add(g.DGTDMesh(preset="coarser", max_frequency=6e9))
        subgrid.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet", mesh_refinement=refine))
        subgrid.add(g.Rx(p1=(centre, 0.06, axial), id="middle", outputs=[field]))
        model.add(subgrid)
    return model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true", help="Run a shared mesh refinement pilot")
    args = parser.parse_args()
    name = "two_subgrids_refined" if args.refine else "two_subgrids"
    g.run(scenes=[scene(refine=args.refine)], outputfile=name, cpu_precision="double")
