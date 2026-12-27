"""Observe a pulse propagating between two fitted regions on one Yee grid."""

from math import inf

import gprMax as g


def scene(mode="TM", reverse=False):
    model = g.Scene()
    planar = mode != "3D"
    if planar:
        model.add(g.DomainMode(mode=mode))
    height = inf if planar else 0.12
    axial = inf if planar else 0.06
    model.add(g.Domain(p1=(0.24, 0.12, height)))
    model.add(g.Discretisation(p1=(0.005,) * 3))
    model.add(g.TimeWindow(iterations=100))
    model.add(g.PMLThickness(thickness=3))
    model.add(g.OMPThreads(n=2))
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
    drive = g.MagneticDipole if mode == "TE" else g.HertzianDipole
    field = "Hz" if mode == "TE" else "Ez"
    model.add(drive(p1=(0.025, 0.06, axial), polarisation="z", waveform_id="pulse"))
    model.add(g.Rx(p1=(0.21, 0.06, axial), outputs=[field]))

    sites = [("near", 0.06), ("far", 0.16)]
    for name, centre in reversed(sites) if reverse else sites:
        patch = g.SubGridDGTD(
            p1=(centre - 0.01, 0.05, 0 if planar else 0.05),
            p2=(centre + 0.01, 0.07, inf if planar else 0.07),
            id=name,
        )
        patch.add(g.DGTDMesh(preset="coarser", max_frequency=6e9))
        patch.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
        patch.add(g.Rx(p1=(centre, 0.06, axial), id="middle", outputs=[field]))
        model.add(patch)
    return model


if __name__ == "__main__":
    g.run(scenes=[scene()], outputfile="two_patches", cpu_precision="double")
