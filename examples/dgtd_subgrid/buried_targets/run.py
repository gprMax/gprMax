"""Record an A-scan above a buried metal cylinder and an air-filled void."""

from math import inf

import gprMax as g


def scene(method="subgrid", *, target=True, dx=0.005, preset="coarse", order=2, frequency=2.4e9):
    """Use a DGTD subgrid, pure FDTD or standalone DGTD. Set target=False for soil alone."""
    if method not in ("subgrid", "fdtd", "dgtd"):
        raise ValueError("Choose 'subgrid', 'fdtd' or 'dgtd'")
    model = g.Scene()
    model.add(g.DomainMode("TM"))
    model.add(g.TimeWindow(time=3.2e-9))
    model.add(g.OMPThreads(2))
    model.add(g.PMLThickness(thickness_m=0.040))
    model.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))

    # Keep the transmitter and receiver 20 mm above the soil.
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    model.add(g.HertzianDipole((0.16, 0.20, inf), "z", "pulse"))
    model.add(g.Rx((0.20, 0.20, inf), outputs=["Ez"]))

    size = (0.36, 0.36, inf)
    if method == "dgtd":
        region = g.DGTDDomain(p1=(0, 0, 0), p2=size)
    else:
        model.add(g.Domain(size))
        model.add(g.Discretisation((dx,) * 3))
        region = model
    region.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))

    if method == "subgrid":
        # Match the soil on both sides of the interface before adding the targets.
        lower, upper = (0.10, 0.06, 0), (0.26, 0.15, inf)
        region = g.SubGridDGTD(p1=lower, p2=upper, id="targets")
        region.add(g.Box(p1=lower, p2=upper, material_id="soil"))
    if target:
        region.add(g.Cylinder(p1=(0.15, 0.11, 0), p2=(0.15, 0.11, inf), r=0.020, material_id="pec"))
        region.add(
            g.Cylinder(p1=(0.21, 0.09, 0), p2=(0.21, 0.09, inf), r=0.015, material_id="free_space")
        )
    if method != "fdtd":
        region.add(g.DGTDMesh(preset, max_frequency=frequency, geometry_order=min(order, 3)))
        region.add(g.DGTDSolver(field_order=order, mesh_refinement=True))
        model.add(region)
    return model


if __name__ == "__main__":
    g.run(scenes=[scene()], outputfile="targets", cpu_precision="double")
