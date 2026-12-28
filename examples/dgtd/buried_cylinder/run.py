"""Record a 2D TM A-scan above a buried metal cylinder using standalone DGTD."""

from math import inf

import gprMax as g


def scene(target=True):
    """Omit the cylinder with target=False to record a background trace."""
    model = g.Scene()
    model.add(g.DomainMode("TM"))
    model.add(g.OMPThreads(2))
    model.add(g.TimeWindow(time=3.2e-9))
    model.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))

    # The upper half is air. The cylinder extends along the invariant z axis.
    domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.36, 0.36, inf))
    domain.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))
    if target:
        domain.add(g.Cylinder(p1=(0.18, 0.10, 0), p2=(0.18, 0.10, inf), r=0.02, material_id="pec"))
    domain.add(g.PMLThickness(thickness_m=0.04))

    # Start with a fitted mesh and let a short pilot refine it locally.
    domain.add(g.DGTDMesh(preset="coarse", max_frequency=2.4e9, geometry_order=2))
    refinement = g.DGTDMeshRefinement(fraction=0.05, target_size=0.006)
    domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3", mesh_refinement=refinement))
    model.add(domain)

    # Keep the transmitter and receiver 20 mm above the soil.
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    model.add(g.HertzianDipole(p1=(0.16, 0.20, inf), polarisation="z", waveform_id="pulse"))
    model.add(g.Rx(p1=(0.20, 0.20, inf), outputs=["Ez"]))
    return model


if __name__ == "__main__":
    g.run(scenes=[scene()], outputfile="cylinder", hide_progress_bars=True)
