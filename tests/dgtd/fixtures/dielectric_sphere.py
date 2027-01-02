"""A dielectric sphere in a DGTD subgrid illuminated by a Yee dipole."""

from pathlib import Path

import gprMax


def scene(
    order=2,
    match_yee=False,
    mesh_frequency=18e9,
    *,
    conductivity=0.0,
    integrator="auto",
    geometry_order="auto",
    lts_levels=4,
    interface_matching="auto",
):
    model = gprMax.Scene()
    model.add(gprMax.Domain(p1=(0.09,) * 3))
    model.add(gprMax.Discretisation(p1=(0.003,) * 3))
    model.add(gprMax.TimeWindow(iterations=200))
    model.add(gprMax.PMLThickness(thickness=5))
    model.add(gprMax.OMPThreads(4))
    model.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=6e9, id="pulse"))
    model.add(
        gprMax.HertzianDipole(p1=(0.021, 0.042, 0.042), polarisation="z", waveform_id="pulse")
    )
    model.add(gprMax.Rx(p1=(0.063, 0.042, 0.042), id="transmitted"))
    subgrid = gprMax.SubGridDGTD(
        p1=(0.036,) * 3, p2=(0.048,) * 3, interface_matching=interface_matching
    )
    subgrid.add(gprMax.GmshGeometry(Path(__file__).with_suffix(".geo"), length_scale=1e-3))
    subgrid.add(
        gprMax.DGTDMesh(
            preset="normal" if mesh_frequency is not None else None,
            max_frequency=mesh_frequency,
            geometry_order=geometry_order,
            match_yee=match_yee,
        )
    )
    subgrid.add(
        gprMax.DGTDSolver(field_order=order, time_integrator=integrator, lts_levels=lts_levels)
    )
    subgrid.add(gprMax.Material(er=3, se=conductivity, mr=1, sm=0, id="dielectric"))
    subgrid.add(gprMax.Rx(p1=(0.042,) * 3, id="inside"))
    model.add(subgrid)
    return model
