"""A dielectric sphere in a DGTD subgrid coupled to the main Yee grid.

Run from the repository root: python -m examples.features.subgrids.dgtd_sphere_direct
All coordinates are in metres.
"""

import gprMax as g


def main():
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.090,) * 3))
    scene.add(g.Discretisation(p1=(0.003,) * 3))
    scene.add(g.TimeWindow(iterations=100))
    scene.add(g.OMPThreads(n=2))
    scene.add(g.PMLThickness(thickness=5))

    # A dipole illuminates the sphere along x. Sample Ez beyond the sphere.
    scene.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=6e9))
    scene.add(g.HertzianDipole(p1=(0.024, 0.042, 0.042), polarisation="z", waveform_id="pulse"))
    scene.add(g.Rx(id="transmitted", p1=(0.060, 0.042, 0.042), outputs=("Ez",)))

    # Fit a tetrahedral mesh to the 3 mm radius sphere inside a 12 mm DG box.
    dgtd = g.SubGridDGTD(
        id="sphere",
        p1=(0.036,) * 3,
        p2=(0.048,) * 3,
        interface_flux="characteristic",
        interface_time="symmetric",
    )
    dgtd.add(g.Material(id="dielectric", er=3, se=0.005, mr=1, sm=0))
    dgtd.add(g.Sphere(p1=(0.042,) * 3, r=0.003, material_id="dielectric"))
    dgtd.add(g.DGTDMesh(preset="coarser", max_frequency=18e9))
    dgtd.add(g.DGTDSolver(field_order=2))

    # The 3 mm main Yee grid supplies the fields at the DG boundary.
    scene.add(dgtd)
    g.run(scenes=[scene], outputfile="dgtd_sphere_direct", cpu_precision="double")


if __name__ == "__main__":
    main()
