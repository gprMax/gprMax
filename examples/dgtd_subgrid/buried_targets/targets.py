from math import inf
import gprMax as g

# Build the 5 mm Yee grid and fill the lower half with soil.
scene = g.Scene()
scene.add(g.Domain((0.36, 0.36, inf)))
scene.add(g.DomainMode("TM"))
scene.add(g.Discretisation((0.005,) * 3))
scene.add(g.TimeWindow(time=3.2e-9))
scene.add(g.OMPThreads(2))
scene.add(g.PMLThickness(thickness_m=0.040))
scene.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))
scene.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))

# Keep the transmitter and receiver on the Yee grid.
scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
scene.add(g.HertzianDipole((0.16, 0.20, inf), "z", "pulse"))
scene.add(g.Rx((0.20, 0.20, inf), outputs=["Ez"]))

# Place the subgrid corners on Yee grid planes. Match the soil on
# both sides of the boundary before adding the metal and air cylinders.
lower = (0.10, 0.06, 0)
upper = (0.26, 0.15, inf)
subgrid = g.SubGridDGTD(p1=lower, p2=upper, id="targets")
subgrid.add(g.Box(p1=lower, p2=upper, material_id="soil"))
subgrid.add(g.Cylinder(p1=(0.15, 0.11, 0), p2=(0.15, 0.11, inf),
                       r=0.020, material_id="pec"))
subgrid.add(g.Cylinder(p1=(0.21, 0.09, 0), p2=(0.21, 0.09, inf),
                       r=0.015, material_id="free_space"))

# Start with a coarse mesh and quadratic edges around both targets.
subgrid.add(g.DGTDMesh(preset="coarse", max_frequency=2.4e9, geometry_order=2))

# With mesh_refinement=True, a short P1 pilot chooses where to refine
# and how small to make the triangles. The Yee spacing stays at 5 mm.
# Set it to False to skip the pilot and use the starting mesh.
subgrid.add(g.DGTDSolver(field_order=2, mesh_refinement=True))
scene.add(subgrid)

g.run(scenes=[scene], outputfile="targets", cpu_precision="double")
