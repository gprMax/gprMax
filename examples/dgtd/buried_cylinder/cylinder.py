from math import inf
import gprMax as g

scene = g.Scene()
scene.add(g.DomainMode("TM"))
scene.add(g.OMPThreads(2))
scene.add(g.TimeWindow(time=3.2e-9))
scene.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))

# Fill the lower half with soil and bury the cylinder in it.
domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.36, 0.36, inf))
domain.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))
domain.add(g.Cylinder(p1=(0.18, 0.10, 0), p2=(0.18, 0.10, inf),
                      r=0.02, material_id="pec"))
domain.add(g.PMLThickness(thickness_m=0.04))

# Start with a coarse mesh. Quadratic edges follow the circular boundary.
domain.add(g.DGTDMesh(preset="coarse", max_frequency=2.4e9, geometry_order=2))

# A short P1 pilot finds where the fields vary most. Here we request
# 6 mm elements in the top 5% of eligible triangles to reproduce the plot.
# For automatic settings, skip the next line and use mesh_refinement=True.
refinement = g.DGTDMeshRefinement(fraction=0.05, target_size=0.006)

# Restart with P2 fields on the accepted mesh.
domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3",
                        mesh_refinement=refinement))
scene.add(domain)

# Place the transmitter and receiver 20 mm above the soil.
scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
scene.add(g.HertzianDipole((0.16, 0.20, inf), "z", "pulse"))
scene.add(g.Rx((0.20, 0.20, inf), outputs=["Ez"]))

g.run(scenes=[scene], outputfile="cylinder")
