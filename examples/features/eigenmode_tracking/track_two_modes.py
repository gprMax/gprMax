from math import inf
import gprMax as g

scene = g.Scene()
scene.add(g.Domain(p1=(0.160, 0.064, inf)))
scene.add(g.DomainMode("TM"))
scene.add(g.Discretisation(p1=(0.001,) * 3))
scene.add(g.PMLThickness(thickness=(10, 5, 0, 10, 5, 0)))
scene.add(g.TimeWindow(time=5e-9))

# Leave a 40 mm air gap between the two conducting walls.
scene.add(g.Box(p1=(0.040, 0.010, 0), p2=(0.120, 0.012, inf), material_id="pec"))
scene.add(g.Box(p1=(0.040, 0.052, 0), p2=(0.120, 0.054, inf), material_id="pec"))

scene.add(g.EigenmodeBand(id="band", fmin=9e9, fmax=10e9, points=11))
scene.add(g.EigenmodePort(
    port=1, p1=(0.040, 0.012, 0), p2=(0.040, 0.052, inf),
    direction="+", modes=(1, 2), tracking="auto", anchors="auto",
    matched=True, plot_fields=False,
))
scene.add(g.EigenmodePort(
    port=2, p1=(0.120, 0.012, 0), p2=(0.120, 0.052, inf),
    direction="-", modes=(1, 2), tracking="auto", anchors="auto",
    matched=True, plot_fields=False,
))
scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))

g.run(scenes=[scene], outputfile="tracked")
