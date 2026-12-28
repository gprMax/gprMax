from math import inf
import gprMax as g

scene = g.Scene()
scene.add(g.DomainMode("TM"))
scene.add(g.Domain((0.30, 0.10, inf)))
scene.add(g.Discretisation((0.001,) * 3))
scene.add(g.PMLThickness(thickness=(5, 5, 0, 5, 5, 0)))  # Main grid only
scene.add(g.TimeWindow(time=5e-9))
scene.add(g.Material(er=9, se=0, mr=1, sm=0, id="slab_core"))
scene.add(g.Box(
    p1=(0.03, 0.04, 0), p2=(0.27, 0.06, inf), material_id="slab_core",
))

scene.add(g.EigenmodeBand(id="eigenmode_band", fmin=4e9, fmax=6e9, points=21))
scene.add(g.EigenmodePort(
    port=1, p1=(0.03, 0.005, 0), p2=(0.03, 0.095, inf),
    direction="+", modes=(1, 2), anchors="auto", matched=True,
))
scene.add(g.EigenmodePort(
    port=2, p1=(0.27, 0.005, 0), p2=(0.27, 0.095, inf),
    direction="-", modes=(1, 2), anchors="auto", matched=True,
))
scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))

# Sample the pulse on the centreline and across the full main grid.
scene.add(g.Rx(p1=(0.11, 0.05, inf)))
scene.add(g.Rx(p1=(0.17, 0.05, inf)))
scene.add(g.Rx(p1=(0.23, 0.05, inf)))

for time_ps in (850, 1100, 1350, 1600, 1900, 2200, 2500, 2800, 3100, 3400, 3650, 4200):
    scene.add(g.Snapshot(
        p1=(0, 0, 0), p2=(0.30, 0.10, inf), dl=(0.001,) * 3,
        time=time_ps * 1e-12, filename=f"straight_waveguide_{time_ps}ps",
        fileext=".h5",
    ))

g.run(scenes=[scene], outputfile="straight_waveguide")
