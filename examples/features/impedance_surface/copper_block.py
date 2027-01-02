from math import inf
import gprMax as g

scene = g.Scene()
scene.add(g.Domain(p1=(0.080, 0.040, inf)))
scene.add(g.DomainMode("TM"))
scene.add(g.Discretisation(p1=(0.001,) * 3))
scene.add(g.PMLThickness(thickness=(8, 0, 0, 8, 0, 0)))
scene.add(g.TimeStepStabilityFactor(0.99))
scene.add(g.TimeWindow(time=1.5e-9))

scene.add(g.SurfaceImpedance(
    id="cu", preset="copper", fit_frequency_range=(1e9, 15e9),
    fit_order="auto", fit_tolerance=2e-3, plot_fit=False,
))
scene.add(g.Box(p1=(0.060, 0.004, 0), p2=(0.064, 0.036, inf),
                material_id="cu", averaging="n"))

scene.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
scene.add(g.HertzianDipole((0.030, 0.020, inf), "z", "pulse"))
scene.add(g.Rx((0.045, 0.020, inf), outputs=["Ez"]))

g.run(scenes=[scene], outputfile="cu", cpu_precision="double")
