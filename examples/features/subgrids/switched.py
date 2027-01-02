"""3:1 switched Huygens subgrid: a dielectric sphere in free space (CPU)."""

import gprMax

scene = gprMax.Scene()
scene.add(gprMax.Domain(p1=(0.15, 0.15, 0.15)))
scene.add(gprMax.Discretisation(p1=(0.003,) * 3))
scene.add(gprMax.TimeWindow(time=2e-9))
scene.add(gprMax.PMLThickness(thickness=6))

# Main-grid illumination. The outer surface spans 0.051 to 0.099 m.
scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=2e9, id="pulse"))
scene.add(gprMax.HertzianDipole(p1=(0.036, 0.075, 0.075), polarisation="z", waveform_id="pulse"))
scene.add(gprMax.Rx(p1=(0.114, 0.075, 0.075), id="transmitted"))

# The corners describe the inner surface. The fine spacing is 1 mm.
fine = gprMax.SubGridSHSG(p1=(0.060,) * 3, p2=(0.090,) * 3, ratio=3, id="target")
scene.add(fine)
fine.add(gprMax.Material(er=4, se=0, mr=1, sm=0, id="dielectric"))
fine.add(gprMax.Sphere(p1=(0.075,) * 3, r=0.008, material_id="dielectric"))
fine.add(gprMax.Rx(p1=(0.075,) * 3, id="centre"))

gprMax.run(
    scenes=[scene],
    subgrid=True,
    autotranslate=True,
    cpu_precision="double",
    outputfile="switched",
)
