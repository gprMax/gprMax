"""Parametric flange."""

from math import isclose, pi, sin
from pathlib import Path

from gprMax import cad

mm = 1e-3
count = 8

radius, drill = 18 * mm, 2 * mm
if count < 2 or radius * sin(pi / count) <= drill:
    raise ValueError("Choose a count with separate mounting holes")
flange = cad.Cylinder(
    (0, 0, 0), (0, 0, 5 * mm), 24 * mm, inner_radius=10 * mm, material_id="pec"
)
tool = cad.Cylinder((radius, 0, -mm), (radius, 0, 6 * mm), drill)
expected = flange.volume - count * pi * drill**2 * 5 * mm
for i in range(count):
    flange = flange.subtract(tool.rotate("z", 360 * i / count))
assert isclose(flange.volume, expected)

cad.save_preview(
    flange,
    Path(__file__).with_suffix(".png"),
    "Parametric flange",
    f"{count} holes share a 36 mm bolt circle around a 20 mm aperture.",
    camera=(0.85, -1.6, 2.2),
)
