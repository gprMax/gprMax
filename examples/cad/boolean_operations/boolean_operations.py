"""Combining and cutting solids."""

from math import isclose, pi
from pathlib import Path

from gprMax import cad

mm = 1e-3

plate = cad.Box((-20 * mm, -12 * mm, 0), (20 * mm, 12 * mm, 3 * mm), material_id="pec")
boss = cad.Cylinder((-7 * mm, 0, 2 * mm), (-7 * mm, 0, 8 * mm), 8 * mm)
bore = cad.Cylinder((-7 * mm, 0, -mm), (-7 * mm, 0, 9 * mm), 4 * mm)
tool = cad.Box((7 * mm, -7 * mm, -mm), (13 * mm, 7 * mm, 5 * mm))
slot = plate.intersect(tool)
part = plate.add(boss).subtract(bore).subtract(slot)
volume = 40 * 24 * 3 + pi * 8**2 * 5 - pi * 4**2 * 8 - 6 * 14 * 3
assert isclose(part.volume, volume * mm**3)

cad.save_preview(
    part,
    Path(__file__).with_suffix(".png"),
    "Combining and cutting solids",
    "A raised boss, a through bore and a slot in one conducting plate.",
    camera=(0.7, -1.4, 1.2),
)
