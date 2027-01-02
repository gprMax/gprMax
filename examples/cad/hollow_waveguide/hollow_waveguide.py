"""Hollow rectangular waveguide."""

from math import isclose
from pathlib import Path

from gprMax import cad

mm = 1e-3

a, b, t, length = 22.86 * mm, 10.16 * mm, mm, 42 * mm
outer = cad.Box(
    (-length / 2, -a / 2 - t, -b / 2 - t), (length / 2, a / 2 + t, b / 2 + t)
)
channel = cad.Box((-length / 2 - mm, -a / 2, -b / 2), (length / 2 + mm, a / 2, b / 2))
guide = outer.subtract(channel).assigned(material_id="pec")
assert isclose(guide.volume, length * ((a + 2 * t) * (b + 2 * t) - a * b))

cad.save_preview(
    guide,
    Path(__file__).with_suffix(".png"),
    "Hollow rectangular waveguide",
    "The 22.86 × 10.16 mm air channel passes through both end faces.",
    camera=(1.4, -1.1, 0.76),
)
