"""Pyramidal horn."""

from math import isclose
from pathlib import Path

from gprMax import cad

mm = 1e-3

length = 50 * mm

# Extend the inner loft beyond both ends so the aperture stays open.
profiles = []
for x, wall in [(0, mm), (length, mm), (-mm, 0), (length + mm, 0)]:
    a = 11 * mm + 15 * mm * x / length + wall
    b = 5 * mm + 12 * mm * x / length + wall
    profiles.append(cad.Polygon([(x, -a, -b), (x, a, -b), (x, a, b), (x, -a, b)]))

shell = cad.loft(profiles[:2], ruled=True)
air = cad.loft(profiles[2:], ruled=True)
horn = shell.subtract(air).assigned(material_id="pec")
assert isclose(horn.volume, 50 * (2 * (37 + 22) + 4) * mm**3)

cad.save_preview(
    horn,
    Path(__file__).with_suffix(".png"),
    "Pyramidal horn",
    "The clear aperture expands from 22 × 10 mm to 52 × 34 mm over 50 mm.",
    camera=(1.75, -1.15, 0.88),
)
