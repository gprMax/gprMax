"""Waveguide elbow."""

from math import isclose, pi
from pathlib import Path

from gprMax import cad

mm = 1e-3

radius = 28 * mm


# Place both rectangles in the xz plane, centred on the bend radius.
contours = []
for width, height in [(16 * mm, 10 * mm), (14 * mm, 8 * mm)]:
    rectangle = [
        (radius + x * width / 2, 0, z * height / 2)
        for x, z in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    contours.append(rectangle)

outer, channel = contours
profile = cad.Polygon(outer, holes=[channel], material_id="pec")
elbow = profile.revolve((0, 0, 0), (0, 0, 1), angle=90)
assert isclose(elbow.volume, profile.area * radius * pi / 2)

cad.save_preview(
    elbow,
    Path(__file__).with_suffix(".png"),
    "Waveguide elbow",
    "A rectangular annulus follows a 90° bend with a 28 mm centreline radius.",
    camera=(-1.2, -1.5, 1.3),
)
