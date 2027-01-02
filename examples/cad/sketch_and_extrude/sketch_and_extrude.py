"""Extruding a planar sketch."""

from math import isclose
from pathlib import Path

from gprMax import cad

mm = 1e-3


left, right = -12 * mm, 12 * mm
contours = []
for radius in (9 * mm, 3 * mm):
    contour = (
        cad.Sketch((left, -radius))
        .line_to((right, -radius))
        .arc_to((right + radius, 0), (right, radius))
        .line_to((left, radius))
        .arc_to((left - radius, 0), (left, -radius))
    )
    contours.append(contour)

outer, slot = contours
profile = outer.close(holes=(slot,), material_id="pec")
lug = profile.extrude((0, 0, 5 * mm))
assert isclose(lug.volume, profile.area * 5 * mm)

cad.save_preview(
    lug,
    Path(__file__).with_suffix(".png"),
    "Extruding a planar sketch",
    "Two semicircles and two straight edges form the profile of a slotted lug.",
    camera=(-0.6, -1.5, 1.6),
)
