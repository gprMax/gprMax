"""Coaxial connector."""

from math import isclose, pi
from pathlib import Path

from gprMax import cad

mm = 1e-3


coax = cad.Assembly()
# The three components start at x = -12 mm. The pin extends furthest.
for name, outer, inner, end_x, material in [
    ("insulator", 2.8, 0.8, 9, "ptfe"),
    ("pin", 0.8, 0, 13, "pec"),
    ("shield", 3.5, 2.8, 6, "pec"),
]:
    part = cad.Cylinder(
        (-12 * mm, 0, 0),
        (end_x * mm, 0, 0),
        outer * mm,
        inner_radius=inner * mm,
        material_id=material,
    )
    coax.add(part, name=name)
    expected = pi * (outer**2 - inner**2) * (end_x + 12) * mm**3
    assert isclose(part.volume, expected)

cad.save_preview(
    coax,
    Path(__file__).with_suffix(".png"),
    "Coaxial connector",
    "Concentric cylinders distinguish the pin, dielectric and outer conductor.",
    camera=(1.6, -1, 0.95),
)
