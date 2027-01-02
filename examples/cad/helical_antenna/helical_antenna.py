"""Helical antenna."""

from pathlib import Path

import numpy as np

from gprMax import cad

mm = 1e-3

radius, pitch, wire, turns = 10 * mm, 10 * mm, 0.8 * mm, 4
angle = np.linspace(0, turns * 2 * np.pi, turns * 24 + 1)
path = np.column_stack(
    (radius * np.cos(angle), radius * np.sin(angle), pitch * angle / (2 * np.pi))
)
frame = cad.WCS(origin=path[0], normal=(0, radius, pitch / (2 * np.pi)))
profile = cad.Disk((0, 0, 0), wire, wcs=frame, material_id="pec")
helix = profile.sweep(path)
length = turns * np.hypot(2 * np.pi * radius, pitch)
assert np.isclose(helix.volume, profile.area * length, rtol=1e-3, atol=0)

cad.save_preview(
    helix,
    Path(__file__).with_suffix(".png"),
    "Helical antenna",
    "A 1.6 mm round wire follows a four-turn helix with a 10 mm pitch.",
    camera=(1.1, -2.4, 0.9),
)
