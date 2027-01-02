"""Four-element patch array."""

from pathlib import Path

from gprMax import cad

mm = 1e-3

thickness = 1.6 * mm
copper = 0.07 * mm
array = cad.Assembly()
array.add(
    cad.Box(
        (-48 * mm, -14 * mm, -thickness), (48 * mm, 14 * mm, 0), material_id="board"
    ),
    name="substrate",
)
array.add(
    cad.Box(
        (-48 * mm, -14 * mm, -thickness - copper),
        (48 * mm, 14 * mm, -thickness),
        material_id="pec",
    ),
    name="ground",
)
patch = cad.Box((-7 * mm, -6 * mm, 0), (7 * mm, 6 * mm, copper), material_id="pec")
for i in range(4):
    array.add(patch.translate(((i - 1.5) * 22 * mm, 0, 0)), name=f"patch_{i+1}")
assert len(array.parts) == 6

cad.save_preview(
    array,
    Path(__file__).with_suffix(".png"),
    "Four-element patch array",
    "Four 14 × 12 mm patches share a substrate and a ground plane.",
    camera=(0.68, -1.5, 1.65),
)
