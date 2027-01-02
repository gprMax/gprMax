"""STEP round trip."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gprMax import cad

mm = 1e-3

original = cad.Assembly()
original.add(cad.Box((-12 * mm, -7 * mm, 0), (12 * mm, 7 * mm, 2 * mm)), name="support")
original.add(
    cad.Cylinder(
        (5 * mm, 0, 2 * mm), (5 * mm, 0, 11 * mm), 3 * mm, inner_radius=1.4 * mm
    ),
    name="sleeve",
)
with TemporaryDirectory() as folder:
    path = original.write_step(Path(folder) / "fixture.step")
    imported = cad.read_step(path, materials={"support": "board", "sleeve": "pec"})

placed = imported.rotate("z", 90).translate((-4 * mm, 0, -mm))
np.testing.assert_allclose(
    placed["sleeve"].centroid, [-4 * mm, 5 * mm, 5.5 * mm], atol=1e-10
)
grid = placed.voxelize(0.5 * mm)
assert set(grid.materials) == {"board", "pec"}
print("Voxel grid origin (m)", grid.origin)

cad.save_preview(
    placed,
    Path(__file__).with_suffix(".png"),
    "STEP round trip",
    "Two named components retain a shared pivot under rotation and translation.",
    camera=(-1.6, -1.1, 1.35),
)
