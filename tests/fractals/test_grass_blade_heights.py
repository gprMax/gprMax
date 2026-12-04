"""End-to-end checks that #add_grass delivers the documented blade heights.

The command promises blades varying over the full requested height range:
a blade whose top discretises to the upper limit must exist, and its height
is its top cell minus the fractal box face cell. The geometry view stores
cells as (z, y, x), so the achieved height of a blade is the number of
grass cells in its column from the box face upwards.
"""

import h5py
import numpy as np
import pytest

import gprMax

FACE_CELL = 10  # box top at z = 0.010, dl = 0.001
DL = 1e-3

MODEL_TEMPLATE = """#domain: 0.02 0.02 0.02
#dx_dy_dz: 0.001 0.001 0.001
#pml_cells: 0
#time_window: 1e-9
#material: 6 0 1 0 soil
#fractal_box: 0 0 0 0.016 0.016 0.010 1.5 1 1 1 1 soil fb1 42
#add_grass: 0 0 0.010 0.016 0.016 0.010 1.5 {lower:g} {upper:g} {blades:d} fb1 {seed:d}
#geometry_view: 0 0 0 0.02 0.02 0.02 0.001 0.001 0.001 gview n
"""


def _run(tmp_path, monkeypatch, **kwargs):
    inputfile = tmp_path / "model.in"
    inputfile.write_text(MODEL_TEMPLATE.format(**kwargs))
    monkeypatch.chdir(tmp_path)
    gprMax.run(
        inputfile=inputfile,
        outputfile=tmp_path / "model",
        geometry_only=True,
        hide_progress_bars=True,
        log_level=30,
    )
    return tmp_path / "gview.vtkhdf"


def _grass_height_histogram(path):
    """Per-column count of grass cells above the box face."""

    with h5py.File(path, "r") as f:
        root = f["/VTKHDF"]
        raw_ids = root["FieldData/material_ids"][:]
        ids = [m.decode() if isinstance(m, bytes) else str(m) for m in raw_ids]
        grid = root["CellData/Material"][:] == ids.index("grass")
    assert grid.ndim == 3  # stored as (z, y, x)

    columns = {}
    for z in range(FACE_CELL, grid.shape[0]):
        for i, j in zip(*np.nonzero(grid[z])):
            key = (int(i), int(j))
            columns[key] = columns.get(key, 0) + 1
    return columns


def test_blades_reach_the_full_documented_height_range(tmp_path, monkeypatch):
    # Limits 0.012 and 0.014 on a box face at 0.010 promise blade heights
    # of 2 to 4 cells. With the previous half-open randint the top of the
    # range was never drawn and every blade stopped at 3 cells.
    path = _run(tmp_path, monkeypatch, lower=0.012, upper=0.014, blades=256, seed=42)

    histogram = _grass_height_histogram(path)
    assert histogram
    assert set(histogram.values()) == {2, 3, 4}


def test_a_sub_cell_height_range_builds_at_one_height(tmp_path, monkeypatch):
    # Both limits discretise to cell 11. This used to crash inside randint
    # with "low >= high"; every blade now takes that single height.
    path = _run(tmp_path, monkeypatch, lower=0.0106, upper=0.0114, blades=64, seed=42)

    histogram = _grass_height_histogram(path)
    assert histogram
    assert set(histogram.values()) == {1}


@pytest.mark.parametrize("limits", [(0.008, 0.010), (0.008, 0.009)])
def test_an_upper_limit_at_or_below_the_box_face_raises(tmp_path, monkeypatch, limits):
    # The requested range holds no blade height at all, so the build
    # rejects it instead of silently planting blades that never appear.
    inputfile = tmp_path / "model.in"
    inputfile.write_text(
        MODEL_TEMPLATE.format(lower=limits[0], upper=limits[1], blades=64, seed=42)
    )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="contains no blade height"):
        gprMax.run(
            inputfile=inputfile,
            outputfile=tmp_path / "model",
            geometry_only=True,
            hide_progress_bars=True,
            log_level=30,
        )
    assert not list(tmp_path.glob("gview*.vtkhdf"))
