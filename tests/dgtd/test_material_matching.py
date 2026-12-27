"""Test automatic conductive matching against the independently fitted row tables."""

from contextlib import nullcontext
from copy import copy
from unittest.mock import patch

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.coupling import YeeCoupling
from gprMax.dgtd.material_matching import _DATABASE, profiles
from testing.dgtd.lossy_matching.cavity import _scene
from testing.dgtd.lossy_matching.profiles import use_profile
from testing.dgtd.lossy_matching.qualify import RESULTS, summarize
from testing.dgtd.lossy_matching.validate import candidates
from testing.dgtd.subgrid_interface_matching.compare import mesh
from tests.dgtd.test_dgtd import _matched_box


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("er,n", [(4, 4), (3, 3)])
def test_auto_reproduces_conductive_fit(tmp_path, er, n, backend, request):
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    dx, se = 0.003, 0.01
    rows, transverse = (candidates() | candidates(True))[er, 10][n]
    frequency = 5e9 / np.sqrt(er)
    fields = []
    for name, context in (("auto", nullcontext()), ("forced", use_profile(rows, transverse))):
        # A source four cells from the box blocks only the fourth row.
        scene = _scene(er, se, dx, 96, frequency, 3.2 / frequency, source_x=5 - n)
        lattice = mesh(size=np.full(3, 4), spacing=dx, midpoint=8)
        lattice["tet_names"] = np.array(["medium"])
        path = tmp_path / name
        with (
            patch("gprMax.dgtd.require_gmsh"),
            patch("gprMax.dgtd.runtime.read_mesh", return_value=lattice),
            context,
        ):
            g.run(
                scenes=[scene],
                outputfile=path,
                cpu_precision="double",
                gpu_precision="double",
                gpu=gpu,
                hide_progress_bars=True,
            )
        with h5py.File(path.with_suffix(".h5")) as h:
            np.testing.assert_allclose(
                h.attrs["dt"], dx / (np.sqrt(3) * g.config.c), rtol=1e-12, atol=0
            )
            dg = h["dgtd"]
            assert dg.attrs["interface_matching_requested"] == "auto"
            assert dg.attrs["interface_matching"] == f"material-{n}"
            np.testing.assert_array_equal(dg["yee_storage/rows"][:], rows)
            np.testing.assert_array_equal(dg["yee_storage/transverse"][:], transverse)
            assert "perimeter_rows" not in dg["yee_storage"]
            assert dg.attrs["yee_trace"] == "transverse-whitney"
            # Check shared, interior and exterior fields with no time shift.
            fields.append(np.stack([rx[k][:] for rx in h["rxs"].values() for k in ("Ez", "Hy")]))
    assert np.isfinite(fields).all() and np.all(np.linalg.norm(fields[0], axis=1) > 0)
    np.testing.assert_allclose(fields[0], fields[1], rtol=1e-12, atol=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize(
    "er,sigma_dx,pad,expected",
    [
        (20, 30e-6, 4, "none"),
        (4, 31e-6, 4, "none"),  # no interpolation between fits
        (3, 30e-6, 4, "material-4"),
        (3, 30e-6, 3, "material-3"),
        (3, 30e-6, 2, "none"),
        (3, 3e-6, 4, "material-4"),
        (3, 300e-6, 3, "none"),  # three rows worsened a held-out angle
        (2, 300e-6, 3, "none"),  # three rows worsened transmission
    ],
)
def test_conductive_clearance_and_calibration(monkeypatch, er, sigma_dx, pad, expected):
    grid, op = _matched_box(monkeypatch, pad=pad)
    grid.dgtd.interface_matching = "auto"
    # This fixture uses unit cells. Match the same sigma * dx as the 3 mm runs.
    grid.materials[0].er, grid.materials[0].se = er, sigma_dx
    assert YeeCoupling(op, grid, 1.0).profile == expected


@pytest.mark.unit
@pytest.mark.parametrize("er,expected", [(2, "none"), (3, "material-4"), (4, "material-3")])
def test_six_cell_regressions_exclude_only_the_affected_fits(monkeypatch, er, expected):
    grid, op = _matched_box(monkeypatch, cells=6)
    grid.dgtd.interface_matching = "auto"
    grid.materials[0].er, grid.materials[0].se = er, 300e-6
    assert YeeCoupling(op, grid, 1.0).profile == expected


@pytest.mark.unit
def test_conductive_matching_respects_face_material_and_user_selection(monkeypatch):
    grid, op = _matched_box(monkeypatch)
    grid.materials[0].er, grid.materials[0].se = 4, 30e-6
    grid.dgtd.interface_matching = "none"
    assert YeeCoupling(op, grid, 1.0).storage is None
    for profile in ("compact", *g.dgtd.BROADBAND_PROFILES):
        grid.dgtd.interface_matching = profile
        with pytest.raises(ValueError, match="lossless"):
            YeeCoupling(op, grid, 1.0)

    grid.dgtd.interface_matching = "auto"
    assert YeeCoupling(op, grid, 1.0).profile == "material-4"
    # Leave the DG material unchanged and give the Yee side another valid fit.
    grid.materials[0] = copy(grid.materials[0])
    grid.materials[0].se = 3e-6
    assert YeeCoupling(op, grid, 1.0).profile == "none"


@pytest.mark.unit
def test_only_qualified_conductive_profiles_are_available():
    fitted = candidates() | candidates(True)
    expected = {
        (r["er"], round(1000 * r["se"]), r["rows"], r["cells"])
        for r in summarize(RESULTS)
        if r["eligible"]
    }
    actual = set()
    for er, loss, sizes, profile in _DATABASE:
        ms = round(loss / 3e-6)
        n = profile.halo
        rows, transverse = fitted[er, ms][n]
        assert not profile.rows.flags.writeable
        np.testing.assert_array_equal(profile.rows, rows)
        np.testing.assert_array_equal(profile.transverse, transverse)
        assert np.all(rows > 0)
        assert rows[:, 3].sum() == pytest.approx(n)
        actual.update((er, ms, n, cells) for cells in sizes)
    assert expected and actual == expected


@pytest.mark.unit
def test_conductive_lookup_requires_calibrated_geometry_and_medium():
    from types import SimpleNamespace

    material = SimpleNamespace(er=3, mr=1, se=0.015, sm=0)
    assert [p.halo for p in profiles(material, 0.002, [4] * 3, 2)] == [4, 3]
    assert not profiles(material, 0.002, [4, 4, 6], 2)
    assert not profiles(material, 0.002, [8] * 3, 2)
    assert not profiles(material, 0.002, [4] * 3, 3)
    material.mr = 2
    assert not profiles(material, 0.002, [4] * 3, 2)
    material.mr, material.sm = 1, 100
    assert not profiles(material, 0.002, [4] * 3, 2)
