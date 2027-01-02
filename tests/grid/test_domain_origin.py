# SPDX-License-Identifier: GPL-3.0-or-later
"""A change of world coordinates must leave the discrete problem unchanged."""

from math import inf

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.ntff.frequency_domain import evaluate_saved_surface_dft
from gprMax.user_inputs import MainGridUserInput

DL = 0.001
# The lower corner need not be a multiple of the grid spacing.
OFFSET = np.array([-0.0125, -0.015, -0.01125])


@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
def test_size_and_corner_forms(domain):
    lo, hi = tuple(OFFSET), (0.021, 0.02, inf)
    assert tuple(domain(hi).p1) == (0, 0, 0)
    assert tuple(domain(hi).p2) == hi
    bounds = domain(p1=lo, p2=hi)
    assert tuple(bounds.p1) == lo
    assert tuple(bounds.p2) == hi
    for invalid in (lo, (0.021, -0.03, inf), (0.021, 0.02, float("nan"))):
        with pytest.raises(ValueError):
            domain(lo, invalid)
    with pytest.raises(ValueError):
        domain((-inf, 0, 0), hi)


def test_half_cell_ties_and_vectors():
    grid = FDTDGrid()
    grid.domain_origin = OFFSET
    grid.dl = np.array([0.001, 0.002, 0.003])
    uip = MainGridUserInput(grid)
    displacement = grid.dl * [3.5, 2.5, 0.5]
    indices = uip.discretise_vector(displacement)
    np.testing.assert_array_equal(uip.discretise_point(OFFSET + displacement), indices)
    np.testing.assert_allclose(uip.static_position(indices), OFFSET + indices * grid.dl)


def _run(directory, origin, kind):
    directory.mkdir()
    scene = g.Scene()

    def xyz(*indices):
        return tuple(origin + np.array(indices) * DL)

    upper = xyz(30, 30, 30)
    scene.add(g.Domain(tuple(origin), upper) if origin.any() else g.Domain(upper))
    scene.add(g.Discretisation((DL,) * 3))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.TimeWindow(iterations=45))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=25e9, id="wave"))
    scene.add(g.HertzianDipole(p1=xyz(15, 15, 15), polarisation="z", waveform_id="wave"))
    scene.add(g.Rx(p1=xyz(15, 18, 15)))
    scene.add(g.RxArray(p1=xyz(12, 12, 14), p2=xyz(14, 12, 14), dl=(DL, 0, 0)))
    scene.add(g.GeometryObjectsWrite(p1=tuple(origin), p2=upper, filename=str(directory / "geo")))
    scene.add(
        g.Snapshot(p1=xyz(3, 3, 3), p2=xyz(27, 27, 27), dl=(2 * DL,) * 3, filename="snap", fileext=".h5", iterations=10)
    )
    if kind == "pml":
        scene.add(g.PMLSlab(p1=xyz(3, 6, 6), p2=xyz(10, 24, 24), maximum_face="x0", build_pec=True))
        scene.add(g.Box(p1=xyz(20, 3, 4), p2=xyz(22, 6, 18), material_id="pec"))
    else:
        transform, field = (
            (g.KSIRFrequencyTransform, g.KSIRFarField) if kind == "ksir" else (g.NTFFFrequencyTransform, g.NTFFFarField)
        )
        scene.add(g.NTFFSurface(xyz(6, 6, 6), xyz(24, 24, 24), "surface"))
        scene.add(transform("surface", "spectrum", [12e9]))
        scene.add(field(60.0, 30.0, "spectrum"))
    path = directory / "model"
    g.run(scenes=[scene], n=1, outputfile=path, hide_progress_bars=True, log_level=40)
    results = {}
    with h5py.File(directory / "geo.h5") as geo:
        np.testing.assert_allclose(geo.attrs["origin_xyz"], origin)
        for name in ("data", "ID", "rigidE", "rigidH"):
            results[name] = geo[name][:]
    with h5py.File(directory / "model_snaps" / "snap.h5") as snap:
        np.testing.assert_allclose(snap.attrs["origin"], xyz(3, 3, 3))
    with h5py.File(path.with_suffix(".h5")) as f:
        np.testing.assert_allclose(f.attrs["origin_xyz"], origin)
        for group in ("rxs", "srcs"):
            for obj in f[group].values():
                np.testing.assert_allclose(obj.attrs["Position"], xyz(*obj.attrs["GridPosition"]), atol=1e-10)
        assert len(f["rxs"]) == 4
        for name, rx in f["rxs"].items():
            results[name] = rx["Ez"][:]
        assert np.any(results["rx1"])
        if kind != "pml":
            surface = f["ntff/surface"]
            np.testing.assert_allclose(surface.attrs["physical_origin"], xyz(15, 15, 15), atol=1e-9)
            results["far"] = surface["frequency/spectrum/far_field/ff1/fields/Etheta"][:]
    if kind == "ksir":
        saved = evaluate_saved_surface_dft(path.with_suffix(".h5"), "spectrum", [60.0], [30.0])
        results["reload"] = saved.range_normalized_fields["Ez"]
    return results


@pytest.mark.parametrize("kind", ["pml", "ksir", "equivalent_current"])
def test_shifted_run(tmp_path, kind):
    original = _run(tmp_path / "original", np.zeros(3), kind)
    shifted = _run(tmp_path / "shifted", OFFSET, kind)
    for key, expected in original.items():
        if key in ("far", "reload"):
            assert np.any(expected)
            np.testing.assert_allclose(shifted[key], expected, rtol=2e-6)
        else:
            np.testing.assert_array_equal(shifted[key], expected, err_msg=key)


@pytest.mark.parametrize("mode,polarisation", [("TM", "z"), ("TE", "x")])
def test_shifted_invariant_axis(tmp_path, mode, polarisation):
    def simulate(path, origin):
        def p(i, j):
            return (origin[0] + i * DL, origin[1] + j * DL, inf)

        scene = g.Scene()
        scene.add(g.DomainMode(mode=mode))
        scene.add(g.Domain(tuple(origin), p(30, 30)))
        scene.add(g.Discretisation((DL,) * 3))
        scene.add(g.PMLThickness(thickness=0))
        scene.add(g.TimeWindow(iterations=30))
        scene.add(g.OMPThreads(n=1))
        scene.add(g.Waveform(wave_type="ricker", amp=1, freq=25e9, id="wave"))
        scene.add(g.HertzianDipole(p1=p(15, 15), polarisation=polarisation, waveform_id="wave"))
        scene.add(g.Box(p1=p(3, 6), p2=p(6, 12), material_id="pec"))
        scene.add(g.Rx(p1=p(15, 17)))
        g.run(scenes=[scene], n=1, outputfile=path, hide_progress_bars=True, log_level=40)
        with h5py.File(path.with_suffix(".h5")) as f:
            rx = f["rxs/rx1"]
            xyz = origin + np.array([15, 17, int(mode == "TE")]) * DL
            np.testing.assert_allclose(rx.attrs["Position"], xyz, atol=1e-10)
            return rx["E" + polarisation][:]

    expected = simulate(tmp_path / "reference", np.zeros(3))
    assert np.any(expected)
    np.testing.assert_array_equal(simulate(tmp_path / "shifted", OFFSET), expected)
