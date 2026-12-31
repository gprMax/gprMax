"""Physical feed support, frequency sampling and archived dipole observables."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from scipy.constants import c
from testing.other_codes.cst.dgtd.dipole_fdtd import _weighted_edges

RESULTS = Path(__file__).resolve().parents[2] / "testing/other_codes/cst/dgtd"


def _rows(filename):
    with (RESULTS / filename).open() as stream:
        return list(csv.DictReader(stream))


def _s11(row):
    return complex(float(row["S11_real"]), float(row["S11_imag"]))


@pytest.mark.parametrize("step", [1.0, 0.5, 1 / 3])
@pytest.mark.parametrize("sheet", [True, False])
def test_current_and_voltage_weights(step, sheet):
    edges = list(_weighted_edges(step, sheet))
    xyz = np.asarray([location for location, weight in edges])
    weights = np.asarray([weight for location, weight in edges])
    # Each transverse cut carries one ampere. A 1 V/m field gives -4 mV.
    assert (weights > 0).all()
    assert not sheet or (xyz[:, 1] == 0).all()
    for z in np.unique(xyz[:, 2]):
        cut = xyz[:, 2] == z
        assert weights[cut].sum() == pytest.approx(1)
        np.testing.assert_allclose(weights[cut] @ xyz[cut, :2], 0, atol=1e-15)
    assert -weights.sum() * step * 1e-3 == pytest.approx(-0.004)


def test_saved_dipole_observables():
    results = RESULTS / "dipole_comparison.csv"
    groups = defaultdict(list)
    with results.open() as stream:
        for row in csv.DictReader(stream):
            key = (row["solver"], row["feed"], row["mesh_mm"], row["CST_delta_limit"])
            groups[key].append(float(row["frequency_GHz"]))
            if row["feed"] != "line":
                assert float(row["feed_width_mm"]) == pytest.approx(np.sqrt(np.pi) * c / 3e8)
            reflection = _s11(row)
            impedance = complex(float(row["Zin_real_ohm"]), float(row["Zin_imag_ohm"]))
            assert 0 < abs(reflection) < 1
            assert (impedance - 50) / (impedance + 50) == pytest.approx(reflection)
            assert float(row["S11_dB"]) == pytest.approx(20 * np.log10(abs(reflection)))
    assert {key[0] for key in groups} == {"FDTD", "DGTD P2", "CST FEM"}
    for band in groups.values():
        np.testing.assert_allclose(band, np.linspace(2, 3, 5))


def test_cst_clearance_controls_use_same_sheet_reference():
    sheet = {
        row["frequency_GHz"]: _s11(row)
        for row in _rows("dipole_comparison.csv")
        if row["feed"] == "sheet" and float(row["mesh_mm"]) == pytest.approx(1 / 3)
    }
    cases = _rows("dipole_face_controls.csv")
    baseline = {row["frequency_GHz"]: _s11(row) for row in cases if row["case"] == "baseline"}
    assert len(sheet) == len(baseline) == 5
    assert len(cases) == 20
    for row in cases:
        f = row["frequency_GHz"]
        assert float(row["abs_delta_baseline"]) == pytest.approx(abs(_s11(row) - baseline[f]))
        assert float(row["abs_delta_FDTD_sheet"]) == pytest.approx(abs(_s11(row) - sheet[f]))


def test_voxel_areas_and_coincident_histories():
    nominal = np.pi * (c / 3e8) ** 2
    coarse = defaultdict(list)
    rows = _rows("dipole_voxels.csv")
    assert len(rows) == 30
    for row in rows:
        h = float(row["spacing_mm"])
        assert float(row["requested_area_mm2"]) == pytest.approx(nominal)
        assert float(row["voxel_area_mm2"]) == pytest.approx(int(row["cells_per_slice"]) * h**2)
        if h == 1:
            coarse[row["shape"]].append(_s11(row))
    assert len(coarse["box"]) == len(coarse["cylinder"]) == 5
    np.testing.assert_allclose(coarse["box"], coarse["cylinder"], atol=1e-13)


def test_matched_volume_ports_and_cst_readback():
    def key(row):
        return row["shape"], row["spacing_mm"], row["frequency_GHz"]

    controls = {key(row): row for row in _rows("dipole_voxels.csv")}
    native = _rows("dipole_native_fdtd.csv")
    assert len(native) == len(controls) == 30
    for row in native:
        ref = controls[key(row)]
        assert float(row["voxel_area_mm2"]) == pytest.approx(float(ref["voxel_area_mm2"]))
        delta = abs(_s11(row) - _s11(ref))
        assert delta == pytest.approx(float(row["abs_delta_prescribed_current"]))
        assert delta < 7e-5 * float(row["spacing_mm"]) ** 2
    face = _rows("dipole_extrusion.csv")
    assert len(face) == 15
    assert all(row["stopping"] == "converged" for row in face)
    assert max(float(row["abs_delta_readback"]) for row in face) < 1e-12


@pytest.mark.unit
def test_gprmax_dipole_feeds():
    directory = Path(__file__).resolve().parents[2] / "examples/dgtd/dipole/results"
    table = np.genfromtxt(directory / "refinement.csv", names=True, dtype=None, encoding="utf-8", delimiter=",")
    cases = {f"{key}{level}" for key in ("line", "volume") for level in range(3)}
    assert set(table["case"]) == cases | {"yee2", "yee4", "yee5", "yee6"}
    z = {}
    for case in set(table["case"]):
        rows = table[table["case"] == case]
        f = rows["frequency_hz"]
        np.testing.assert_allclose(f, np.linspace(2e9, 3e9, 41))
        assert len(set(rows["cells"])) == 1 and rows["cells"][0] > 0
        z[case] = rows["R_ohm"] + 1j * rows["X_ohm"]
        s = rows["S_real"] + 1j * rows["S_imag"]
        assert np.all(abs(s) <= 1)
        np.testing.assert_allclose(s, (z[case] - 50) / (z[case] + 50))
        assert np.all(rows["abs_delta_S_3_to_3_5_ns"] < 0.00018)
        if case in ("line2", "volume2"):
            spectrum = np.loadtxt(directory / (case[:-1] + ".csv"), delimiter=",", skiprows=1)
            assert np.isfinite(spectrum).all() and np.all(np.diff(spectrum[:, 0]) > 0)
            selected = spectrum[np.isin(spectrum[:, 0], f)]
            np.testing.assert_allclose(selected, np.column_stack((f, z[case].real, z[case].imag, s.real, s.imag)))
    # These are the mesh and inter-model differences quoted in the example.
    assert max(abs(z["line1"] / z["line2"] - 1)) < 0.0145
    assert max(abs(z["volume1"] / z["volume2"] - 1)) < 0.0118
    assert max(abs(z["line2"] / z["volume2"] - 1)) < 0.0034
