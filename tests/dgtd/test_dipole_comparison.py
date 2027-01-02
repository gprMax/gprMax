"""Consistency of the saved DGTD, COMSOL, CST and Yee dipole spectra."""

from pathlib import Path

import numpy as np
import pytest

from examples.dgtd.dipole.plot import load, load_cst

RESULTS = Path(__file__).resolve().parents[2] / "examples/dgtd/dipole/results"


@pytest.mark.unit
def test_cst_dipole_sweep():
    (f, z, s), solved = load_cst(RESULTS / "cst.csv")
    np.testing.assert_allclose(f, np.linspace(2, 3, 1001))
    np.testing.assert_array_equal(f[solved], [2, 2.185, 2.5, 2.601, 2.75, 3])
    centre = solved[2]
    assert z[centre] == pytest.approx(55.019 + 51.998j, abs=0.0005)
    assert 20 * np.log10(abs(s[centre])) == pytest.approx(-7.02, abs=0.005)


@pytest.mark.unit
def test_cst_dipole_mesh_history():
    history = np.genfromtxt(RESULTS / "cst_mesh.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(history["pass"], np.arange(1, 8))
    np.testing.assert_array_equal(history["tetrahedra"][[0, -1]], [527, 4206])
    np.testing.assert_allclose(history["frequency_hz"], 3e9)
    z = history["R_ohm"] + 1j * history["X_ohm"]
    s = history["S_real"] + 1j * history["S_imag"]
    np.testing.assert_allclose(z, 50 * (1 + s) / (1 - s))
    f, sweep, _ = load(RESULTS / "cst.csv")
    assert z[-1] == pytest.approx(sweep[f == 3].item())
    assert z[-1].imag - z[-2].imag == pytest.approx(7.49, abs=0.005)
    assert abs(s[-1] - s[-2]) == pytest.approx(0.0194, abs=0.00005)


@pytest.mark.unit
def test_dipole_feeds_at_comsol_frequencies():
    f, z, s = load(RESULTS / "comsol_1.csv")
    np.testing.assert_array_equal(f, np.linspace(2, 3, 9))
    assert z[4] == pytest.approx(63.693 + 1.303j, abs=0.0005)
    for name, max_dz, max_ds in [
        ("line", 0.0457, 0.02289),
        ("volume", 0.0473, 0.02396),
        ("fdtd", 0.0560, 0.03152),
        ("comsol_0", 0.0092, 0.00551),
    ]:
        other, impedance, reflection = load(RESULTS / f"{name}.csv")
        shared = np.isin(other, f)
        np.testing.assert_array_equal(other[shared], f)
        assert max(abs(impedance[shared] / z - 1)) == pytest.approx(max_dz, abs=5e-5)
        assert max(abs(reflection[shared] - s)) == pytest.approx(max_ds, abs=5e-6)


@pytest.mark.unit
def test_gprmax_dipole_feeds():
    table = np.genfromtxt(RESULTS / "refinement.csv", names=True, dtype=None, encoding="utf-8", delimiter=",")
    cases = {f"{key}{level}" for key in ("line", "volume") for level in range(3)}
    assert set(table["case"]) == cases | {"yee2", "yee4", "yee5", "yee6"}
    z = {}
    reflection = {}
    for case in set(table["case"]):
        rows = table[table["case"] == case]
        f = rows["frequency_hz"]
        np.testing.assert_allclose(f, np.linspace(2e9, 3e9, 41))
        assert len(set(rows["cells"])) == 1 and rows["cells"][0] > 0
        z[case] = rows["R_ohm"] + 1j * rows["X_ohm"]
        s = rows["S_real"] + 1j * rows["S_imag"]
        reflection[case] = s
        assert np.all(abs(s) <= 1)
        np.testing.assert_allclose(s, (z[case] - 50) / (z[case] + 50))
        assert np.all(rows["abs_delta_S_3_to_3_5_ns"] < 0.00018)
        if case in ("line2", "volume2", "yee6"):
            filename = "fdtd.csv" if case == "yee6" else case[:-1] + ".csv"
            spectrum = np.loadtxt(RESULTS / filename, delimiter=",", skiprows=1)
            assert np.isfinite(spectrum).all() and np.all(np.diff(spectrum[:, 0]) > 0)
            selected = spectrum[np.isin(spectrum[:, 0], f)]
            np.testing.assert_allclose(selected, np.column_stack((f, z[case].real, z[case].imag, s.real, s.imag)))
    # These are the mesh and inter-model differences quoted in the example.
    assert max(abs(z["line1"] / z["line2"] - 1)) < 0.0145
    assert max(abs(z["volume1"] / z["volume2"] - 1)) < 0.0118
    assert max(abs(z["line2"] / z["volume2"] - 1)) < 0.0034
    assert max(abs(reflection["line2"] - reflection["volume2"])) == pytest.approx(0.00193, abs=5e-6)
