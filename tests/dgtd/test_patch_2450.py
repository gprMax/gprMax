"""Contracts for the separate 2.45 GHz material and mesh comparison."""

from importlib.util import find_spec
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0

import gprMax as g
from examples.dgtd.patch_2450.report import compare_s11, convergence, spectrum
from examples.dgtd.patch_2450.run import FREQUENCIES, PATTERNS, SWEEP, build_scene


def test_material_pair_and_exact_power_bins():
    def commands(case):
        model = build_scene(case, passes=1)
        assert model.domain_settings == [g.Convergence(energy_tolerance=1e-4, dft_tolerance=1e-3, consecutive=3)]
        assert model.dgtd_domain.solver.mesh_refinement.max_passes == 1
        return {type(obj): obj.kwargs for obj in model.dgtd_domain.children}

    pec, copper = commands("pec"), commands("copper")
    for command in (g.EigenmodePort, g.EigenmodeBand, g.EigenmodeExcitation, g.NTFFSurface, g.DGTDVolumeDFT):
        assert pec[command] == copper[command]
    assert pec[g.Material]["se"] == 0
    assert g.SurfaceImpedance not in pec
    assert copper[g.SurfaceImpedance]["conductivity"] == 58e6
    board = copper[g.Material]
    assert board["se"] / (2 * np.pi * 2.45e9 * epsilon_0 * board["er"]) == pytest.approx(0.02)
    band = pec[g.EigenmodeBand]
    np.testing.assert_array_equal(np.linspace(band["fmin"], band["fmax"], band["points"]), SWEEP)
    assert len(SWEEP) == 51
    assert len(FREQUENCIES) == 53
    assert tuple(band["frequencies"]) == (2.205e9, 2.695e9)
    np.testing.assert_array_equal(FREQUENCIES[[17, 26, 35]], PATTERNS)
    assert pec[g.NTFFFrequencyTransform]["frequencies"] == PATTERNS
    assert pec[g.DGTDVolumeDFT]["frequencies"] == (2.45e9,)


@pytest.mark.parametrize("case, minimum_db", [("pec", -24.35), ("copper", -20.22)])
def test_verified_patch_data(case, minimum_db):
    root = Path(__file__).resolve().parents[2] / "examples" / "dgtd" / "patch_2450" / "results"

    def read(quantity):
        return np.genfromtxt(
            root / f"{case}_{quantity}.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
        )

    ports, power, cuts = read("s11"), read("power"), read("patterns")
    np.testing.assert_array_equal(ports["frequency_Hz"], FREQUENCIES)
    assert np.all(ports["coefficient_valid"] & ports["power_valid"])
    sweep = ports[ports["uniform"]]
    np.testing.assert_array_equal(sweep["frequency_Hz"], SWEEP)
    reflection = np.hypot(sweep["S11_50ohm_real"], sweep["S11_50ohm_imag"])
    assert sweep["frequency_Hz"][reflection.argmin()] == 2.4794e9
    assert 20 * np.log10(reflection.min()) == pytest.approx(minimum_db, abs=0.005)
    np.testing.assert_array_equal(power["frequency_Hz"], PATTERNS)
    assert np.all(power["gain_valid"] & power["realized_gain_valid"])
    native = ports[np.isin(ports["frequency_Hz"], PATTERNS)]
    s11 = native["S11_real"] + 1j * native["S11_imag"]
    np.testing.assert_allclose(power["accepted"] / power["incident"], 1 - abs(s11) ** 2)
    np.testing.assert_allclose(power["radiated"] / power["accepted"], power["radiation_efficiency"])
    for frequency in PATTERNS:
        pattern = cuts[cuts["frequency_Hz"] == frequency]
        assert len(pattern) == 2 * 37
        assert pattern["normalized_E"].max() == pytest.approx(1)


def test_common_valid_complex_sweep_skips_extra_bins(tmp_path):
    with h5py.File(tmp_path / "port.h5", "w") as port:
        port["frequency"] = FREQUENCIES
        port["line_impedance"] = np.full((1, 53), 50.0)
        s = np.full((1, 53), 0.5j)
        s[0, [17, 35]] = 0
        s[0, 26] = 0.2
        port["S"] = s
        for name, index in [("coefficient_valid_S", 4), ("power_wave_valid_S", 5)]:
            port[name] = np.ones((1, 53), dtype=bool)
            port[name][0, index] = False
        port.create_group("mode_tracking").attrs.update(NativeSolveCount=53, VerificationSolveCount=53)
        port["mode_tracking/adaptive_frequencies"] = []
        a, raw, info = spectrum(port, tmp_path / "s11.csv")
    assert info["valid_bins"] == 51
    np.testing.assert_allclose(raw, [0, 0.2, 0])
    b = a.copy()
    b[0] *= -1
    b[1] = np.nan
    b[24] = 0.1
    comparison = compare_s11(a, b)
    assert comparison["common_bins"] == 48
    assert comparison["max_complex_change"] == pytest.approx(1)
    assert comparison["minimum_shift_Hz"] == -29.4e6
    with pytest.raises(ValueError, match="No common valid"):
        compare_s11(a, np.full_like(b, np.nan))


def test_only_three_post_drive_passes_count(tmp_path):
    with h5py.File(tmp_path / "stop.h5", "w") as h:
        h.attrs.update(reason="converged", completed_samples=5, requested_samples=6, eligible_after_s=1.0)
        h["time_s"] = [1, 2, 3, 4]
        h["relative_energy"] = [1, 1e-4, 1e-4, 1e-5]
        h["relative_dft_change"] = [np.inf, 1e-3, 1e-3, 1e-3]
        h["consecutive_passes"] = [0, 1, 2, 3]
        assert convergence(h)["time_converged"]
        h.attrs["eligible_after_s"] = 1.5
        assert not convergence(h)["time_converged"]
        h.attrs.update(reason="time_window", eligible_after_s=1.0)
        assert not convergence(h)["time_converged"]


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("case,order,full", [("pec", 1, False), ("copper", 1, False), ("pec", 2, True)])
def test_matched_coax_tem_mode(tmp_path, case, order, full):
    scene = build_scene(case, order=order, geometry_only=True, verify_feed=full)
    g.run(scenes=[scene], outputfile=tmp_path / case, geometry_only=True, hide_progress_bars=True)
    with h5py.File(tmp_path / f"{case}_feed.modes.h5") as f:
        p = f["ports/1"]
        # The sampled source requires two guards outside the measured band.
        frequencies = p["frequencies"][:]
        assert p["mode_tracking"].attrs["DriveSpectrumChecked"]
        assert frequencies[0] < FREQUENCIES[0] and frequencies[-1] > FREQUENCIES[-1]
        np.testing.assert_array_equal(frequencies[1:-1], FREQUENCIES)
        np.testing.assert_array_equal(p["mode_tracking/launch_frequencies"], frequencies)
        assert p["power_wave_valid"][:].all()
        if full:
            assert p["verification/mesh_passed"][:].all()
            assert np.min(p["verification/mesh_overlap"][:]) >= 0.999
        np.testing.assert_allclose(p["neff"][:], 1, atol=1e-8, rtol=0)
