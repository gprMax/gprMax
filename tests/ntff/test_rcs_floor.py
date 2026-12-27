"""Illumination cutoffs for streaming FDTD scattering transforms."""

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.ntff.conventions import incident_power_reference
from tests.updates.test_hard_source_timing_solve import BACKENDS, backend_options


@pytest.mark.parametrize("transform", [g.NTFFFrequencyTransform, g.KSIRFrequencyTransform])
@pytest.mark.parametrize("floor", [True, "bad", np.nan, np.inf, -np.inf, 0.01])
def test_invalid_floor_rejected_before_grid_build(transform, floor):
    with pytest.raises(ValueError, match="rcs_incident_floor_db"):
        transform("box", "spectrum", [1e9], rcs_incident_floor_db=floor)


def test_dark_and_vector_incident_references():
    # Orthogonal components contribute power at the same FFT frequency.
    t = np.arange(32) / 32
    samples = np.cos(2 * np.pi * t[:, None]) * [3, 4, 0]
    peak, relative = incident_power_reference(np.array([6.25, 0.0625]), samples, np.ones(32), 1 / 32)
    assert peak == pytest.approx((5 / 2) ** 2)
    np.testing.assert_allclose(relative, [0, -20], atol=1e-12)
    peak, relative = incident_power_reference(np.zeros(1), np.zeros(32), np.ones(32), 1 / 32)
    assert peak == 0
    assert np.isneginf(relative).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_full_band_floor_preserves_legacy_and_rejects_single_weak_bin(tmp_path, request, backend):
    options = backend_options(request, backend, "double" if backend == "cpu" else "single")
    scene = g.Scene()
    for obj in (
        g.Discretisation((0.004,) * 3),
        g.Domain((0.080,) * 3),
        g.TimeWindow(iterations=320),
        g.OMPThreads(1),
        g.PMLThickness(3),
        g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"),
        g.DiscretePlaneWaveAxial(
            p1=(0.028,) * 3, p2=(0.052,) * 3, axis="x", psi=90, waveform_id="pulse"
        ),
        g.Sphere(p1=(0.04,) * 3, r=0.007, material_id="pec"),
        g.NTFFSurface(p1=(0.020,) * 3, p2=(0.060,) * 3, id="box"),
    ):
        scene.add(obj)
    if backend == "cpu":
        # The full-band reference must use just the completed part of the trace.
        scene.add(g.Convergence(dft_tolerance=0.01, energy_tolerance=0.01, interval=7e-11, consecutive=2))
    requests = {}
    for method, transform, far in (
        ("ksir", g.KSIRFrequencyTransform, g.KSIRFarField),
        ("love", g.NTFFFrequencyTransform, g.NTFFFarField),
    ):
        for name, frequencies, floor in (
            ("legacy", [5e9, 15e9], None),
            ("filtered", [5e9, 15e9], -20),
            ("weak", [15e9], -20),
        ):
            key = method + name
            scene.add(transform("box", key, frequencies, save_surface_dft=False, rcs_incident_floor_db=floor))
            requests[key] = far(90, 180, key, id="back", outputs=["rcs", "Etheta"])
            scene.add(requests[key])
    g.run(scenes=[scene], outputfile=tmp_path / "rcs", hide_progress_bars=True, log_level=50, **options)
    with h5py.File(tmp_path / "rcs.h5") as output:
        if backend == "cpu":
            assert output.attrs["Iterations"] < 320
        transforms = output["ntff/box/frequency"]
        for method in ("ksir", "love"):
            legacy = transforms[method + "legacy"]
            filtered = transforms[method + "filtered"]
            weak = transforms[method + "weak"]
            assert "rcs_valid" not in legacy
            assert filtered.attrs["rcs_incident_floor_db"] == -20
            assert filtered.attrs["incident_peak_spectral_power"] > 0
            np.testing.assert_array_equal(filtered["rcs_valid"][:], [True, False])
            np.testing.assert_array_equal(weak["rcs_valid"][:], [False])
            assert weak["incident_relative_power_db"][0] < -40
            assert np.isnan(weak["far_field/back/fields/rcs"][:]).all()
            assert filtered["far_field/back/rcs_valid"].id == filtered["rcs_valid"].id
            result = requests[method + "filtered"].result
            np.testing.assert_array_equal(result.rcs_valid, [True, False])
            np.testing.assert_array_equal(result.fields["rcs"], filtered["far_field/back/fields/rcs"][:])
            original = legacy["far_field/back/fields"]
            assert np.isfinite(original["rcs"][:]).all()
            np.testing.assert_allclose(result.fields["Etheta"], original["Etheta"][:])
            np.testing.assert_allclose(result.fields["rcs"][0], original["rcs"][0])
            assert np.isnan(result.fields["rcs"][1]).all()
