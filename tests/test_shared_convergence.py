"""The public convergence policy has the same stopping contract on both domains."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

from tests.dgtd.gmsh_support import require_gmsh

import gprMax as g
from gprMax.scene_settings import SceneSettingsWarning
from tests.updates.test_hard_source_timing_solve import BACKENDS, backend_options


@pytest.mark.parametrize("invalid", [0, 1, -np.inf, np.inf, np.nan, -1e5])
def test_energy_threshold_requires_a_finite_negative_db_level(invalid):
    with pytest.raises(ValueError, match="energy_db"):
        g.Convergence(energy_db=invalid)


def test_custom_convergence_thresholds():
    policy = g.Convergence(dft_tolerance=5e-3, energy_db=-40)
    assert policy.dft_tolerance == 5e-3
    assert policy.energy_tolerance == pytest.approx(1e-4)


def _scene(mode, policy=None, *, domain=g.Domain, delayed=False):
    z = 0.020 if mode == "3D" else np.inf
    extent = (0.020, 0.020, z)
    scene = g.Scene()
    scene.add(domain(p1=extent))
    scene.add(g.OMPThreads(1))
    scene.add(g.DomainMode(mode))
    scene.add(g.Discretisation((0.002,) * 3))
    scene.add(g.PMLThickness(0))
    scene.add(g.TimeWindow(time=2e-9))
    scene.add(g.Material(id="loss", er=1, mr=1, se=0.5, sm=70000))
    scene.add(g.Box(p1=(0, 0, 0), p2=extent, material_id="loss"))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=4e9, id="w"))
    source = g.MagneticDipole if mode == "TE" else g.HertzianDipole
    scene.add(source((0.008, 0.010, z / 2), "z", "w"))
    if delayed:
        scene.add(source((0.012, 0.014, z / 2), "z", "w", start=1.25e-9, stop=1.95e-9))
    scene.add(g.Rx((0.012, 0.010, z / 2), outputs=["Hz" if mode == "TE" else "Ez"]))
    if policy:
        scene.add(policy)
    return scene


def _solve(scene, stem, **kwargs):
    with pytest.warns(SceneSettingsWarning):
        g.run(scenes=[scene], outputfile=stem, hide_progress_bars=True, log_level=40, **kwargs)
    return h5py.File(stem.with_suffix(".h5"))


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["TM", "TE", "3D"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_stopped_receiver_matches_long_reference(tmp_path, mode, backend, request):
    options = backend_options(request, backend, "single")
    policy = g.Convergence(dft_tolerance=0.01, frequencies=(3e9, 4e9), interval=8e-11, consecutive=2)
    with _solve(_scene(mode), tmp_path / "full", **options) as full, _solve(
        _scene(mode, policy), tmp_path / "early", **options
    ) as early:
        report = early["convergence"]
        n = int(early.attrs["Iterations"])
        assert report.attrs["reason"] == "converged"
        assert n == report.attrs["completed_samples"] < report.attrs["requested_samples"] == full.attrs["Iterations"]
        assert report["time_s"][-1] == pytest.approx(n * early.attrs["dt"])
        assert np.all(report["relative_energy"][-2:] <= policy.energy_tolerance)
        assert np.all(report["relative_dft_change"][-2:] <= policy.dft_tolerance)
        np.testing.assert_array_equal(report["consecutive_passes"][-2:], [1, 2])
        energy = "field_energy_J" if mode == "3D" else "field_energy_J_per_m"
        assert report[energy][:].max() > 0
        component = "Hz" if mode == "TE" else "Ez"
        reference, stopped = (h[f"rxs/rx1/{component}"][:] for h in (full, early))
        assert stopped.size == n
        np.testing.assert_array_equal(stopped, reference[:n])
        phase = np.exp(-2j * np.pi * np.outer(policy.frequencies, np.arange(reference.size) * full.attrs["dt"]))
        expected = phase @ reference
        assert np.all(np.abs(expected) > 0)
        error = np.max(np.abs((phase[:, :n] @ stopped - expected) / expected))
        print(f"{mode} {backend} samples {n}/{reference.size}, max relative spectrum error {error:.3g}")
        assert error < policy.dft_tolerance


@pytest.mark.integration
@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
def test_domain_switch_infers_same_frequencies(tmp_path, domain):
    if domain is g.DGTDDomain and find_spec("gmsh") is None:
        pytest.skip("requires Gmsh")
    policy = g.Convergence(dft_tolerance=0.01, interval=1e-10, consecutive=2)
    scene = _scene("TM", policy, domain=domain)
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="unused"))
    preview = scene.validate(strict=True)
    assert preview.defaults["Convergence.frequencies"] == "(4000000000.0,) Hz"
    assert not policy.frequencies
    with _solve(scene, tmp_path / "shared", strict=True) as result:
        group = result["dgtd/convergence" if domain is g.DGTDDomain else "convergence"]
        assert group.attrs["dft_tolerance"] == 1e-2
        assert group.attrs["energy_db"] == -30
        assert group.attrs["energy_tolerance"] == 1e-3
        np.testing.assert_array_equal(group["frequencies_Hz"][:], [4e9])
        assert group.attrs["completed_samples"] == result.attrs["Iterations"]
        assert group.attrs["reason"] == "converged"
        # The DFT must change while the pulse is in flight. A shared mutable
        # spectrum between checkpoints would falsely report zero change.
        deltas = group["relative_dft_change"][1:]
        assert np.any(deltas > policy.dft_tolerance)
        assert np.all(deltas[-2:] <= policy.dft_tolerance)
    assert not policy.frequencies


def test_delayed_injection_prevents_early_stop(tmp_path):
    policy = g.Convergence(interval=7e-11, consecutive=2)
    with _solve(_scene("TM", policy, delayed=True), tmp_path / "delayed") as result:
        report = result["convergence"]
        assert report.attrs["eligible_after_s"] > 1.25e-9
        assert report["time_s"][-1] > report.attrs["eligible_after_s"]
        assert report["consecutive_passes"][:][report["time_s"][:] < 1.25e-9].max() == 0


def test_explicit_spectrum_needs_a_receiver():
    scene = _scene("TM", g.Convergence(dft_tolerance=0.01, frequencies=(4e9,)))
    scene.grid_objects = [o for o in scene.grid_objects if not isinstance(o, g.Rx)]
    with pytest.raises(ValueError, match="requires a receiver"):
        scene.validate()


def test_incompatible_convergence_inputs_are_rejected_before_running():
    with pytest.raises(ValueError, match="Nyquist"):
        _scene("TM", g.Convergence(frequencies=(2e12,))).validate()
    scene = _scene("3D", g.Convergence())
    scene.add(g.RationalNetwork("active", allow_active=True))
    scene.add(g.NetworkTerminal((0.008,) * 3, "z", "active", "terminal"))
    with pytest.raises(ValueError, match="passive network"):
        scene.validate()


@pytest.mark.integration
@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
def test_energy_only_default_needs_no_spectral_output(tmp_path, domain, monkeypatch):
    from gprMax.convergence import TransientMonitor

    if domain is g.DGTDDomain:
        require_gmsh()
    policy = g.Convergence()
    assert policy.dft_tolerance is None
    assert policy.energy_db == -30
    scene = _scene("TM", policy, domain=domain)
    scene.grid_objects = [o for o in scene.grid_objects if not isinstance(o, g.Rx)]
    monkeypatch.setattr(TransientMonitor, "_spectral_change", lambda *args: pytest.fail("unexpected DFT"))
    with _solve(scene, tmp_path / "energy") as result:
        group = result["dgtd/convergence" if domain is g.DGTDDomain else "convergence"]
        assert group.attrs["reason"] == "converged"
        assert "dft_tolerance" not in group.attrs
        assert "relative_dft_change" not in group
        assert group["consecutive_passes"][-1] == 3
        assert np.all(group["relative_energy"][-3:] <= 1e-3)


def test_modal_floor_is_local_to_frequency_and_does_not_hide_trace_changes():
    from gprMax.convergence import TransientMonitor

    monitor = TransientMonitor()
    monitor.previous = {}
    monitor.modal_reference = (("port", 2, "a"), 1)
    source = np.array([[0, 1], [0, 0.01]], dtype=complex)
    dark = np.zeros((2, 1), dtype=complex)
    trace = np.full_like(dark, 1e-8)
    monitor.spectra = lambda i: [
        (("port", 1, "b"), dark.copy()[..., None]),
        (("port", 2, "a"), source.copy()[..., None]),
        (("trace", 0), trace.copy()[..., None]),
    ]
    assert monitor._spectral_change(0) == np.inf
    dark[:, 0] = [1e-6, 2e-8]
    assert monitor._spectral_change(1) == pytest.approx(0.002)
    dark[1, 0] += 2e-7j
    assert monitor._spectral_change(2) == pytest.approx(0.02)
    trace *= 2
    assert monitor._spectral_change(3) == pytest.approx(0.5)
    monitor.modal_reference = None
    dark *= 2
    assert monitor._spectral_change(4) == pytest.approx(0.5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_energy_stop_preserves_receiver_samples(tmp_path, request, backend):
    options = backend_options(request, backend, "single")
    policy = g.Convergence(interval=8e-11)
    with _solve(_scene("TM"), tmp_path / "full", **options) as full, _solve(
        _scene("TM", policy), tmp_path / "early", **options
    ) as early:
        group = early["convergence"]
        assert group.attrs["reason"] == "converged"
        n = int(early.attrs["Iterations"])
        assert 0 < n < full.attrs["Iterations"]
        np.testing.assert_array_equal(early["rxs/rx1/Ez"][:], full["rxs/rx1/Ez"][:n])
