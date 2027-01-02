"""Streaming frequency-domain surfaces under the FDTD convergence policy."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.convergence_surfaces import sync_surface_dfts
from tests.eigenmode.ports.test_eigenmode_study import _two_aperture_array_scene
from tests.test_plane_wave_study import _rcs_scene
from tests.updates.test_hard_source_timing_solve import BACKENDS, backend_options


def _surface(*, window="rectangular", iterations=None):
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.Discretisation((0.004,) * 3))
    scene.add(g.Domain((0.080,) * 3))
    scene.add(g.TimeWindow(time=4e-9) if iterations is None else g.TimeWindow(iterations=iterations))
    scene.add(g.PMLThickness(4))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
    scene.add(g.HertzianDipole(polarisation="z", p1=(0.040,) * 3, waveform_id="pulse"))
    scene.add(g.NTFFSurface(p1=(0.024,) * 3, p2=(0.056,) * 3, id="surface"))
    scene.add(g.KSIRFrequencyTransform("surface", "kirchhoff", (4e9, 5e9), window=window))
    scene.add(g.NTFFFrequencyTransform("surface", "current", (5e9, 6e9)))
    for name, cls in (("kirchhoff", g.KSIRFarField), ("current", g.NTFFFarField)):
        scene.add(cls(
            theta=(45, 90), phi=(0, 0), transform_id=name, id="cut", outputs=("Etheta", "Ephi"),
        ))
    return scene


def _solve(scene, path, options, *, stop=False):
    if stop:
        scene.add(g.Convergence(dft_tolerance=0.01, consecutive=2))
    g.run(
        scenes=[scene], outputfile=path, hide_progress_bars=True, log_level=40,
        **options,
    )
    return h5py.File(path.with_suffix(".h5"))


def _compare_device_norms(monkeypatch):
    """Check the exact DFT samples used by the device before the collector finalises."""
    from gprMax import convergence_device

    sync = convergence_device.sync_for_check
    previous = {}

    def compare(updates, start, stop):
        collector = updates.ntff_collector.frequency
        surface = updates.grid.convergence.ports
        with monkeypatch.context() as patch:
            patch.setattr(collector, "_download", lambda _: pytest.fail("Downloaded a surface DFT"))
            sync(updates, start, stop)
        reduced = surface.device_norms
        assert reduced
        # The reference alone uses the whole surface on the host.
        sync_surface_dfts(updates)
        surface.device_norms = None
        for (key, current), (norm, old, delta, first) in zip(surface.spectra(stop), reduced, strict=True):
            assert first == (key not in previous)
            prior = previous.get(key, np.zeros_like(current))
            for actual, values in zip((norm, old, delta), (current, prior, current - prior)):
                expected = np.linalg.norm(values.astype(np.complex128), axis=-1)
                np.testing.assert_allclose(actual, expected, rtol=3e-7)
            previous[key] = current
        surface.device_norms = reduced

    monkeypatch.setattr(convergence_device, "sync_for_check", compare)


@pytest.mark.parametrize("backend", BACKENDS)
def test_frequency_surfaces_stop_and_replay_with_completed_sample_count(tmp_path, request, backend, monkeypatch):
    options = backend_options(request, backend, "double" if backend == "cpu" else "single")
    if backend in ("cuda", "metal"):
        _compare_device_norms(monkeypatch)
    with _solve(_surface(), tmp_path / "early", options, stop=True) as early:
        report = early["convergence"]
        count = int(report.attrs["completed_samples"])
        assert report.attrs["reason"] == "converged"
        assert count < report.attrs["requested_samples"]
        np.testing.assert_array_equal(report["frequencies_Hz"][:], [4e9, 5e9, 6e9])
        replay = g.evaluate_saved_surface_dft(early.filename, "kirchhoff", [90], [0])
        with (
            _solve(_surface(iterations=count), tmp_path / "fixed", options) as fixed,
            _solve(_surface(), tmp_path / "full", options) as full,
        ):
            for transform in ("kirchhoff", "current"):
                root = f"ntff/surface/frequency/{transform}"
                path = root + "/far_field/cut/fields/Etheta"
                np.testing.assert_array_equal(early[path][:], fixed[path][:])
                np.testing.assert_allclose(early[path][:], full[path][:], rtol=5e-4, atol=1e-15)
                component = root + "/surface_dft/Ez"
                assert (
                    early[component].attrs["compatibility_signature"]
                    == fixed[component].attrs["compatibility_signature"]
                )
                if transform == "kirchhoff":
                    # Etheta at theta=90, phi=0 points down the z axis.
                    np.testing.assert_allclose(
                        early[path][:, 1], -replay.range_normalized_fields["Ez"][:, 0], rtol=2e-6
                    )


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda", "metal"])
def test_surface_history_allocation_failure_uses_host_from_first_check(
    tmp_path, request, monkeypatch, backend
):
    from gprMax import convergence_cuda, convergence_metal

    options = backend_options(request, backend, "single" if backend == "metal" else "double")
    with _solve(_surface(), tmp_path / "resident", options, stop=True) as resident:
        expected = resident["convergence/relative_dft_change"][:]
        assert resident["convergence"].attrs["reason"] == "converged"

    attempts = []

    def fail(updates, module):
        attempts.append(updates.grid.convergence.start)
        error = MemoryError if backend == "metal" else updates.drv.MemoryError
        raise error("No room for the previous surface spectrum")

    module = convergence_metal if backend == "metal" else convergence_cuda
    monkeypatch.setattr(module, "_SurfaceNorms", fail)
    with _solve(_surface(), tmp_path / "fallback", options, stop=True) as fallback:
        assert attempts == [0]
        assert fallback["convergence"].attrs["reason"] == "converged"
        actual = fallback["convergence/relative_dft_change"][:]
        assert np.isinf(actual[0]) and np.all(np.isfinite(actual[1:]))
        np.testing.assert_allclose(actual, expected, rtol=1e-6 if backend == "metal" else 2e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_plane_wave_surface_uses_only_completed_incident_history(tmp_path, request, backend, monkeypatch):
    options = backend_options(request, backend, "double" if backend == "cpu" else "single")
    if backend in ("cuda", "metal"):
        _compare_device_norms(monkeypatch)

    def scene():
        model, _ = _rcs_scene()
        next(q for q in model.single_use_objects if isinstance(q, g.TimeWindow)).iterations = 1200
        transform = next(q for q in model.output_objects if isinstance(q, g.KSIRFrequencyTransform))
        transform.rcs_incident_floor_db = -40
        return model

    with (
        _solve(scene(), tmp_path / "early", options, stop=True) as early,
        _solve(scene(), tmp_path / "full", options) as full,
    ):
        assert early.attrs["Iterations"] < full.attrs["Iterations"]
        key = "ntff/surface/frequency/spectrum/far_field/pattern/fields/rcs"
        assert np.all(np.isfinite(early[key][:]))
        np.testing.assert_allclose(early[key][:], full[key][:], rtol=1e-4)


def test_layered_transform_alongside_ordinary_frequency_monitors(tmp_path):
    def solve(name, stop):
        scene = _surface()
        scene.add(g.NTFFLayeredBackground(id="air", axis="z", materials=("free_space",)))
        scene.add(g.NTFFLayeredFrequencyTransform(
            surface_id="surface", id="layered", background_id="air", frequencies=(5e9,),
        ))
        pattern = g.NTFFFarField(
            theta=(45, 135), phi=(0, 0), transform_id="layered", id="pattern", outputs=("Etheta",),
        )
        scene.add(pattern)
        with _solve(scene, tmp_path / name, {"cpu_precision": "double"}, stop=stop) as output:
            return output.attrs["Iterations"], pattern.result.fields["Etheta"]

    count, early = solve("early", True)
    requested, full = solve("full", False)
    assert count < requested
    np.testing.assert_allclose(early, full, rtol=5e-4)


@pytest.mark.parametrize("feed", ["resistive", "hard", "modal"])
def test_antenna_power_uses_the_same_window_as_the_fields(tmp_path, feed):
    def run(name, stop):
        if feed == "modal":
            scene, _ = _two_aperture_array_scene()
            next(o for o in scene.single_use_objects if isinstance(o, g.TimeWindow)).time = 4e-9
            scene.add(g.NTFFAntennaPorts("ff", ("port1", "port2")))
        else:
            scene = _surface()
            dipole = next(o for o in scene.grid_objects if isinstance(o, g.HertzianDipole))
            scene.grid_objects.remove(dipole)
            scene.add(g.VoltageSource(
                p1=(0.040,) * 3, polarisation="z", resistance=0 if feed == "hard" else 50,
                waveform_id="pulse", id="feed",
            ))
            scene.add(g.KSIRAntennaPorts("kirchhoff", ("feed",)))
            scene.add(g.NTFFAntennaPorts("current", ("feed",)))
        patterns = [o for o in scene.output_objects if isinstance(o, g.KSIRFarField)]
        for pattern in patterns:
            pattern.outputs = ("gain", "realized_gain", "radiation_efficiency")
        if stop:
            scene.add(g.Convergence(dft_tolerance=0.025, energy_db=-30, consecutive=2))
        with _solve(scene, tmp_path / name, {"cpu_precision": "double"}) as output:
            return output.attrs["Iterations"], [pattern.result.fields for pattern in patterns]

    count, early = run("early", True)
    requested, full = run("full", False)
    assert count < requested
    assert len(early) == len(full) == (1 if feed == "modal" else 2)
    for actual, expected in zip(early, full):
        for name in ("gain", "realized_gain", "radiation_efficiency"):
            assert np.isfinite(expected[name]).any()
            np.testing.assert_allclose(actual[name], expected[name], rtol=2e-3, equal_nan=True)


@pytest.mark.parametrize("window", ["hann", "hann_end"])
def test_reject_tapered_windows_before_stepping(window):
    scene = _surface(window=window)
    scene.add(g.Convergence())
    with pytest.raises(ValueError, match="rectangular"):
        scene.validate()


def test_reject_time_domain_outputs_before_stepping():
    scene = _surface()
    scene.add(g.KSIRTimeRx(position=(0.064, 0.040, 0.040), surface_id="surface", id="point"))
    scene.add(g.Convergence())
    with pytest.raises(ValueError, match="KSIRTimeRx"):
        scene.validate()


def test_device_checkpoint_does_not_finalise_live_spectra():
    acc = SimpleNamespace(inside_dft=np.zeros((2, 3), complex), outside_dft=np.zeros((2, 3), complex))
    monitor = SimpleNamespace(_accumulators={"Hz": acc}, _incident_electric=np.zeros((2, 3), complex))
    field = SimpleNamespace(shape=(2, 3), monitor=monitor, component="Hz")
    incident = [SimpleNamespace(shape=(2, 1)) for _ in "xyz"]
    collector = SimpleNamespace(
        records=[field],
        incident_records=[(monitor, incident)],
        _download=lambda record: [np.full(np.prod(record.shape), value) for value in range(1, 5)],
    )
    sync_surface_dfts(SimpleNamespace(ntff_collector=SimpleNamespace(frequency=collector)))
    np.testing.assert_array_equal(acc.inside_dft, 1 + 2j)
    np.testing.assert_array_equal(acc.outside_dft, 3 + 4j)
    np.testing.assert_array_equal(monitor._incident_electric, 1 + 2j)
