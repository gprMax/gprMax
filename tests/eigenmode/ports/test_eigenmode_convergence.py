"""FDTD modal convergence uses the same coefficients as the exported S parameters."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.eigenmode_convergence import EigenmodeConvergence
from tests.eigenmode.ports.test_eigenmode_ports import _dispersion_monitor
from tests.updates.test_hard_source_timing_solve import BACKENDS, backend_options


def test_live_device_dfts_are_projected_without_finalising(monkeypatch):
    port, grid = _dispersion_monitor(monkeypatch, [8e9, 12e9], [1.0, 1.0], bins=[8e9, 12e9])
    g.config.sim_config.general = {"solver": "cuda"}
    grid.eigenmodesources = []
    grid.virtual_waveguides = []
    port.prepare(grid)
    grid.eigenmodeports.append(port)
    port._next_iteration = 15
    # Device-like buffers exercise the existing per-check download path.
    port.device_arrays = {
        name: SimpleNamespace(get=lambda value=value: np.full(port.electric_dft.shape, value))
        for name, value in (
            ("electric_dft_real", 2.0), ("electric_dft_imag", 3.0),
            ("magnetic_dft_real", 4.0), ("magnetic_dft_imag", 5.0),
        )
    }
    monitor = EigenmodeConvergence(grid, g.Convergence())
    assert monitor.eligible == 0.0
    values = dict(monitor.spectra(15))
    assert port.result is None
    np.testing.assert_array_equal(port.electric_dft, 2 + 3j)
    np.testing.assert_array_equal(port.magnetic_dft, 4 + 5j)
    final = port.finalise(grid)
    np.testing.assert_array_equal(values["port", 1, "a"], final.incident.T[..., None])
    np.testing.assert_array_equal(values["port", 1, "b"], final.outgoing.T[..., None])
    with pytest.raises(RuntimeError, match="sample count"):
        dict(monitor.spectra(16))
    port.device_arrays["magnetic_dft_real"].get = lambda: np.full(port.electric_dft.shape, np.nan)
    with pytest.raises(FloatingPointError, match="Nonfinite eigenmode DFT"):
        dict(monitor.spectra(15))


def test_matched_auxiliary_drive_uses_last_delayed_quadrature():
    envelopes = np.zeros((2, 2, 20))
    envelopes[0, 0, 4] = 1
    # Long interpolation tails cancel in the applied aperture fields.
    envelopes[:, 0, 19] = (0.2, -0.2)
    delayed = envelopes.copy()
    delayed[1, 1, 16] = 0.05
    delayed[1, 1, 18] = 1e-9
    source = SimpleNamespace(
        start=0.0, stop=20.0, normal_axis=0,
        broadband_e_envelopes=envelopes, broadband_h_envelopes=delayed,
        broadband_modal_e_real=np.ones((2, 3, 2)),
        broadband_modal_e_imag=np.zeros((2, 3, 2)),
        broadband_modal_h_real=np.ones((2, 3, 2)),
        broadband_modal_h_imag=np.ones((2, 3, 2)),
    )
    aux = SimpleNamespace(eigenmodesources=[source], iterations=20, dt=1.0)
    grid = SimpleNamespace(
        eigenmodeports=[SimpleNamespace(frequency=np.array([1e9]))],
        eigenmodesources=[],
        virtual_waveguides=[SimpleNamespace(aux_grid=aux)],
    )
    assert EigenmodeConvergence(grid, g.Convergence()).eligible == 16.0


def _waveguide(*, matched=False, receiver=False, continuous=False):
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.Discretisation((0.001, 0.001, 0.001)))
    scene.add(g.Domain((0.060, 0.030, np.inf)))
    scene.add(g.PMLThickness((0, 0, 0, 0, 0, 0) if matched else (8, 0, 0, 8, 0, 0)))
    scene.add(g.TimeWindow(time=8e-9 if not continuous else 1e-9))
    scene.add(g.Box(p1=(0, 0, 0), p2=(0.060, 0.005, np.inf), material_id="pec"))
    scene.add(g.Box(p1=(0, 0.025, 0), p2=(0.060, 0.030, np.inf), material_id="pec"))
    if continuous:
        scene.add(g.EigenmodeBand(id="band", fmin=11e9, fmax=11e9, points=1))
    else:
        scene.add(g.EigenmodeBand(id="band", fmin=9e9, fmax=13e9, points=2))
    ends = (0, 0.060) if matched else (0.012, 0.048)
    for port, direction, x in ((1, "+", ends[0]), (2, "-", ends[1])):
        scene.add(g.EigenmodePort(
            port=port, p1=(x, 0.005, 0), p2=(x, 0.025, np.inf), direction=direction,
            modes=(1,), anchors=(11e9,), matched=matched, plot_fields=False,
        ))
    if continuous:
        scene.add(g.Waveform(wave_type="contsine", amp=1, freq=11e9, id="continuous"))
    scene.add(g.EigenmodeExcitation(
        port=1, mode=1, waveform="continuous" if continuous else "auto", plot_waveform=False,
    ))
    if receiver:
        scene.add(g.Rx(p1=(0.030, 0.015, np.inf), outputs=["Ez"]))
    return scene


@pytest.mark.parametrize(("matched", "receiver", "backend"), [
    (True, True, "cpu"), (False, False, "cpu"),
    *(pytest.param(True, True, device, marks=pytest.mark.gpu) for device in ("cuda", "metal")),
    *(pytest.param(False, False, device, marks=pytest.mark.gpu) for device in ("cuda", "opencl", "metal")),
])
def test_modal_convergence_preserves_scattering_and_clips_receiver(tmp_path, matched, receiver, request, backend):
    options = backend_options(request, backend, "single")

    def solve(name, policy=None):
        scene = _waveguide(matched=matched, receiver=receiver)
        if policy is not None:
            scene.add(policy)
        g.run(scenes=[scene], outputfile=tmp_path / name, hide_progress_bars=True, log_level=40, **options)
        return h5py.File(tmp_path / f"{name}.h5")

    policy = g.Convergence(
        dft_tolerance=0.025, energy_db=-30, interval=1.5e-10, consecutive=2
    )
    with solve("full") as full, solve("early", policy) as early:
        report = early["convergence"]
        assert report.attrs["modal_floor_db"] == -60
        assert report.attrs["reason"] == "converged"
        assert report.attrs["eligible_after_s"] > 0
        count = early.attrs["Iterations"]
        assert count == report.attrs["completed_samples"] < full.attrs["Iterations"]
        np.testing.assert_allclose(report["frequencies_Hz"][:], [9e9, 13e9])
        for port in (1, 2):
            key = f"eigenmode_ports/port{port}/S"
            np.testing.assert_allclose(early[key][:], full[key][:], rtol=0, atol=0.005)
        if receiver:
            np.testing.assert_array_equal(early["rxs/rx1/Ez"][:], full["rxs/rx1/Ez"][:count])


def test_matched_continuous_source_keeps_full_window(tmp_path):
    scene = _waveguide(matched=True, continuous=True)
    scene.add(g.Convergence())
    g.run(scenes=[scene], outputfile=tmp_path / "continuous", hide_progress_bars=True, log_level=40)
    with h5py.File(tmp_path / "continuous.h5") as result:
        report = result["convergence"]
        assert report.attrs["reason"] == "time_window"
        assert report.attrs["eligible_after_s"] > 0.99e-9
        assert report.attrs["completed_samples"] == report.attrs["requested_samples"]


@pytest.mark.integration
@pytest.mark.parametrize(("mode", "reflector"), [
    ("TM", True), ("TE", True), pytest.param("TE", False, id="TE-weak-reflection"),
])
@pytest.mark.parametrize(
    "backend,precision",
    [
        ("cpu", "single"), pytest.param("cuda", "single", marks=pytest.mark.gpu),
        pytest.param("metal", "single", marks=pytest.mark.gpu),
        pytest.param("metal", "double", marks=pytest.mark.gpu),
    ],
)
def test_impedance_guide_convergence_keeps_refined_basis_and_requested_bins(
    tmp_path, mode, reflector, request, backend, precision
):
    from testing.validation.impedance_surface.validate_2d import scene_2d

    options = backend_options(request, backend, precision)
    component = "Ez" if mode == "TM" else "Ey"

    def solve(name, stop):
        scene = scene_2d(
            polarization=mode, resistance="foster", steps=1400, active=True, broadband=True
        )
        port = next(o for o in scene.grid_objects if isinstance(o, g.EigenmodePort))
        scene.grid_objects[:] = [
            obj for obj in scene.grid_objects if not isinstance(obj, (g.EigenmodePort, g.Rx))
        ]
        if reflector:
            # Give the outgoing wave a resolvable amplitude in single precision.
            scene.add(g.Material(er=1.1, mr=1, se=0, sm=0, id="insert"))
            scene.add(g.Box(p1=(0.048, 0.007, 0), p2=(0.050, 0.019, np.inf), material_id="insert"))
        scene.add(g.Rx((0.036, 0.013, np.inf), outputs=[component]))
        scene.add(g.EigenmodePort(
            **port.kwargs, matched={"length_cells": 24, "pml_cells": 8, "source_clearance_cells": 4}
        ))
        if stop:
            scene.add(g.Convergence(
                dft_tolerance=0.025, energy_db=-30, interval=1.2e-10, consecutive=2,
            ))
        g.run(
            scenes=[scene], outputfile=tmp_path / name, hide_progress_bars=True, log_level=40,
            **(options if stop else {"cpu_precision": precision}),
        )
        return h5py.File(tmp_path / f"{name}.h5")

    with solve("reference", False) as full, solve("early", True) as early:
        count = int(early.attrs["Iterations"])
        report = early["convergence"]
        # A uniform guide has |S11| around 1e-5. Rounding of the cancelling
        # modal projections can prevent two consecutive relative DFT passes.
        if not reflector and report.attrs["reason"] == "time_window":
            assert count == full.attrs["Iterations"]
            assert report["consecutive_passes"][-1] < report.attrs["consecutive"]
        else:
            assert 0 < count < full.attrs["Iterations"]
            assert report.attrs["reason"] == "converged"
            assert report["consecutive_passes"][-1] == report.attrs["consecutive"]
        assert any(
            wall.attrs["UsedByCompiledBoundary"] and wall.attrs["FitPoleCount"] == 4
            for wall in early["surface_impedance_models"].values()
        )
        port = early["eigenmode_ports/port1"]
        reference = full["eigenmode_ports/port1"]
        if reflector:
            assert np.min(np.abs(reference["S"][:])) > 0.01
        else:
            assert np.max(np.abs(reference["S"][:])) < 1e-4
        tracking = port["mode_tracking"]
        assert tracking.attrs["Tracking"] == "auto"
        assert tracking.attrs["MidpointRefinementEnabled"]
        residuals = tracking["midpoint_residuals"][:]
        assert residuals.size and np.all(residuals <= tracking["midpoint_tolerances"][:])
        np.testing.assert_array_equal(port.attrs["AnchorFrequencies"], reference.attrs["AnchorFrequencies"])
        np.testing.assert_allclose(port["frequency"][:], np.linspace(20e9, 24e9, 5))
        np.testing.assert_array_equal(early["convergence/frequencies_Hz"][:], port["frequency"][:])
        np.testing.assert_allclose(port["S"][:], reference["S"][:], atol=2e-4)
        expected = full["rxs/rx1/" + component][:count]
        np.testing.assert_allclose(
            early["rxs/rx1/" + component][:], expected, atol=2e-4 * np.max(np.abs(expected))
        )


@pytest.mark.parametrize("backend", BACKENDS[1:])
def test_matched_three_dimensional_device_energy_includes_auxiliary_guides(tmp_path, request, backend):
    from tests.eigenmode.ports.test_matched_port_clearance import _guide

    options = backend_options(request, backend, "single")
    for stem, run_options in (("host", {}), ("device", options)):
        scene = _guide(2, None, 1, exterior=True)
        scene.add(g.Convergence(interval=8e-11))
        g.run(scenes=[scene], outputfile=tmp_path / stem, hide_progress_bars=True, log_level=40, **run_options)
    with h5py.File(tmp_path / "host.h5") as host, h5py.File(tmp_path / "device.h5") as device:
        assert device["convergence"].attrs["reason"] == "time_window"
        expected = host["convergence/field_energy_J"][:]
        assert np.all(expected > 0)
        np.testing.assert_allclose(device["convergence/field_energy_J"][:], expected, rtol=1e-4)
