"""Binary64 Metal injection and staggered projections against Yee CPU traces."""

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.eigenmode.ports.test_matched_sibc_discontinuity import _compare, _solve
from tests.eigenmode.ports.test_virtual_waveguide_integration import (
    _multimode_virtual_waveguide_scene,
)

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.fixture(autouse=True)
def metal_device():
    metal = pytest.importorskip("Metal")
    if metal.MTLCreateSystemDefaultDevice() is None:
        pytest.skip("No Apple Metal device available")


@pytest.mark.parametrize(
    "mode,wall,drive,axis", [("TM", "copper", 1, "x"), ("TE", "foster", 2, "y")]
)
def test_metal64_impedance_guide(tmp_path, mode, wall, drive, axis):
    expected = _solve(tmp_path / "uniform", mode, wall, drive, rear=2, axis=axis)
    actual = _solve(
        tmp_path / "hybrid",
        mode,
        wall,
        drive,
        rear=0,
        axis=axis,
        device={"metal": True, "gpu_precision": "double"},
    )
    _compare(actual, expected)


def test_metal64_complex_drive_and_multimode_dft(tmp_path, monkeypatch):
    from gprMax.updates.metal64 import Metal64

    dispatched = set()
    kernel = Metal64.kernel

    def record(self, name, *args, **kwargs):
        run = kernel(self, name, *args, **kwargs)
        if not name.startswith("modal_"):
            return run

        def dispatch(*arguments):
            dispatched.add(name)
            run(*arguments)

        return dispatch

    monkeypatch.setattr(Metal64, "kernel", record)
    results = []
    for options, path in (
        ({"cpu_precision": "double"}, tmp_path / "host"),
        ({"metal": True, "gpu_precision": "double"}, tmp_path / "hybrid"),
    ):
        scene = _multimode_virtual_waveguide_scene()
        scene.add(g.OMPThreads(1))
        g.run(scenes=[scene], outputfile=path, hide_progress_bars=True, log_level=40, **options)
        with h5py.File(path.with_suffix(".h5")) as output:
            monitor = output["eigenmode_ports/port1"]
            results.append(np.stack([monitor[name][:] for name in ("incident", "outgoing")]))
    assert {"modal_inject64", "modal_project64", "modal_dft64"} <= dispatched
    assert np.all(abs(results[0][0]) > 0)
    np.testing.assert_allclose(
        results[1], results[0], rtol=1e-9, atol=1e-11 * abs(results[0]).max()
    )


def test_metal64_broadband_switch(tmp_path):
    """Reused cases must launch the newly selected drive with its own TF/SF direction."""
    from tests.eigenmode.ports.test_eigenmode_study import _study, _two_port_broadband_scene

    results = []
    for options, path in (
        ({"cpu_precision": "double"}, tmp_path / "host"),
        ({"metal": True, "gpu_precision": "double"}, tmp_path / "hybrid"),
    ):
        scene, excitation = _two_port_broadband_scene()
        scene.add(g.OMPThreads(1))
        study = _study(excitation)
        g.run(
            scenes=[scene],
            study=study,
            outputfile=path,
            hide_progress_bars=True,
            log_level=40,
            **options
        )
        results.append(study.result.s)
    assert np.max(abs(results[0])) > 0.1
    np.testing.assert_allclose(results[1], results[0], atol=1e-10, rtol=1e-10)


@pytest.mark.slow
def test_metal64_broadband_dft_reanchors(tmp_path):
    from tests.fdfd_eigenmode_solver.test_virtual_waveguide_device import (
        _long_broadband_virtual_waveguide_scene,
        _port_results,
    )

    results = []
    for options, path in (
        ({"cpu_precision": "double"}, tmp_path / "host"),
        ({"metal": True, "gpu_precision": "double"}, tmp_path / "hybrid"),
    ):
        scene = _long_broadband_virtual_waveguide_scene()
        scene.add(g.OMPThreads(1))
        g.run(scenes=[scene], outputfile=path, hide_progress_bars=True, log_level=40, **options)
        results.append(_port_results(path))
    peak = np.max(abs(results[0]["incident"]))
    assert peak > 0
    for name in ("incident", "outgoing"):
        np.testing.assert_allclose(
            results[1][name], results[0][name], atol=1e-10 * peak, rtol=1e-10
        )
