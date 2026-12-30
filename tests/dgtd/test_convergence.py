"""Joint convergence stopping, delayed excitation and physical output lengths."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g


def test_modal_drive_gate_uses_the_combined_launch_sheet():
    from scipy.sparse import csr_matrix

    from gprMax.dgtd.convergence import _drive_end, _modal_envelope

    # Both time series have long tails. The tails cancel to below tolerance
    # on the aperture, including across the streaming chunk boundary.
    t = np.arange(16500)
    a = np.ones(len(t))
    b = -a.copy()
    b[1] = 0
    basis = [csr_matrix([[1, 0, 0]]), csr_matrix([[1, 0, 1e-7]])]
    port = SimpleNamespace(
        lifts=[(None, a), (None, b)], lift_basis=basis, time=t, drives=[object()]
    )
    ports = SimpleNamespace(modal=[port], lumped=[], networks=[])
    np.testing.assert_allclose(_modal_envelope(port), np.hypot(a + b, 1e-7 * b))
    assert _drive_end(ports, [], t, 1e-4) == 1
    b[-2] += 0.1
    assert _drive_end(ports, [], t, 1e-4) == t[-2]
    port.drives.append(object())
    assert _drive_end(ports, [], t, 1e-4) == t[-1]


def pulse_case(path, convergence, gpu=None, method="rk4", *, metal=None):
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.TimeWindow(time=2e-9))
    box = g.DGTDDomain((0,) * 3, (0.020,) * 3)
    box.add(g.Material(er=1, mr=1, se=0.5, sm=70000, id="load"))
    box.add(g.Box(p1=box.p1, p2=box.p2, material_id="load"))
    box.add(g.DGTDMesh("coarse", max_frequency=1e9, min_size=0.006, max_size=0.008))
    box.add(g.DGTDSolver(field_order=1, time_integrator=method, convergence=convergence))
    box.add(g.Waveform(wave_type="ricker", amp=1, freq=4e9, id="pulse"))
    point = (0.009, 0.009, 0.008)
    box.add(
        g.VoltageSource(
            p1=point,
            polarisation="z",
            waveform_id="pulse",
            resistance=500,
            start=0.4e-9,
            stop=1.1e-9,
        )
    )
    box.add(
        g.VoltageSource(
            point,
            "x",
            0,
            "pulse",
            id="hard",
            start=0.3e-9,
            stop=1e-9,
        )
    )
    box.add(
        g.RationalNetwork(
            "circuit",
            conductance=0.01,
            capacitance=1e-14,
            poles=(-3e10,),
            residues=(2e7,),
        )
    )
    box.add(g.NetworkTerminal(point, "y", "circuit", "network"))
    box.add(g.NetworkExcitation("network", "pulse", start=0.45e-9, stop=1.15e-9))
    box.add(g.NetworkPort("network", spectrum_limit="nyquist"))
    box.add(g.Rx(p1=point, outputs=("Ez",)))
    scene.add(box)
    g.run(
        scenes=[scene],
        outputfile=path,
        gpu=None if gpu is None else [gpu],
        hide_progress_bars=True,
        cpu_precision="double",
        gpu_precision="single" if metal else "double",
        metal=metal,
        log_level=40,
    )
    return path.with_suffix(".h5")


def policy():
    return g.Convergence(
        frequencies=(3e9, 4e9),
        interval=0.08e-9,
        consecutive=2,
        dft_tolerance=1e-3,
        energy_tolerance=1e-6,
    )


def verify_stopped(h):
    info = h["dgtd/convergence"]
    n = h.attrs["Iterations"]
    assert info.attrs["reason"] == "converged"
    assert n == info.attrs["completed_samples"] < info.attrs["requested_samples"]
    assert (n - 1) * h.attrs["dt"] > 1.15e-9
    assert np.all(info["relative_energy"][-2:] <= policy().energy_tolerance)
    assert np.all(info["relative_dft_change"][-2:] <= policy().dft_tolerance)
    assert h["rxs/rx1/Ez"].shape == h["ports/port1/time"].shape == (n,)
    assert h["ports/port1/S11"].shape == (n // 2 + 1,)
    for key in ("ports/hard/Itotal", "ports/network/Inetwork"):
        trace = h[key][:]
        assert trace.shape == (n,) and np.isfinite(trace).all() and np.any(trace)
    assert h["ports/network/S11"].shape == (n // 2 + 1,)


def test_both_criteria_and_complex_phase_must_hold_for_successive_checks():
    from gprMax.dgtd.convergence import ConvergenceMonitor

    # One reference tetrahedron with constant field and a single measured DFT.
    op = SimpleNamespace(
        ref=SimpleNamespace(mass=np.ones((1, 1)) / 6),
        k=1,
        xyz=np.eye(4, 3)[None, :, :],
        bulk=SimpleNamespace(inverse_mass=lambda elements: np.ones((1, 6))),
    )
    ports = SimpleNamespace(modal=[], lumped=[], hard=[], networks=[])
    probes = SimpleNamespace(projection=object(), snapshots={})
    spec = g.Convergence(frequencies=(1.0,), interval=0.1, consecutive=2)
    monitor = ConvergenceMonitor(
        spec, op, None, ports, [], SimpleNamespace(monitors={}), probes, 0.1, 30
    )
    field = np.ones((1, 1, 6))
    spectrum = np.ones((1, 1, 1), complex)
    monitor.spectra = lambda _: [(0, spectrum.copy())]
    assert not monitor.check(1, field)
    # Constant spectrum, substantial residual field.
    assert not monitor.check(2, field)
    assert monitor.streak == 0
    field *= 1e-4
    assert not monitor.check(3, field)
    assert monitor.streak == 1
    spectrum *= 1j
    assert not monitor.check(4, field)
    assert monitor.streak == 0
    assert not monitor.check(5, field)
    assert monitor.check(6, field)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("method", ("rk4", "ab3", "lts-ab3"))
def test_stopped_and_full_records(tmp_path, method):
    with h5py.File(pulse_case(tmp_path / "stop", policy(), method=method)) as stopped, h5py.File(
        pulse_case(tmp_path / "full", None, method=method)
    ) as full:
        verify_stopped(stopped)
        trace = stopped["rxs/rx1/Ez"][:]
        reference = full["rxs/rx1/Ez"][:]
        np.testing.assert_allclose(trace, reference[: len(trace)])
        for key in ("ports/hard/Itotal", "ports/network/Inetwork"):
            np.testing.assert_allclose(stopped[key][:], full[key][: len(trace)])
        for f in policy().frequencies:
            phase = np.exp(-2j * np.pi * f * np.arange(len(reference)) * full.attrs["dt"])
            np.testing.assert_allclose(phase[: len(trace)] @ trace, phase @ reference, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("method", ("rk4", "ab3", "lts-ab3"))
def test_stopped_cuda_record(tmp_path, gpu_device, method):
    with h5py.File(
        pulse_case(tmp_path / "cuda", policy(), gpu_device, method)
    ) as stopped, h5py.File(pulse_case(tmp_path / "cpu", policy(), method=method)) as reference:
        verify_stopped(stopped)
        assert stopped.attrs["Iterations"] == reference.attrs["Iterations"]
        for name in ("field_energy_J", "relative_dft_change"):
            actual = stopped[f"dgtd/convergence/{name}"][:]
            expected = reference[f"dgtd/convergence/{name}"][:]
            np.testing.assert_allclose(
                actual, expected, rtol=1e-7, atol=1e-12 * max(expected[np.isfinite(expected)])
            )

@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.usefixtures("metal_dgtd_device")
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_stopped_metal_record(tmp_path, method):
    """The device energy reduction must stop at the same sample as the CPU."""
    cpu = pulse_case(tmp_path / "cpu", policy(), method=method)
    gpu = pulse_case(tmp_path / "metal", policy(), method=method, metal=True)
    with h5py.File(cpu) as reference, h5py.File(gpu) as stopped:
        verify_stopped(stopped)
        assert stopped.attrs["Iterations"] == reference.attrs["Iterations"]
        energy = "dgtd/convergence/field_energy_J"
        expected = reference[energy][:]
        np.testing.assert_allclose(stopped[energy][:], expected, rtol=2e-4, atol=expected.max()*1e-9)
