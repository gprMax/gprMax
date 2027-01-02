"""Joint convergence stopping, delayed excitation and physical output lengths."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g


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
    # All three orthogonal drives share the same lossy volume.
    box.add(
        g.VoltageSource(
            gap="load",
            polarisation="z",
            waveform_id="pulse",
            resistance=500,
            spectrum_limit="nyquist",
            start=0.4e-9,
            stop=1.1e-9,
        )
    )
    box.add(
        g.VoltageSource(
            gap="load",
            polarisation="x",
            resistance=0,
            waveform_id="pulse",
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
    box.add(g.NetworkTerminal(gap="load", polarisation="y", network_id="circuit", id="network"))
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
        energy_db=-60,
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
    spec = g.Convergence(dft_tolerance=0.01, frequencies=(1.0,), interval=0.1, consecutive=2)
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


def _network_checkpoints(backend, op, *, active=False):
    """Exercise the actual terminal state and voltage projection with no NetworkPort."""
    from gprMax.dgtd.convergence import ConvergenceMonitor
    from gprMax.dgtd.field_monitors import FieldMonitors
    from gprMax.dgtd.native_ports import NativePorts
    from tests.dgtd.test_dgtd_native_ports import _copy

    dt, steps = 0.025, 10
    state, rhs = backend.zeros(op.size), backend.zeros(op.size)
    objects = [
        g.RationalNetwork(
            "load", conductance=0.1, capacitance=0.25, poles=(-2 + 1j, -2 - 1j),
            residues=(0.4 + 0.1j, 0.4 - 0.1j), allow_active=active,
        ),
        g.NetworkTerminal(network_id="load", id="feed", polarisation="x", gap="gap"),
        g.Rx((1, 0.5, 0.5), outputs=["Ez"]),
    ]
    ports = NativePorts(objects, op, backend, state, rhs, dt, steps, {})
    probes = FieldMonitors(op, backend, state, objects, dt, steps, None)
    policy = g.Convergence(frequencies=(1.0,), interval=dt, consecutive=2)
    monitor = ConvergenceMonitor(
        policy, op, backend, ports, [], SimpleNamespace(monitors={}), probes, dt, steps
    )
    terminal = ports.networks[0]
    assert terminal.output is None
    # Start with a nonzero receiver DFT. Identical spectra and vanishing
    # field energy at later checks would allow a stop at the third check.
    values = np.zeros(op.size)
    values[2::6] = 1
    _copy(state, values)
    probes.sample(state, 0)
    x = np.array([1j, -1j])
    if hasattr(terminal.x, "get"):
        x = x.view(float).astype(terminal.x.dtype)
    _copy(terminal.x, x)
    for i in range(1, 7):
        if i == 2:
            # A conjugate pair at quadrature has zero total terminal current
            # but a finite stored state in each pole.
            values.fill(0)
            _copy(state, values)
            terminal.stage(i * dt, 0.0, 0.0, 0.0)
            current = terminal.current
            if hasattr(current, "get"):
                current = current.get()
            assert current[0] == pytest.approx(0)
        if i == 4:
            # Leave only a weak capacitor voltage. Its contribution to total
            # field energy is below tolerance, but it has yet to decay.
            _copy(terminal.x, x * 1e-6)
            values[0::6] = 1e-6
            _copy(state, values)
        if i == 5:
            values.fill(0)
            _copy(state, values)
        probes.sample(state, i)
        converged = monitor.check(i, state.reshape((op.k, op.n, 6)))
        assert converged == (i == 6)
        assert monitor.streak == max(0, i - 4)
    assert monitor.eligible == pytest.approx(4 * dt)
    np.testing.assert_allclose(monitor.network_peaks[0][1], [1, 1, 2e-6], rtol=1e-5)
    _copy(terminal.x, np.full_like(x, np.nan))
    with pytest.raises(FloatingPointError, match="Nonfinite DGTD network state"):
        monitor.check(7, state.reshape((op.k, op.n, 6)))


@pytest.mark.unit
def test_passive_network_state_without_output():
    from gprMax.dgtd.backends import OpenMP
    from tests.dgtd.test_dgtd_native_ports import _box

    _network_checkpoints(OpenMP(1), _box())
    with pytest.raises(ValueError, match="passive network"):
        _network_checkpoints(OpenMP(1), _box(), active=True)


@pytest.mark.gpu
def test_passive_network_state_cuda(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA
    from tests.dgtd.test_dgtd_native_ports import _box

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        _network_checkpoints(backend, _box())
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
def test_passive_network_state_metal(metal_dgtd_device):
    from gprMax.dgtd.metal import Metal
    from tests.dgtd.test_dgtd_native_ports import _box

    op = _box()
    _network_checkpoints(Metal.standalone(op, metal_dgtd_device), op)


def _modal_drive_end(port, signals, dt, planar):
    from gprMax.dgtd.convergence import _drive_end
    from gprMax.dgtd.standalone2d import _Stopping

    steps = signals.shape[1]
    port.time = dt * np.arange(steps)
    port.lifts = [(None, signal) for signal in signals]
    port.drive_signals = signals
    ports = SimpleNamespace(
        dt=dt, modal=[port], lumped=[], networks=[], frequencies=[1.0], terminals=SimpleNamespace(bound=[])
    )
    if not planar:
        return _drive_end(ports, [], port.time, 1e-4)
    op = SimpleNamespace(spec=SimpleNamespace(time_integrator="rk4"), energy=None)
    probes = SimpleNamespace(dt=dt, receivers=[], snapshots={})
    sources = SimpleNamespace(dt=dt, loads=[])
    waves = SimpleNamespace(waves=[], frequencies=[])
    return _Stopping(g.Convergence(), op, probes, sources, ports, waves, steps).eligible


@pytest.mark.unit
@pytest.mark.parametrize("planar", [False, True])
def test_modal_drive_end_uses_spatial_sum(planar):
    from scipy.sparse import csr_matrix

    from gprMax.dgtd.convergence import launch_envelope
    from gprMax.dgtd.vector_port import _factor_rows

    # A small difference between two nearly equal aperture profiles survives
    # rank selection. The large, opposing tail coefficients should cancel.
    rows = np.array([[1.0, 0.0, 0.0], [1.0, 1e-7, 0.0]])
    _, coeff, factor = _factor_rows([csr_matrix(row) for row in rows])
    pulse = np.zeros((2, 16))
    pulse[0, 1], pulse[1, 6] = 1.0, 0.01
    pulse[:, 12] = (1.0, -1.0)
    signals = coeff.real.T @ pulse
    expected = np.linalg.norm(rows.T @ pulse, axis=0)
    np.testing.assert_allclose(launch_envelope(factor, signals), expected, atol=1e-14)
    port = SimpleNamespace(drives=[object()], drive_factor=factor)
    assert _modal_drive_end(port, signals, 0.01, planar) == pytest.approx(0.06)


@pytest.mark.unit
@pytest.mark.parametrize("planar", [False, True])
def test_modal_drive_end_preserves_weak_late_mode(planar):
    from gprMax.dgtd.modal_drives import ModalDrive, drive_signals

    dt = 0.01
    pulse = np.zeros(16)
    pulse[1] = 1.0
    # Two driven modes contribute to the same independent lift. A global
    # threshold would hide the second pulse, ten samples after the first.
    drives = [
        ModalDrive(1, "pulse", 1.0, 0.0, 0.0, False),
        ModalDrive(2, "pulse", 1e-8, 0.0, 10 * dt, False),
    ]
    frequencies = np.array([1.0, 2.0])
    profiles = np.array([[1.0], [2.0], [1.0], [2.0]])
    signals = np.stack(list(drive_signals(pulse, dt, frequencies, profiles, drives)))
    assert signals[0, 11] == pytest.approx(2e-8, abs=1e-14)
    port = SimpleNamespace(
        drives=drives, drive_factor=np.eye(1), drive_profiles=(pulse, profiles),
        tracking_frequencies=frequencies,
    )
    assert _modal_drive_end(port, signals, dt, planar) == pytest.approx(0.11)


def _planar_monitor(*, amp=0.0):
    from gprMax.dgtd.standalone2d import _Stopping

    ns = SimpleNamespace
    dt = 1e-11
    load = (None, None, None, ns(amp=amp), 1e-9, 8e-9, None, None)
    return _Stopping(
        g.Convergence(dft_tolerance=0.01, frequencies=(1e9,), consecutive=2),
        ns(energy=float, spec=ns(time_integrator="rk4"), components=("Ez", "Hx", "Hy")),
        ns(dt=dt, receivers=[(None, None, ["Ez"]), (None, None, ["Hx"])],
           snapshots=[], study_receivers={1: ("off", False)}, projection=None,
           read=lambda start, stop: np.zeros((stop - start, 6))),
        ns(dt=dt, loads=[load]),
        ns(frequencies=[], terminals=ns(bound=[]), modal=[], spectra=lambda _: []),
        ns(frequencies=[], waves=[], spectra=lambda _: []),
        1001,
    )


@pytest.mark.parametrize("channel", [(0, 1), (1, 0), (1, 1)])
def test_planar_modal_changes_are_independent_per_mode_and_direction(channel):
    monitor = _planar_monitor()
    samples = np.zeros((1, 2, 2), complex)
    samples[0, 0, 0] = 1.0
    samples[0, *channel] = 1e-4
    monitor.ports.spectra = lambda _: [samples.copy()]
    assert not monitor.check(1, 1.0)
    samples[0, *channel] *= 2
    assert not monitor.check(2, 0.0)
    assert monitor.history[-1][3] == pytest.approx(0.5)
    samples[0, *channel] *= 1j
    assert not monitor.check(3, 0.0)
    assert monitor.history[-1][3] == pytest.approx(np.sqrt(2))


def test_planar_convergence_filters_inactive_gates_recordings_and_stored_states():
    monitor = _planar_monitor()
    assert monitor.eligible == 0
    assert _planar_monitor(amp=1e-12).eligible >= 8e-9
    np.testing.assert_array_equal(monitor.receiver_mask, [True, False, False, False, False, False])
    wall, pole = np.ones(2), np.ones(4)
    monitor.bind_histories([wall, pole])
    monitor.ports.spectra = lambda _: [np.ones((1, 2, 1))]
    assert not monitor.check(1, 1.0)
    wall[:] = 0
    assert not monitor.check(2, 0.0)
    assert not monitor.check(3, 0.0)
    pole[:] = 0
    assert not monitor.check(4, 0.0)
    assert monitor.check(5, 0.0)


def test_planar_hard_terminal_uses_completed_voltage_and_current_samples():
    monitor = _planar_monitor()
    voltage = np.array([1.0, 2.0, np.nan])
    current = np.array([0.1, 0.3, np.nan])
    monitor.ports.terminals.bound = [SimpleNamespace(
        R=0,
        projection=SimpleNamespace(history=None, read=lambda a, b: [voltage[a:b]]),
        constraint_current=lambda a, b: current[a:b],
    )]
    value = dict(monitor.spectra(2))[("terminal", 0)]
    phase = np.exp(-2j * np.pi * monitor.frequencies[:, None] * monitor.dt * np.arange(2))
    expected = monitor.dt * (phase @ np.column_stack((voltage[:2], current[:2])))
    np.testing.assert_allclose(value[..., 0], expected, atol=1e-25)


def test_wall_guard_ignores_rk_input_but_tracks_every_pole():
    monitor = _planar_monitor()
    monitor.ports.spectra = lambda _: [np.ones((1, 2, 1))]
    # Two nodes with two poles each, then a single node with one pole.
    op = SimpleNamespace(wall=np.array([[1, 1, 18], [0, 0, 0], [1, 2, 0]]), history_size=24)
    wall = np.ones(op.history_size)
    monitor.bind_histories([], wall=wall, op=op)
    np.testing.assert_array_equal(np.flatnonzero(~monitor.wall_mask), [0, 1, 2, 9, 10, 11, 18, 19, 20])
    assert not monitor.check(1, 1.0)
    wall[monitor.wall_mask] = 0
    wall[-1] = 1
    assert not monitor.check(2, 0.0)
    assert not monitor.check(3, 0.0)
    wall[-1] = 0
    assert not monitor.check(4, 0.0)
    assert monitor.check(5, 0.0)
