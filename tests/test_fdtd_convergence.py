"""Numerical invariants of the FDTD transient convergence monitor."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import gprMax as g
from gprMax.fdtd_convergence import FDTDConvergenceMonitor
from gprMax.mode2d import mode2d_geometry
from tests.updates.test_hard_source_timing_solve import BACKENDS, backend_options


def _grid(mode="3D"):
    size = np.array([3, 4, 5])
    plane = mode2d_geometry(mode)
    if plane:
        size[plane.invariant_axis] = plane.live_index + 1
    components = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    return SimpleNamespace(
        size=size, dl=np.array([0.2, 0.3, 0.4]), dt=0.125,
        materials=[SimpleNamespace(numID=0, er=2.0, mr=1.5)],
        ID=np.zeros((6, *size + 1), dtype=np.uint32),
        IDlookup={name: i for i, name in enumerate(components)},
        rxs=[SimpleNamespace(outputs={"Ez": np.zeros(24)})],
        hertziandipoles=[], magneticdipoles=[], voltagesources=[],
        waveforms=[], snapshots=[],
        **{name: np.zeros(size + 1, dtype=np.float32) for name in components},
    )


def _monitor(grid, mode="3D", **options):
    policy = dict(dft_tolerance=0.01, frequencies=(1.0,), interval=grid.dt, consecutive=2)
    policy.update(options)
    return FDTDConvergenceMonitor(g.Convergence(**policy), grid, mode, 24)


@pytest.mark.parametrize("mode", ["3D", *(f"2D {p}{a}" for p in ("TE", "TM") for a in "xyz")])
def test_uniform_energy_integrates_exact_volume_and_active_components(mode, tmp_path):
    grid = _grid(mode)
    plane = mode2d_geometry(mode)
    lengths = grid.size * grid.dl
    if plane:
        lengths[plane.invariant_axis] = 1
        for name in grid.IDlookup:
            field = getattr(grid, name)
            field.fill(np.nan)
            if name in (*plane.active_electric, *plane.active_magnetic):
                np.moveaxis(field, plane.invariant_axis, 0)[plane.live_index] = 1
        ne, nh = len(plane.active_electric), len(plane.active_magnetic)
    else:
        for name in grid.IDlookup:
            getattr(grid, name).fill(1)
        ne = nh = 3
    expected = 0.5 * np.prod(lengths) * (ne * 2 * epsilon_0 + nh * 1.5 * mu_0)
    monitor = _monitor(grid, mode)
    assert not monitor.check(1)
    np.testing.assert_allclose(monitor.history[0][1], expected, rtol=1e-13)
    with h5py.File(tmp_path / "energy.h5", "w") as file:
        group = file.create_group("convergence")
        monitor.write(group, 24, 1, monitor.converged)
        np.testing.assert_allclose(group["field_energy_J_per_m" if plane else "field_energy_J"], [expected])
        assert group.attrs["reason"] == "time_window"
        assert group.attrs["completed_samples"] == 1


def test_heterogeneous_yee_weights_and_auxiliary_energy(monkeypatch):
    monkeypatch.setattr("gprMax.fdtd_convergence._BLOCK_ELEMENTS", 4)
    grid = _grid()
    grid.materials.append(SimpleNamespace(numID=1, er=4, mr=3))
    grid.ID[0, 0, 0, 0] = 1
    grid.ID[4, 1, -1, 1] = 1
    grid.Ex[0, 0, 0] = 5  # At a corner in both transverse directions.
    grid.Ex[-1, 1, 1] = np.nan  # Padding beyond the last electric edge.
    grid.Hy[1, -1, 1] = 2  # At an outer face in y.
    aux = _grid()
    aux.Ez[1, 1, 1] = 7
    grid.virtual_waveguides = [SimpleNamespace(aux_grid=aux)]
    energy = _monitor(grid).energy(grid)
    expected = 0.5 * np.prod(grid.dl) * (
        0.25 * 4 * epsilon_0 * 25 + 0.5 * 3 * mu_0 * 4 + 2 * epsilon_0 * 49
    )
    np.testing.assert_allclose(energy, expected, rtol=1e-13)


@pytest.mark.gpu
def test_cuda_double_energy_masks_inactive_samples_and_rejects_nonfinite_state(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    from gprMax import config
    from gprMax.convergence_cuda import CUDAConvergence

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": []}))
    rng = np.random.default_rng(182)

    def exercise(mode):
        grid = _grid(mode)
        grid.virtual_waveguides = grid.ntff_monitors = []
        grid.gpuarray = gpuarray
        grid.materials.append(SimpleNamespace(numID=1, er=4, mr=3))
        grid.ID[:] = rng.integers(0, 2, size=grid.ID.shape)
        grid.ID_dev = gpuarray.to_gpu(grid.ID)
        monitor = grid.convergence = _monitor(grid, mode)
        integral, = monitor.integrals
        for name in grid.IDlookup:
            setattr(grid, name, np.full(grid.size + 1, np.nan))
        for name, region, _, _ in integral.terms:
            values = getattr(grid, name)[region]
            values[...] = rng.standard_normal(values.shape)
        for name in grid.IDlookup:
            setattr(grid, name + "_dev", gpuarray.to_gpu(getattr(grid, name)))

        history = np.array([1.0, -2.0])
        state = gpuarray.to_gpu(history)
        integral.wall_states.append([history, 0.0])
        wall = SimpleNamespace(convergence_state=lambda values: state)
        line = SimpleNamespace(axial=False, materialZ=50.0)
        for name in ("E_fields", "H_fields"):
            values = np.full((3, 10), np.nan)
            values[:, 1:8] = 0
            setattr(line, name, values)
            setattr(line, name + "_dev", gpuarray.to_gpu(values))
        monitor.lines = [(line, 1, 8, 0.5)]
        reduce = CUDAConvergence(SimpleNamespace(grid=grid, impedance=wall, source_module=SourceModule))
        energy, active = reduce()
        np.testing.assert_allclose(energy, integral(), rtol=2e-14)
        assert active
        state.fill(0)
        assert not reduce()[1]
        line.H_fields_dev.fill(0.011)
        assert reduce()[1]
        line.E_fields_dev.fill(np.nan)
        with pytest.raises(FloatingPointError, match="plane-wave field"):
            reduce()
        line.E_fields_dev.fill(0)
        state.fill(np.inf)
        with pytest.raises(FloatingPointError, match="surface-impedance state"):
            reduce()
        state.fill(0)
        getattr(grid, integral.terms[0][0] + "_dev").fill(np.nan)
        monitor.device_checkpoint = reduce()
        with pytest.raises(FloatingPointError, match="field energy"):
            monitor.check(1)

    context = driver.Device(gpu_device).make_context()
    try:
        for mode in ("3D", *(f"2D {p}{a}" for p in ("TE", "TM") for a in "xyz")):
            exercise(mode)
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
def test_metal_energy_masks_inactive_samples_and_rejects_nonfinite_state(request):
    """Check live Yee planes, wall peak scaling and bounded incident lines."""
    from gprMax.convergence_metal import MetalConvergence
    from gprMax.grid.metal_grid import MetalArray
    from gprMax.updates.metal_impedance import upload
    from gprMax.updates.metal_updates import MetalCommandQueue, MetalUpdates

    backend_options(request, "metal", "single")
    import Metal

    rng = np.random.default_rng(182)
    updates = MetalUpdates.__new__(MetalUpdates)
    updates.metal = Metal
    updates.dev = Metal.MTLCreateSystemDefaultDevice()
    updates.cmdqueue = MetalCommandQueue(updates.dev.newCommandQueue())

    def shared(buffer):
        return np.frombuffer(buffer.contents().as_buffer(buffer.length()), np.float32)

    for mode in ("3D", *(f"2D {p}{a}" for p in ("TE", "TM") for a in "xyz")):
        updates.grid = grid = _grid(mode)
        grid.virtual_waveguides = grid.ntff_monitors = []
        grid.materials.append(SimpleNamespace(numID=1, er=4, mr=3))
        grid.ID[:] = rng.integers(0, 2, size=grid.ID.shape)
        grid.ID_dev = upload(updates, grid.ID)
        monitor = grid.convergence = _monitor(grid, mode)
        integral, = monitor.integrals
        for name in grid.IDlookup:
            getattr(grid, name).fill(np.nan)
        for name, region, _, _ in integral.terms:
            values = getattr(grid, name)[region]
            values[...] = rng.standard_normal(values.shape)
        for name in grid.IDlookup:
            setattr(grid, name + "_dev", upload(updates, getattr(grid, name)))

        # Squaring one of these directly in float32 would underflow.
        history = np.array([1e-30, -2e-30], np.float32)
        state = upload(updates, history)
        integral.wall_states.append([history, 0.0])
        updates.impedance = SimpleNamespace(convergence_state=lambda values: state)
        line = SimpleNamespace(axial=False, materialZ=50.0)
        for name in ("E_fields", "H_fields"):
            values = np.full((3, 10), np.nan, dtype=np.float32)
            values[:, 1:8] = 0
            setattr(line, name, values)
            device = MetalArray(upload(updates, values), values.shape, values.dtype)
            setattr(line, name + "_dev", device)
        monitor.lines = [(line, 1, 8, 0.5)]
        reduce = MetalConvergence(updates)
        energy, active = reduce()
        np.testing.assert_allclose(energy, integral(), rtol=3e-7)
        assert active
        shared(state).fill(0)
        assert not reduce()[1]
        shared(line.H_fields_dev.buffer).fill(0.011)
        assert reduce()[1]
        shared(line.E_fields_dev.buffer).fill(np.nan)
        with pytest.raises(FloatingPointError, match="plane-wave field"):
            reduce()
        shared(line.E_fields_dev.buffer).fill(0)
        shared(state).fill(np.inf)
        with pytest.raises(FloatingPointError, match="surface-impedance state"):
            reduce()
        shared(state).fill(0)
        shared(getattr(grid, integral.terms[0][0] + "_dev")).fill(np.nan)
        monitor.device_checkpoint = reduce()
        with pytest.raises(FloatingPointError, match="field energy"):
            monitor.check(1)


def test_chunked_dft_uses_staggered_times_and_preserves_previous_sample(monkeypatch):
    monkeypatch.setattr("gprMax.fdtd_convergence._BLOCK_ELEMENTS", 4)
    grid = _grid()
    traces = np.random.default_rng(42).normal(size=(24, 3))
    grid.rxs[0].outputs = dict(zip(("Ex", "Hz", "Iy"), traces.T))
    monitor = _monitor(grid, frequencies=(0.125, 1.5), interval=2.1 * grid.dt)
    assert monitor.stride == 3
    assert not monitor.check(1)
    assert not monitor.history
    previous = None
    for n in (3, 6, 9):
        assert not monitor.check(n)
        times = (np.arange(n)[:, None] - [0, 0.5, 0.5]) * grid.dt
        expected = np.array([
            grid.dt * (traces[:n] * np.exp(-2j * np.pi * f * times)).sum(axis=0)
            for f in monitor.frequencies
        ])
        np.testing.assert_allclose(monitor.previous["receivers"][..., 0], expected, atol=1e-15)
        if previous is None:
            assert np.isinf(monitor.history[-1][3])
        else:
            change = np.abs(expected - previous) / np.maximum(abs(expected), abs(previous))
            np.testing.assert_allclose(monitor.history[-1][3], change.max(), rtol=1e-14)
        previous = expected


def test_both_thresholds_must_hold_consecutively_after_excitation():
    grid = _grid()
    grid.rxs[0].outputs["Ez"][[0, 3]] = 1
    grid.Ez[1, 1, 1] = 1
    monitor = _monitor(grid)
    assert not monitor.check(1)
    grid.Ez.fill(0)
    assert not monitor.check(2)
    assert monitor.streak == 1
    grid.Ez[1, 1, 1] = 0.1
    assert not monitor.check(3)
    assert monitor.streak == 0  # Field energy rebounded.
    grid.Ez.fill(0)
    assert not monitor.check(4)
    assert monitor.streak == 0  # A late spectral increment.
    assert not monitor.check(5)
    assert monitor.check(6)
    assert monitor.converged


def test_no_false_convergence_for_unexcited_receivers_or_missing_energy_peak():
    grid = _grid()
    monitor = _monitor(grid)
    grid.Ez.fill(1)
    assert not monitor.check(1)
    grid.Ez.fill(0)
    assert not monitor.check(2)
    assert not monitor.check(3)
    grid.rxs[0].outputs["Ez"][0] = 1
    monitor = _monitor(grid)
    assert all(not monitor.check(n) for n in range(1, 25))


def test_active_carriers_and_delayed_weak_drives_use_actual_samples():
    grid = _grid()
    grid.waveforms = [
        SimpleNamespace(ID=i, freq=f, type="ricker") for i, f in enumerate((0.5, 1.5, 4.5))
    ]
    early, late, disabled = np.zeros((3, 25))
    early[[1, 15]] = [100, 1e-8]
    late[11] = 1e-12
    grid.hertziandipoles = [
        SimpleNamespace(waveformID=0, waveformvalues_halfdt=early),
        SimpleNamespace(waveformID=2, waveformvalues_halfdt=disabled),
    ]
    grid.magneticdipoles = [SimpleNamespace(waveformID=1, waveformvalues_wholedt=late)]
    monitor = _monitor(grid, frequencies=(), interval=None)
    np.testing.assert_array_equal(monitor.frequencies, [0.5, 1.5])
    assert monitor.stride == 16
    assert monitor.eligible == 12 * grid.dt
    grid.snapshots = [SimpleNamespace(iteration=17)]
    assert _monitor(grid).eligible == 18 * grid.dt
    assert _monitor(grid, min_time=19 * grid.dt).eligible == 19 * grid.dt
    late[20] = np.nan
    with pytest.raises(ValueError, match="Nonfinite FDTD drive"):
        _monitor(grid)


@pytest.mark.parametrize("resistance", [0.0, 50.0])
def test_persistent_voltage_drive_prevents_premature_stop(resistance):
    grid = _grid()
    grid.rxs = [SimpleNamespace(internal=True, outputs={"Ix": np.ones(24)})]
    drive = np.ones(25)
    grid.voltagesources = [SimpleNamespace(
        waveformID="V", resistance=resistance,
        waveformvalues_halfdt=drive if resistance else None,
        waveformvalues_wholedt=None if resistance else drive,
    )]
    assert _monitor(grid).eligible == 24 * grid.dt


def test_frequency_validation_and_inference():
    grid = _grid()
    with pytest.raises(ValueError, match="carrier"):
        _monitor(grid, frequencies=())
    with pytest.raises(ValueError, match="Nyquist"):
        _monitor(grid, frequencies=(4.0,))
    grid.rxs.clear()
    with pytest.raises(ValueError, match="receiver"):
        _monitor(grid)
    ports = SimpleNamespace(
        frequencies=np.array([2.0]), eligible=0.5,
        spectra=lambda completed: [("port", np.ones((1, 1, 1), dtype=complex))],
    )
    with pytest.raises(ValueError, match="Explicit"):
        FDTDConvergenceMonitor(g.Convergence(dft_tolerance=0.01, frequencies=(1.0,)), grid, "3D", 24, ports=ports)
    monitor = FDTDConvergenceMonitor(g.Convergence(consecutive=1), grid, "3D", 24, ports=ports)
    assert monitor.stride == 4
    grid.Ez.fill(1)
    assert not monitor.check(4)
    grid.Ez.fill(0)
    assert monitor.check(8)


@pytest.mark.parametrize("quantity", ["energy", "spectrum"])
def test_nonfinite_samples_raise(quantity):
    grid = _grid()
    if quantity == "energy":
        grid.Ex[0, 0, 0] = np.nan
    else:
        grid.rxs[0].outputs["Ez"][0] = np.nan
    with pytest.raises(FloatingPointError, match="Nonfinite FDTD"):
        _monitor(grid).check(1)


@pytest.mark.parametrize("metal", [False, True])
@pytest.mark.parametrize(
    "policy,ringing", [({}, 2e-5), ({"dft_tolerance": 1e-3, "energy_db": -60}, 2e-6)]
)
def test_plane_wave_device_sync_and_residual_guard(metal, policy, ringing):
    from gprMax.convergence_device import sync_plane_waves

    grid = _grid()
    grid.waveforms = [SimpleNamespace(ID="wave", freq=1.5, type="gaussiandot")]
    whole = np.zeros((25, 3, 1))
    whole[1, 1, 0] = -1
    half = np.zeros_like(whole)
    half[3, 2, 0] = 0.5
    wave = SimpleNamespace(
        waveformID="wave", waveformvalues_wholedt=whole, waveformvalues_halfdt=half,
        m=np.array([1, 0, 0, 1]), axial=1, source_offset_axial=1, origin_axial=3,
        ds=0.1, speed=1.0, materialZ=100.0,
    )
    grid.discreteplanewaves = [wave]
    device = {}
    for name in ("E_fields", "H_fields", "E_fields_s", "H_fields_s"):
        values = np.zeros((3, 10), dtype=np.float32)
        setattr(wave, name, values)
        device[name] = values.copy()
        if metal:
            buffer = SimpleNamespace(as_buffer=lambda size, a=device[name]: a.tobytes()[:size])
            array = SimpleNamespace(buffer=SimpleNamespace(contents=lambda b=buffer: b))
        else:
            array = SimpleNamespace(get=lambda a=device[name]: a)
        setattr(wave, name + "_dev", array)
    monitor = _monitor(grid, frequencies=(), consecutive=1, **policy)
    assert monitor.eligible == 4 * grid.dt + 0.5
    np.testing.assert_array_equal(monitor.frequencies, [1.5])
    grid.Ez.fill(1)
    grid.rxs[0].outputs["Ez"][0] = 1
    assert not monitor.check(1)
    grid.Ez.fill(0)
    assert not monitor.check(8)  # Wait for the full line transit.
    # Z times the magnetic amplitude is twice the drive cutoff in each case.
    device["H_fields_s"][0, 2] = ringing
    sync_plane_waves(grid, metal)
    assert not monitor.check(9)  # Ringing persists in the source line.
    device["H_fields_s"].fill(0)
    device["E_fields"][2, 4] = 0.01
    sync_plane_waves(grid, metal)
    assert not monitor.check(10)  # The main line is still injecting.
    device["E_fields"].fill(0)
    sync_plane_waves(grid, metal)
    assert monitor.check(11)


@pytest.mark.integration
@pytest.mark.parametrize(
    "backend,precision", [
        ("cpu", "single"),
        *(pytest.param(b, "single", marks=pytest.mark.gpu) for b in ("cuda", "opencl", "metal")),
        pytest.param("metal", "double", marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize("axial", [False, True])
def test_plane_wave_early_stop_preserves_receiver_spectrum(tmp_path, request, backend, precision, axial):
    options = backend_options(request, backend, precision)

    def solve(name, early):
        scene = g.Scene()
        source = dict(p1=(0.011,) * 3, p2=(0.019,) * 3, psi=30, waveform_id="w")
        wave = (g.DiscretePlaneWaveAxial(axis="x", **source) if axial
                else g.DiscretePlaneWaveVector(m_vec=(-1, 1, 2), **source))
        for obj in (
            g.OMPThreads(1), g.Discretisation((0.001,) * 3), g.Domain((0.030,) * 3),
            g.PMLThickness(8), g.TimeWindow(iterations=600),
            g.Waveform(wave_type="gaussiandot", amp=1, freq=6e9, id="w"),
            wave, g.Rx(p1=(0.015,) * 3, outputs=["Ey"]),
        ):
            scene.add(obj)
        if early:
            scene.add(g.Convergence(interval=4e-11, consecutive=2))
        g.run(scenes=[scene], outputfile=tmp_path / name, hide_progress_bars=True, log_level=50, **options)
        return h5py.File(tmp_path / f"{name}.h5")

    with solve("full", False) as full, solve("short", True) as short:
        assert short["convergence"].attrs["reason"] == "converged"
        observed = short["rxs/rx1/Ey"][:]
        reference = full["rxs/rx1/Ey"][:]
        assert len(observed) < len(reference)
        np.testing.assert_array_equal(observed, reference[:len(observed)])
        phase = np.exp(-2j * np.pi * 6e9 * np.arange(len(reference)) * full.attrs["dt"])
        np.testing.assert_allclose(phase[:len(observed)] @ observed, phase @ reference, rtol=1e-4)


def _circuit():
    return SimpleNamespace(
        model=SimpleNamespace(allow_active=False, capacitance=1e-12),
        excited=True, waveformID="drive", waveform_half=np.zeros(24),
        waveform_whole=np.zeros(25), voltage=np.zeros(25), network_current=np.zeros(24),
        states=np.zeros(2, complex), output=object(),
    )


def test_network_monitor_pairs_voltage_and_current_at_positive_half_steps():
    grid, source = _grid(), _circuit()
    grid.networkterminals = [source]
    grid.rxs.clear()
    source.waveform_half[5] = 1
    source.waveform_whole[17] = 1e-6
    grid.waveforms = [SimpleNamespace(ID="drive", type="ricker", freq=1.5)]
    source.voltage[:] = np.arange(25)
    source.network_current[:] = np.arange(24) ** 2
    monitor = _monitor(grid, frequencies=())
    assert monitor.eligible == 18 * grid.dt
    for n in (1, 4, 7):
        assert not monitor.check(n)
        times = np.arange(n) + 0.5
        phase = grid.dt * np.exp(-2j * np.pi * 1.5 * times * grid.dt)
        expected = phase @ np.column_stack((times, np.arange(n) ** 2))
        np.testing.assert_allclose(monitor.dft[0], expected, rtol=1e-14)


def test_unrecorded_passive_terminal_state_blocks_early_stop_even_for_cancelling_poles():
    grid, load = _grid(), _circuit()
    grid.networkterminals = [load]
    load.output = None
    load.excited = False
    grid.rxs[0].outputs["Ez"][0] = 1
    grid.Ez.fill(1)
    monitor = _monitor(grid, consecutive=1)
    assert not monitor.check(1)
    grid.Ez.fill(0)
    load.states[:] = (1 + 1j, -1 - 1j)
    assert not monitor.check(2)
    load.states.fill(0)
    load.voltage[3] = 0.5
    assert not monitor.check(3)
    assert monitor.check(4)
    load.model.allow_active = True
    with pytest.raises(ValueError, match="passive networks"):
        _monitor(grid)


@pytest.mark.integration
@pytest.mark.parametrize("backend", BACKENDS)
def test_network_ports_match_fixed_window_after_early_stop(tmp_path, request, backend):
    options = backend_options(request, backend, "single")

    def solve(name, count, early):
        scene = g.Scene()
        for obj in (
            g.OMPThreads(1), g.Discretisation((0.002,) * 3), g.Domain((0.032,) * 3),
            g.PMLThickness(3), g.TimeWindow(iterations=count),
            g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"),
            g.RationalNetwork(id="drive", conductance=0.02, capacitance=1e-14),
            g.RationalNetwork(
                id="load", conductance=0.02, poles=(-4e10 + 1e10j, -4e10 - 1e10j), residues=(1e8, 1e8)
            ),
            g.NetworkTerminal((0.016,) * 3, "z", network_id="drive", id="feed"),
            g.NetworkTerminal((0.020, 0.016, 0.016), "z", network_id="load", id="passive"),
            g.NetworkPort("feed", reference_impedance=50, spectrum_limit="nyquist"),
            g.NetworkPort("passive", reference_impedance=50),
            # Turn off the generator before either run's final half step.
            g.NetworkExcitation("feed", "pulse", start=3e-10, stop=8e-10),
        ):
            scene.add(obj)
        if early:
            scene.add(g.Convergence(
                dft_tolerance=0.01, energy_db=-20, interval=5e-11, consecutive=2
            ))
        g.run(scenes=[scene], outputfile=tmp_path / name, hide_progress_bars=True, log_level=50, **options)
        return h5py.File(tmp_path / f"{name}.h5")

    with solve("early", 513, True) as early:
        count = int(early.attrs["Iterations"])
        assert 2 <= count < 513
        assert early["convergence"].attrs["reason"] == "converged"
        assert early["convergence"].attrs["eligible_after_s"] > 3e-10
        assert early["srcs/src1/excitation/samples"].shape == (count,)
        with solve("fixed", count, False) as fixed:
            for name in ("feed", "passive"):
                actual, expected = (file[f"ports/{name}"] for file in (early, fixed))
                assert actual["time"].shape == actual["Vtotal"].shape == actual["Inetwork"].shape == (count,)
                assert actual.attrs["IndependentFrequencyResolution"] == 1 / (count * early.attrs["dt"])
                assert actual.attrs["MeshFrequencyLimit"] == expected.attrs["MeshFrequencyLimit"]
                for key in expected:
                    np.testing.assert_array_equal(actual[key][:], expected[key][:])


def test_surface_impedance_clipped_energy_and_state_decay():
    grid = _grid()
    # PML hold rows carry the host permittivity even on a clipped edge.
    grid.materials[0].er = 4.0
    grid.solid = np.zeros(grid.size, dtype=np.uint32)
    grid.solid[1, 1, 1] = 1
    grid.impedance_marker_models = {1: "wall"}
    grid.surface_impedance_models = {"wall": SimpleNamespace(allow_active=False)}
    # A single tangential Ex edge retains three dielectric quadrants.
    # The normal Hy sample at the interface retains half a cell.
    coefficient = epsilon_0 * grid.dl[1] * grid.dl[2] * 0.75 / grid.dt
    wall = grid.impedance_surfaces = SimpleNamespace(
        edge_info=np.array([[0, 1, 1, 1]]), edge_params=np.array([[coefficient, coefficient]]),
        state_y=np.zeros(2), state_p=np.zeros((1, 2)), model_ids=("wall",),
    )
    monitor = _monitor(grid, consecutive=1)
    grid.Ex[1, 1, 1] = 3
    expected = 0.5 * np.prod(grid.dl) * 0.75 * epsilon_0 * 9
    np.testing.assert_allclose(monitor.energy(grid), expected, rtol=1e-13)
    grid.Hy[1, 1, 1] = 2
    expected += 0.5 * np.prod(grid.dl) * 0.5 * 1.5 * mu_0 * 4
    np.testing.assert_allclose(monitor.energy(grid), expected, rtol=1e-13)
    grid.rxs[0].outputs["Ez"][0] = 1
    assert not monitor.check(1)
    grid.Ex.fill(0)
    grid.Hy.fill(0)
    wall.state_y[:] = (1, -1)
    assert not monitor.check(2)
    wall.state_y.fill(0)
    wall.state_p[0, 1] = 1e-15
    assert not monitor.check(3)
    wall.state_p.fill(0)
    assert monitor.check(4)
    wall.state_y[1] = np.nan
    with pytest.raises(FloatingPointError, match="surface-impedance state"):
        _monitor(grid).check(1)
    grid.surface_impedance_models["wall"].allow_active = True
    with pytest.raises(ValueError, match="passive surface"):
        _monitor(grid)


def test_sheet_energy_counts_each_material_on_its_own_side():
    grid = _grid()
    grid.materials[0].er = 1
    grid.materials.append(SimpleNamespace(numID=1, er=3, mr=2))
    grid.solid = np.zeros(grid.size, dtype=np.uint32)
    grid.solid[1:, :, :] = 1
    grid.impedance_marker_models = {}
    grid.impedance_sheets = {(0, 1, 1, 1): "wall"}
    grid.surface_impedance_models = {"wall": SimpleNamespace(allow_active=False)}
    split = SimpleNamespace(
        edge_trace=np.array([-1, 0]), extra_e=np.array([4.0]), extra_h=np.array([5.0]),
        upper_materials=np.array([1]),
    )
    coefficient = epsilon_0 * grid.dl[0] * grid.dl[1] * 0.5 / grid.dt
    grid.impedance_surfaces = SimpleNamespace(
        edge_info=np.array([[2, 1, 1, 1]] * 2),
        edge_params=coefficient * np.array([[1, 1], [3, 3]]),
        state_y=np.empty(0), state_p=np.empty((0, 2)), model_ids=("wall",), split=split,
    )
    grid.Ez[1, 1, 1] = 3
    grid.Hx[1, 1, 1] = 2
    expected = 0.25 * np.prod(grid.dl) * (epsilon_0 * (9 + 3 * 16) + mu_0 * (1.5 * 4 + 2 * 25))
    np.testing.assert_allclose(_monitor(grid).energy(grid), expected, rtol=1e-13)


def _compare_device_wall_checks(monkeypatch, backend):
    """Independently reconstruct each checkpoint from the actual device state."""
    from gprMax import convergence_device

    sync = convergence_device.sync_for_check

    def compare(updates, start, stop):
        grid, wall = updates.grid, updates.impedance
        monitor = grid.convergence
        fields = [getattr(grid, name + "_dev") for name in grid.IDlookup]
        if backend == "metal":
            from gprMax.convergence_metal import _read

            with monkeypatch.context() as patch:
                patch.setattr(wall, "download", lambda: pytest.fail("Downloaded a wall history"))
                sync(updates, start, stop)
            peaks = _read(updates.convergence_reduction.reduce.peaks)[:, 0]
            tolerance = 1e-6
        else:
            arrays = fields + [wall.convergence_state(a) for a, _ in monitor.integrals[0].wall_states]
            forbidden = {int(a.gpudata) for a in arrays if a is not None}
            get = grid.gpuarray.GPUArray.get

            def guarded_get(array, *args, **kwargs):
                assert int(array.gpudata) not in forbidden, "Checkpoint copied a live field or wall history"
                return get(array, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(grid.gpuarray.GPUArray, "get", guarded_get)
                sync(updates, start, stop)
            peaks = updates.convergence_reduction.peaks.get()[2:]
            tolerance = 2e-13
        # Only the test downloads these arrays, after the reduction. Compare
        # both energy and all independent history peaks on the same samples.
        wall.download()
        for name, device in zip(grid.IDlookup, fields):
            if backend == "metal":
                field = getattr(grid, name)
                raw = device.contents().as_buffer(field.nbytes)
                field[:] = np.frombuffer(raw, np.float32).reshape(field.shape)
            else:
                device.get(ary=getattr(grid, name))
        energy, active = monitor.device_checkpoint
        integral, = monitor.integrals
        np.testing.assert_allclose(energy, integral(), rtol=tolerance)
        assert active == integral.wall_active(monitor.spec.energy_tolerance)
        np.testing.assert_allclose(
            peaks, [peak for _, peak in integral.wall_states], rtol=tolerance,
        )

    monkeypatch.setattr(convergence_device, "sync_for_check", compare)


@pytest.mark.integration
@pytest.mark.parametrize(
    "backend,precision", [
        ("cpu", "single"), pytest.param("cuda", "single", marks=pytest.mark.gpu),
        pytest.param("metal", "single", marks=pytest.mark.gpu),
        pytest.param("metal", "double", marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize("mode", ["3D", "TM", "TE"])
def test_surface_impedance_early_stop_matches_long_run(
    tmp_path, request, monkeypatch, backend, precision, mode
):
    from gprMax.user_objects import cmds_multiuse

    options = backend_options(request, backend, precision)
    if backend in ("cuda", "metal") and precision == "single":
        _compare_device_wall_checks(monkeypatch, backend)
    monkeypatch.setattr(cmds_multiuse, "plot_good_conductor_surface_impedance_fit", lambda **kwargs: None)
    z = 0.036 if mode == "3D" else np.inf
    drive, component = (g.MagneticDipole, "Hz") if mode == "TE" else (g.HertzianDipole, "Ez")
    states = []
    check = FDTDConvergenceMonitor.check

    def observe(monitor, completed):
        if backend == "metal" and precision == "double":
            # These histories are coherent CPU views of the binary64 buffers.
            integral, = monitor.integrals
            energy, active = monitor.device_checkpoint
            np.testing.assert_allclose(energy, integral(), rtol=2e-13)
            assert active == integral.wall_active(monitor.spec.energy_tolerance)
        # The independent reference downloads above also let us verify
        # that these probes exercised nonzero histories before finalisation.
        wall = monitor.grid.impedance_surfaces
        fields = [wall.state_y, wall.state_p]
        if mode == "TM":
            fields.extend((wall.split.extra_e, wall.split.extra_h))
        states.append([np.max(np.abs(a)) for a in fields])
        return check(monitor, completed)

    monkeypatch.setattr(FDTDConvergenceMonitor, "check", observe)

    def solve(name, early):
        scene = g.Scene()
        for obj in (
            g.Domain((0.036, 0.036, z)), g.DomainMode(mode), g.OMPThreads(1),
            g.PMLThickness(4), g.Discretisation((0.002,) * 3), g.TimeWindow(iterations=750),
            g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"),
            drive((0.012, 0.016, z / 2), "z", "pulse"),
            g.Rx((0.016, 0.018, z / 2), outputs=[component]),
            g.Material(id="dielectric", er=1.5, mr=1, se=0, sm=0),
            g.AddDebyeDispersion(poles=1, er_delta=(1.5,), tau=(1e-10,), material_ids=["dielectric"]),
            g.Box(
                p1=(0.016, 0.010, 0.010 if mode == "3D" else 0),
                p2=(0.026, 0.026, 0.026 if mode == "3D" else z), material_id="dielectric",
            ),
            g.SurfaceImpedance(id="wall", preset="copper", fit_frequency_range=(1e9, 30e9), fit_order=4),
            g.Plate(p1=(0.020, 0.014, 0), p2=(0.020, 0.022, z), material_id="wall")
            if mode == "TM" else g.Box(
                p1=(0.020, 0.014, 0.014 if mode == "3D" else 0),
                p2=(0.024, 0.022, 0.022 if mode == "3D" else z), material_id="wall",
            ),
        ):
            scene.add(obj)
        if early:
            scene.add(g.Convergence(interval=4e-11, energy_db=-30, dft_tolerance=1e-2, consecutive=2))
            scene.add(g.TimeStepStabilityFactor(f=1.0))
        else:
            scene.add(g.TimeStepStabilityFactor(f=0.99))
        preview = scene.validate()
        assert preview.settings["TimeStepStabilityFactor"] == 0.99
        assert ("TimeStepStabilityFactor" in preview.defaults) == early
        g.run(scenes=[scene], outputfile=tmp_path / name, hide_progress_bars=True, log_level=50, **options)
        result = h5py.File(tmp_path / f"{name}.h5")
        assert result.attrs["dt"] == preview.settings["Time step (s)"]
        return result

    with solve("full", False) as full, solve("short", True) as short:
        report = short["convergence"]
        assert report.attrs["reason"] == "converged"
        assert np.isfinite(states).all() and np.all(np.max(states, axis=0) > 0)
        assert full.attrs["dt"] == short.attrs["dt"]
        observed = short[f"rxs/rx1/{component}"][:]
        reference = full[f"rxs/rx1/{component}"][:]
        assert len(observed) < len(reference)
        np.testing.assert_array_equal(observed, reference[:len(observed)])
        phase = np.exp(-2j * np.pi * 5e9 * np.arange(len(reference)) * full.attrs["dt"])
        np.testing.assert_allclose(phase[:len(observed)] @ observed, phase @ reference, rtol=1e-2)
