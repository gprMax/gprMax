"""Standalone DG loads and their monitors share the integration clock."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd import standalone2d
from gprMax.dgtd.antenna_power import port_metrics
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.convergence import _drive_end, terminal_spectrum
from gprMax.dgtd.distributed import _load_rows
from gprMax.dgtd.evolution2d import Evolution2D
from gprMax.dgtd.monitors2d import LineSources
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.point_sources import interval_currents, point_sources
from gprMax.dgtd.rk4 import RK_A, RK_B, RK_C
from gprMax.dgtd.stepping2d import PlanarStepper
from gprMax.waveforms import Waveform
from tests.dgtd.test_dgtd_api import short_tet as short_tet
from tests.dgtd.test_dgtd_native_ports import _box
from tests.dgtd.test_native_studies import ALT, DEVICES, POINT, _run
from tests.dgtd.test_standalone2d import _pair


@pytest.mark.parametrize("family,kind", [("TM", g.HertzianDipole), ("TE", g.MagneticDipole)])
def test_line_impulse_phase_and_shared_owners(monkeypatch, family, kind):
    monkeypatch.setattr(standalone2d.config, "sim_config", SimpleNamespace(geometry_only=False))
    op = _pair(family, "lts-ab3", p=1)
    system = Evolution2D(op, np.zeros_like(op.uv))
    dt = 0.001
    pulse = Waveform()
    pulse.ID, pulse.type, pulse.freq = "drive", "impulse", 1.0

    def run(ticks, source):
        medium = SimpleNamespace(
            dt=ticks * dt, iterations=48 // ticks + 1, waveforms=[pulse], rcs_incident_floor_db=-40
        )
        plan = SimpleNamespace(
            op=op, dt=dt, ticks=ticks, strides=np.array([1, ticks]), medium=medium
        )
        standalone2d._bind(plan, [source])
        np.testing.assert_array_equal(plan.strides, [1, 1])
        stepper = PlanarStepper(OpenMP(1), system, (), plan, lines=plan.sources)
        for _ in range(medium.iterations - 1):
            stepper.step()
        return stepper.fields()

    for phase in range(8):
        t = (24.5 + phase) * dt
        source = kind((0.7, 0.8, np.inf), "z", "drive", start=t, stop=t + 2 * dt)
        fields = run(8, source)
        assert np.any(fields)
        np.testing.assert_allclose(fields, run(1, source))

    # Suppress curl to measure the total load of a gate narrower than one
    # fine step. Each of the two traces owns exactly half the integral.
    system.matrix = system.matrix * 0
    for start in (15.875, 24.25, 47.25):
        source = kind((0.5, 0.5, np.inf), "z", "drive", start=start * dt, stop=(start + 0.25) * dt)
        fields = run(8, source)
        integral = (op.mass @ fields).sum(axis=1)[:, op.scalar]
        np.testing.assert_allclose(integral, [-dt / 8, -dt / 8])


@pytest.mark.parametrize("family,kind", [("TM", g.HertzianDipole), ("TE", g.MagneticDipole)])
def test_line_gate_inside_verlet_shear(family, kind):
    op = _pair(family, "rk4", p=1)
    dt = 0.001
    step = dt if family == "TM" else dt / 2
    pulse = Waveform()
    pulse.ID, pulse.type, pulse.freq = "drive", "impulse", 1.0
    # The pulse ends before the shear midpoint and straddles two triangles.
    src = kind((0.5, 0.5, np.inf), "z", "drive", start=0.2 * step, stop=0.3 * step)
    lines = LineSources(op, [src], {"drive": pulse}, dt)
    rhs = np.zeros(op.size)
    inject = lines.bind(OpenMP(1), op, rhs, step=step)
    inject(step / 2)
    integral = (op.mass @ rhs.reshape(op.k, op.n, 3)).sum(axis=1)[:, op.scalar]
    np.testing.assert_allclose(integral, [-0.05, -0.05])


def test_distributed_line_gate_matches_serial_rk_stages():
    op = _pair("TM", "rk4", p=1)
    dt = 0.001
    pulse = Waveform()
    pulse.ID, pulse.type, pulse.freq = "drive", "impulse", 1.0
    # No stage falls inside this gate. The serial RK step integrates the overlap.
    src = g.HertzianDipole((0.7, 0.8, np.inf), "z", "drive", start=2.2 * dt, stop=2.3 * dt)
    lines = LineSources(op, [src], {"drive": pulse}, dt)
    times = (np.arange(5)[:, None] + RK_C) * dt
    indices, row, signal = next(_load_rows(op, lines, times, planar=True))
    rhs = np.zeros(op.size)
    inject = lines.bind(OpenMP(1), op, rhs)
    np.testing.assert_allclose(signal[2], 0.1)
    for stages, samples in zip(times, signal):
        for time, sample in zip(stages, samples):
            rhs.fill(0)
            inject(time, stages[0])
            np.testing.assert_allclose(sample * row, rhs[indices])


@pytest.mark.parametrize("kind", [g.HertzianDipole, g.MagneticDipole])
@pytest.mark.parametrize("offset", [0.02, 0.12, 0.20])
def test_distributed_point_gate_matches_serial_and_integrated_load(kind, offset):
    op = _box()
    dt = 0.01
    wave = SimpleNamespace(calculate_value=lambda t, dt: 2.0)
    start, stop = (1 + offset) * dt, (1 + offset + 0.06) * dt
    drive = kind((1.0, 0.5, 0.5), "x", "pulse", start=start, stop=stop)
    (source,) = point_sources(op, [drive], {"pulse": wave}, dt)
    times = (np.arange(3)[:, None] + RK_C) * dt
    ids, weights, signal = next(_load_rows(op, [source], times, planar=False))
    rhs = np.zeros(op.size)
    local = source.bind(OpenMP(1), rhs)
    np.testing.assert_allclose(signal[1], 0.12)
    for stages, samples in zip(times, signal):
        for time, value in zip(stages, samples):
            rhs.fill(0)
            local.rk_stage(time, stages[0])
            np.testing.assert_allclose(value * weights, rhs[ids])
    for startup in (0, 1, 2, 3):
        mean = interval_currents(wave, start, stop, dt, 3, startup)
        np.testing.assert_allclose(mean, [0, 0.12, 0])


@pytest.mark.parametrize("source, gain", [("voltage", 1), ("line", 2), ("network", 1)])
@pytest.mark.parametrize("offset", [0.02, 0.12, 0.2])
def test_finite_resistance_drives_integrate_only_active_fraction(source, gain, offset):
    op = _box()
    dt, conductance = 0.01, 0.02
    start, stop = (2 + offset) * dt, (2 + offset + 0.06) * dt
    wave = SimpleNamespace(calculate_value=lambda t, dt: 1.0)
    if source == "network":
        devices = [
            g.RationalNetwork("load", conductance=conductance),
            g.NetworkTerminal(network_id="load", id="feed", polarisation="x", gap="gap"),
            g.NetworkExcitation("feed", "pulse", start=start, stop=stop),
        ]
    else:
        constructor = g.VoltageSource if source == "voltage" else g.TransmissionLine
        devices = [constructor(
            polarisation="x", gap="gap", resistance=1 / conductance,
            waveform_id="pulse", start=start, stop=stop,
        )]
    backend = OpenMP(1)
    state, rhs = np.zeros(op.size), np.zeros(op.size)
    ports = NativePorts(devices, op, backend, state, rhs, dt, 6, {"pulse": wave})
    expected = -gain * conductance * 0.06
    for stage in RK_C:
        rhs.fill(0)
        ports.stage((2 + stage) * dt, dt=dt, interval=2 * dt)
        np.testing.assert_allclose(rhs.reshape(op.k, op.n, 6)[:, :, 0], expected)
    ports.bind_interval_fields(backend, state)
    for network in ports.networks:
        network.bind_ab(backend, SimpleNamespace(mean=state))
    rhs.fill(0)
    ports.interval(2 * dt, dt)
    np.testing.assert_allclose(rhs.reshape(op.k, op.n, 6)[:, :, 0], expected)


@pytest.mark.parametrize("kind,method", [
    (kind, method)
    for kind in (g.VoltageSource, g.TransmissionLine)
    for method in ("rk4", "ab3", "verlet")
] + [(g.VoltageSource, "planar")])
def test_gated_incident_spectrum_uses_completed_drive_intervals(tmp_path, kind, method):
    from gprMax.dgtd.voltage2d import VoltageTerminals

    h, count = 0.01, 8
    dt = h if method == "rk4" else 2 * h
    wave = SimpleNamespace(calculate_value=lambda t, dt: 1.0)
    placement = dict(p1=(0.52, 0.2, 0)) if method == "planar" else dict(gap="gap")
    obj = kind(
        **placement, polarisation="x", resistance=50, waveform_id="pulse",
        start=2.02 * h, stop=2.08 * h, spectrum_limit="nyquist",
    )
    backend = OpenMP(1)
    op = _pair("TE", "rk4") if method == "planar" else _box()
    state, rhs = np.zeros(op.size), np.zeros(op.size)
    if method == "planar":
        terminals = VoltageTerminals(op, [obj], {"pulse": wave}, dt, count + 3)
        terminals.bind(backend, state, rhs, 2 * h)
        port = terminals.bound[0]
    else:
        ports = NativePorts(
            [obj], op, backend, state, rhs, dt, count + 3, {"pulse": wave},
            integration_dt=h, verlet=method == "verlet",
        )
        ports.bind_interval_fields(backend, state)
        port = ports.lumped[0]
    for i in range(count):
        port.sample(i, i * dt)
        if i == count - 1:
            break
        for j in range(round(dt / h)):
            t = i * dt + j * h
            if method == "rk4":
                for a, b, c in zip(RK_A, RK_B, RK_C):
                    ports.stage(t + c * h, a, b, h, interval=t)
            elif method == "ab3":
                ports.interval(t, h)
            elif method == "verlet":
                port.midpoint_voltage(t + h / 2, h)
            else:
                terminals.relax(t + h / 2)
    with h5py.File(tmp_path / "gate.h5", "w") as h5:
        port.write(h5, np.arange(count) * dt)
        result = h5[port.name]
        assert not result["Vgenerator"][:].any()
        trace = result["Vgenerator_applied"]
        assert len(trace) == (count - 1) * round(dt / h)
        assert trace.attrs["TimeSampleOffset"] == h / 2
        assert trace.attrs["SampleInterval"] == h
        assert trace[2] == pytest.approx(0.06)
        f = result["frequency"][:]
        expected = 0.06 * h * np.exp(-2j * np.pi * f * 2.5 * h)
        if kind is g.VoltageSource:
            expected *= 0.5
        np.testing.assert_allclose(result["Vincident_spectrum"][:], expected)
        assert result["source_valid"][:].all()
        current = (2 * expected - result["Vtotal_spectrum"][:]) / 50
        np.testing.assert_allclose(result["Itotal_spectrum"][:], current)
        blocks = [terminal_spectrum(port, f, dt, i, j) for i, j in [(0, 2), (2, count)]]
        np.testing.assert_allclose(sum(blocks)[:, 1], current, atol=1e-14)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("source", ["line", "terminal", "ungated"])
def test_convergence_waits_for_drive_between_outputs(tmp_path, source):
    def run(name, dt=None):
        scene = g.Scene()
        scene.add(g.OMPThreads(1))
        scene.add(g.TimeWindow(iterations=106 if dt else 2))
        region = g.DGTDDomain((0, 0, 0), (0.06, 0.05, np.inf))
        scene.add(region)
        region.add(g.DGTDMesh(max_frequency=1e9, geometry_order=1, max_size=0.012))
        policy = None
        if dt:
            policy = g.Convergence(
                frequencies=(1e9,), interval=32 * dt, consecutive=2,
                energy_db=10 * np.log10(0.5), dft_tolerance=0.5,
            )
            point = (0.028, 0.024, np.inf)
            region.add(g.Waveform(wave_type="impulse", amp=1, freq=1e9, id="pulse"))
            region.add(g.HertzianDipole(point, "z", "pulse", start=0, stop=2 * dt))
            gate = dict(start=800.5 * dt, stop=803 * dt)
            if source == "terminal":
                region.add(g.VoltageSource(point, "z", 50, "pulse", **gate))
            elif source == "ungated":
                # Only one fine-interval Gauss point samples this drive.
                region.add(
                    g.Waveform(
                        wave_type="user", id="late",
                        user_func=lambda t: float(800.1 * dt < t < 800.4 * dt),
                    )
                )
                region.add(g.HertzianDipole(point, "z", "late"))
            else:
                region.add(g.HertzianDipole(point, "z", "pulse", **gate))
            region.add(g.Rx(point, outputs=["Ez"]))
        region.add(g.DGTDSolver(field_order=1, time_integrator="lts-ab3", lts_levels=4, convergence=policy))
        _run(scene, tmp_path / name)
        with h5py.File(tmp_path / f"{name}.h5") as h:
            if not dt:
                return h["dgtd"].attrs["integration_dt"]
            info = h["dgtd/convergence"].attrs
            assert info["completed_samples"] == h.attrs["Iterations"] == 106
            assert info["reason"] == "time_window"
            np.testing.assert_allclose(info["eligible_after_s"], 101 * h.attrs["dt"])

    run("delayed", run("clock"))


@pytest.mark.parametrize("source", ["network", "hard"])
@pytest.mark.parametrize("scheme", ["rk4", "startup", "handoff", "ab3"])
def test_convergence_counts_voltage_and_slope_at_the_applied_time(source, scheme):
    op = _box()
    h = 0.01
    ticks = 1 if scheme == "rk4" else 8
    times = np.arange(6) * (ticks * h)
    startup = None if scheme == "rk4" else 2
    if scheme == "handoff":
        # The last RK projection happens between two recorded samples.
        target = startup * h
        expected = target + h if source == "network" else target
    elif scheme == "ab3":
        # Reproduce the floating-point recurrence between outputs exactly.
        t = times[3]
        for _ in range(5):
            t += h
        target = t + h  # capacitive voltage difference or hard endpoint
        expected = target + h if source == "network" else target
    else:
        t = times[3] if scheme == "rk4" else h
        # A capacitor samples the continuous slope. A hard user voltage
        # uses the change across a full integration step, including its left end.
        stage = t + RK_C[2] * h
        target = stage + 0.001 * h if source == "network" else stage - h
        expected = t + h
    wave = Waveform()
    wave.type, wave.userfunc = "user", lambda t: float(t == target)
    if source == "network":
        objects = [
            g.RationalNetwork("load", conductance=0.3, capacitance=0.25),
            g.NetworkTerminal(network_id="load", id="feed", polarisation="x", gap="gap"),
            g.NetworkExcitation("feed", "pulse"),
        ]
    else:
        objects = [g.VoltageSource(resistance=0, waveform_id="pulse", polarisation="x", gap="gap")]
    ports = NativePorts(
        objects, op, OpenMP(1), np.zeros(op.size), np.zeros(op.size),
        ticks * h, len(times), {"pulse": wave}, integration_dt=h,
    )
    assert _drive_end(ports, [], times, 1e-4, ab_startup=startup) == expected
    # A disabled study excitation leaves its explicit stop on the port.
    ports.all[0].stop = times[-1]
    wave.amp = 0.0
    assert _drive_end(ports, [], times, 1e-4, ab_startup=startup) == 0.0


@pytest.mark.integration
@pytest.mark.parametrize("source", ["dipole", "terminal", "network"])
def test_3d_convergence_waits_for_drive_between_outputs(short_tet, tmp_path, source):
    def run(name, dt=None, stop=False):
        scene = g.Scene()
        scene.add(g.OMPThreads(1))
        scene.add(g.TimeWindow(iterations=210 if dt else 2))
        region = g.DGTDDomain()
        scene.add(region)
        # This lossy tetrahedron lets the first impulse decay before the late pulse.
        region.add(g.GmshGeometry(short_tet, length_scale=1e-3, materials={"free_space": "loss"}))
        region.add(g.Material(id="loss", er=1, se=0.8, mr=1, sm=90000))
        policy = g.Convergence(frequencies=(1e9,), interval=64 * dt, consecutive=2) if stop else None
        region.add(g.DGTDSolver(field_order=1, time_integrator="lts-ab3", lts_levels=4, convergence=policy))
        # Use the same physical gap for the clock and both pulse runs.
        # Only the latter include a waveform with a design frequency.
        if source == "terminal":
            region.add(g.VoltageSource(gap="free_space", polarisation="z", resistance=500, waveform_id="late"))
        elif source == "network":
            region.add(g.RationalNetwork("load", conductance=0.002))
            region.add(g.NetworkTerminal(gap="free_space", polarisation="z", network_id="load", id="feed"))
            region.add(g.NetworkExcitation("feed", "late"))
        else:
            region.add(g.HertzianDipole(POINT, "z", "late"))

        def late(t):
            # Between samples 150 and 151, the dipole drives just one Gauss point.
            if not dt:
                return 0.0
            if source == "dipole":
                return 100 * float(1200.1 * dt < t < 1200.4 * dt)
            return 1e5 * float(1201 * dt < t < 1207 * dt)

        region.add(g.Waveform(wave_type="user", id="late", user_func=late))
        if dt:
            region.add(g.Waveform(wave_type="impulse", id="early", amp=1, freq=1e9))
            region.add(g.HertzianDipole(POINT, "z", "early"))
            region.add(g.Rx(ALT, outputs=["Ez"]))
        _run(scene, tmp_path / name)
        with h5py.File(tmp_path / f"{name}.h5") as result:
            if not dt:
                return result["dgtd"].attrs["integration_dt"]
            np.testing.assert_allclose(result.attrs["dt"], 8 * dt, atol=0)
            if stop:
                assert result["dgtd/convergence"].attrs["eligible_after_s"] > 1200 * dt
            return result["rxs/rx1/Ez"][:]

    dt = run("clock")
    full = run("full", dt)
    stopped = run("stopped", dt, stop=True)
    assert 150 < np.argmax(abs(full)) < len(stopped)
    np.testing.assert_allclose(stopped, full[:len(stopped)])


@pytest.mark.integration
@pytest.mark.parametrize("kind,path", [
    (g.VoltageSource, "ports/port1"),
    (g.TransmissionLine, "tls/tl1"),
])
@pytest.mark.parametrize("device", DEVICES)
def test_gated_absorption_uses_applied_terminal_voltage(short_tet, tmp_path, kind, path, request, device):
    from tests.dgtd.test_native_absorption import _scene

    scene = _scene(short_tet)
    scene.add(kind(
        gap="free_space", polarisation="z", resistance=500, waveform_id="pulse", start=1e-15, stop=3e-15
    ))
    args = dict(frequencies=0.55e9, waveform_id="pulse", tags="free_space")
    scene.add(g.SAR(**args, id="raw"))
    scene.add(g.Radiometry(**args, id="taper", window="hann"))
    _run(scene, tmp_path / "gate", request=request, device=device)
    with h5py.File(tmp_path / "gate.h5") as h:
        assert not h[f"{path}/Vgenerator"][:].any()
        trace = h[f"{path}/Vgenerator_applied"]
        dt = trace.attrs["SampleInterval"]
        assert trace[0] > 0 and not trace[1:].any()
        raw = dt * trace[0] * np.exp(-1j * np.pi * 0.55e9 * dt)
        taper = np.hanning(2 * len(trace) + 1)[1]
        for output, expected in (("sar/raw", raw), ("radiometry/taper", taper * raw)):
            assert h[f"{output}/valid"][0]
            np.testing.assert_allclose(h[f"{output}/source_spectrum"][0], expected, rtol=1e-12)


@pytest.mark.integration
def test_ab_absorption_all_output_phases(short_tet, tmp_path):
    frequency = 0.3e9

    def run(name, levels, dt=None, onset=24.25):
        scene = g.Scene()
        scene.add(g.OMPThreads(1))
        scene.add(g.TimeWindow(iterations=64 // (1 << (levels - 1)) + 1))
        region = g.DGTDDomain()
        scene.add(region)
        region.add(g.GmshGeometry(short_tet, length_scale=1e-3, materials={"free_space": "load"}))
        region.add(g.Material(id="load", er=2.5, se=0.2, mr=1, sm=0))
        region.add(g.MaterialDensity(material_ids="load", density=800))
        region.add(g.DGTDSolver(field_order=1, time_integrator="lts-ab3", lts_levels=levels))
        if dt:
            for phase in range(8):
                start = (onset + phase) * dt
                key = f"pulse{phase}"
                region.add(g.Waveform(wave_type="impulse", amp=1, freq=1e9, id=key))
                region.add(g.HertzianDipole(POINT, "z", key, start=start, stop=start + 2 * dt))
                region.add(g.SAR(
                    id=key, waveform_id=key, tags="free_space", frequencies=frequency,
                    normalisation="current_moment",
                ))
            region.add(g.Radiometry(
                id="taper", waveform_id="pulse0", tags="free_space", frequencies=frequency,
                window="hann",
            ))
        _run(scene, tmp_path / name)
        with h5py.File(tmp_path / f"{name}.h5") as h:
            if not dt:
                return h["dgtd"].attrs["integration_dt"]
            np.testing.assert_allclose(h.attrs["dt"] * (h.attrs["Iterations"] - 1), 64 * dt)
            for phase in range(8):
                result = h[f"sar/pulse{phase}"]
                assert result["valid"][0]
                assert result["tags/free_space/mass_average_sar"][0] > 0
                times = (np.array([24.5, 25.5]) + phase) * dt
                phases = np.exp(-2j * np.pi * frequency * times)
                expected = dt * (np.array([0.75, 0.25]) @ phases)
                np.testing.assert_allclose(result["source_spectrum"][0], expected, rtol=1e-12)
                if phase == 0:
                    taper = np.hanning(129)[[49, 51]]
                    expected = dt * (np.array([0.75, 0.25]) @ (taper * phases))
                    np.testing.assert_allclose(h["radiometry/taper/source_spectrum"][0], expected)

    dt = run("clock", 1)
    run("uniform", 1, dt)
    run("multilevel", 4, dt)
    with pytest.raises(ValueError, match="no nonzero applied current"):
        run("outside", 4, dt, onset=65.0)


def test_automatic_planar_port_number_skips_explicit_ids():
    from gprMax.dgtd.voltage2d import VoltageTerminals

    op = _pair("TE", "rk4")
    objects = [
        g.VoltageSource(p1=(0.52, 0.2, 0), polarisation="x", resistance=50,
                        waveform_id="pulse", id=name)
        for name in ("port2", None, None)
    ]
    wave = SimpleNamespace(calculate_value=lambda t, dt: 1.0)
    terminals = VoltageTerminals(op, objects, {"pulse": wave}, 0.01, 5)
    terminals.bind(OpenMP(1), np.zeros(op.size), np.zeros(op.size), 0.01)
    assert [p.name for p in terminals.bound] == ["ports/port2", "ports/port1", "ports/port3"]


@pytest.mark.parametrize("network", [False, True])
@pytest.mark.parametrize("gated", [False, True])
def test_applied_pulse_between_samples(tmp_path, network, gated):
    h, steps = 0.001, 17
    dt = h * 8
    op = _box()
    wave = Waveform()
    wave.type, wave.userfunc = "user", lambda t: float(2 * h <= t < 5 * h)
    gate = dict(start=0, stop=steps*dt) if gated else {}
    if network:
        objects = [
            g.RationalNetwork("load", conductance=0.02),
            g.NetworkTerminal(network_id="load", id="feed", polarisation="x", gap="gap"),
            g.NetworkExcitation("feed", "pulse", **gate),
            g.NetworkPort(terminal_id="feed", reference_impedance=50, spectrum_limit="nyquist"),
        ]
    else:
        objects = [g.VoltageSource(gap="gap", polarisation="x", waveform_id="pulse",
                                   resistance=50, id="feed", spectrum_limit="nyquist", **gate)]
    ports = NativePorts(objects, op, OpenMP(1), np.zeros(op.size), np.zeros(op.size),
                        dt, steps, {"pulse": wave}, integration_dt=h, verlet=True)
    port = ports.all[0]
    for i in range(steps):
        ports.sample(i, i*dt)
        if network:
            port.stage(i*dt, 0, 0, 0)
        if i < steps - 1:
            for k in range(i*8, i*8+8):
                if network:
                    port.midpoint_drive(k*h, (k+1)*h)
                else:
                    port.midpoint_voltage((k+0.5)*h, h)
    with h5py.File(tmp_path / "pulse.h5", "w") as root:
        ports.write_hdf5(root)
        group = root["ports/feed"]
        assert not group["Vgenerator"][:].any()
        f = group["frequency"][:]
        applied = group["Vgenerator_applied"][:]
        assert group["source_valid"][:].all()
        ticks = np.arange(len(applied))
        np.testing.assert_allclose(applied, (ticks >= 2) & (ticks < 5))
        times = np.array([2.5, 3.5, 4.5]) * h
        expected = h / 2 * np.exp(-2j * np.pi * f[:, None] * times).sum(axis=1)
        np.testing.assert_allclose(group["Vincident_spectrum"], expected)
        metrics = port_metrics(root, g.NTFFAntennaPorts("f", ["feed"]), f, op=op)
        np.testing.assert_allclose(metrics.incident_voltage_per_port[0], expected, atol=1e-15)
        if network:
            np.testing.assert_allclose(port.result.generator_spectrum, 2 * expected)
            chunks = port.spectrum(f, dt, 0, 2) + port.spectrum(f, dt, 2, steps)
            np.testing.assert_allclose(chunks[:, 1], -2*expected / 50, atol=1e-15)


@pytest.mark.parametrize("ticks", [1, 8])
@pytest.mark.parametrize("wave_type", ["impulse", "user"])
def test_hard_voltage_reaction_preserves_charge(ticks, wave_type):
    op = _box()
    h = 1e-12
    wave = Waveform()
    wave.type, wave.freq, wave.userfunc = wave_type, 1e9, lambda t: float(t < h)
    obj = g.VoltageSource(gap="gap", polarisation="x", waveform_id="pulse", resistance=0)
    rhs = np.zeros(op.size)
    ports = NativePorts([obj], op, OpenMP(1), np.zeros(op.size), rhs,
                        ticks*h, 4, {"pulse": wave}, integration_dt=h, verlet=ticks > 1)
    port = ports.hard[0]
    port.beta = 1e12  # A one-picofarad constraint with zero free field rate.
    for i in range(4):
        rhs.fill(0.)
        ports.sample(i, i*ticks*h)
        port.stage(i*ticks*h)
    current = port.constraint_current(0, 4)
    np.testing.assert_allclose(current, [0, -1/ticks, 0, 0])
    assert np.sum(current)*ticks*h == pytest.approx(-1e-12, abs=1e-25)
