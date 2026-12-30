"""Standalone DG loads and their monitors share the integration clock."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd import standalone2d
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.convergence import _drive_end
from gprMax.dgtd.distributed import _load_rows
from gprMax.dgtd.evolution2d import Evolution2D
from gprMax.dgtd.monitors2d import LineSources
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.rk4 import RK_C
from gprMax.dgtd.stepping2d import PlanarStepper
from gprMax.waveforms import Waveform
from tests.dgtd.test_dgtd_api import short_tet as short_tet
from tests.dgtd.test_dgtd_native_ports import _box
from tests.dgtd.test_native_studies import ALT, POINT, _run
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
                energy_tolerance=0.5, dft_tolerance=0.5,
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
        target = t + RK_C[2] * h + 0.001 * h  # only the RK slope sees it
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
        if source == "terminal":
            region.add(g.VoltageSource(POINT, "z", 500, "late"))
        elif source == "network":
            region.add(g.RationalNetwork("load", conductance=0.002))
            region.add(g.NetworkTerminal(POINT, "z", "load", "feed"))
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
