"""Standalone DG loads and their monitors share the integration clock."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd import standalone2d
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.evolution2d import Evolution2D
from gprMax.dgtd.stepping2d import PlanarStepper
from gprMax.waveforms import Waveform
from tests.dgtd.test_dgtd_api import short_tet as short_tet
from tests.dgtd.test_native_studies import POINT, _run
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
