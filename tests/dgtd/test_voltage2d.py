"""Two-dimensional hard and resistive voltage drives."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g

pytestmark = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def _scene(family, resistance, method, *, group=True):
    model = g.Scene()
    model.add(g.TimeWindow(time=0.7e-9))
    model.add(g.DomainMode(mode=family))
    model.add(g.OMPThreads(n=1))
    domain = g.DGTDDomain((0, 0, 0), (0.06, 0.05, np.inf))
    model.add(domain)
    domain.add(g.DGTDMesh(max_frequency=3e9, geometry_order=2))
    domain.add(g.DGTDSolver(field_order=2, time_integrator=method))
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
    p = "z" if family == "TM" else "y"
    if group:
        domain.add(
            g.Box(
                p1=(0.01, 0.01, 0),
                p2=(0.03, 0.025, np.inf),
                material_id="free_space",
                tag="feed_gap",
            )
        )
    terminal = g.VoltageSource(
        (0.021, 0.019, np.inf), p, resistance, "pulse", id="feed", gap="feed_gap" if group else None
    )
    domain.add(terminal)
    domain.add(g.Rx(p1=(0.04, 0.022, np.inf), outputs=["E" + p]))
    return model


@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
@pytest.mark.parametrize("resistance", [0, 50])
def test_terminal_output(tmp_path, family, method, resistance):
    model = _scene(family, resistance, method, group=method != "ab3")
    g.run(scenes=[model], outputfile=tmp_path / "source", log_level=40, hide_progress_bars=True)
    with h5py.File(tmp_path / "source.h5") as h:
        feed = h["ports/feed"]
        if method != "ab3":
            assert feed.attrs["GapArea_m2"] == pytest.approx(0.02 * 0.015)
            assert feed.attrs["GapLength"] == pytest.approx(1.0 if family == "TM" else 0.015)
        v, vg, i = (feed[key][:] for key in ("Vtotal", "Vgenerator", "Itotal"))
        assert np.linalg.norm(i) > 0 and np.linalg.norm(v) > 0
        assert np.linalg.norm(h["rxs/rx1/E" + ("z" if family == "TM" else "y")][:]) > 0
        if resistance:
            np.testing.assert_allclose(v + resistance * i, vg, atol=1e-12)
        else:
            np.testing.assert_allclose(v, vg, atol=1e-12)
            np.testing.assert_array_equal(feed["time_current"][:], feed["time"][:])


def _patch(tmp_path, name, resistance, *, gpu=None):
    scene = g.Scene()
    scene.add(g.DomainMode(mode="TE"))
    scene.add(g.Domain(p1=(0.12, 0.12, np.inf)))
    scene.add(g.Discretisation(p1=(0.005,) * 3))
    scene.add(g.PMLThickness(thickness=3))
    scene.add(g.TimeWindow(iterations=100))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="drive"))
    patch = g.SubGridDGTD((0.04, 0.04, 0), (0.08, 0.08, np.inf))
    patch.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, geometry_order=1))
    patch.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
    patch.add(g.Rx(p1=(0.066, 0.061, np.inf), outputs=["Hz"]))
    if resistance is not None:
        patch.add(g.VoltageSource((0.057, 0.058, np.inf), "y", resistance, "drive", id="feed"))
    else:
        for y in (0.045, 0.070):
            patch.add(g.Box(p1=(0.047, y, 0), p2=(0.073, y + 0.005, np.inf), material_id="pec"))
        patch.add(g.EigenmodeBand(id="band", fmin=0.5e9, fmax=11.5e9, points=3))
        patch.add(
            g.EigenmodePort(
                port=1, p1=(0.055, 0.05, np.inf), p2=(0.055, 0.07, np.inf), direction="+", modes=1
            )
        )
        patch.add(
            g.VirtualWaveguide(port=1, length_cells=17, pml_cells=9, source_clearance_cells=3)
        )
        patch.add(g.EigenmodeExcitation(port=1, mode=1, waveform="drive"))
    scene.add(patch)
    g.run(
        scenes=[scene],
        outputfile=tmp_path / name,
        gpu=gpu,
        cpu_precision="double",
        gpu_precision="double",
        log_level=40,
        hide_progress_bars=True,
    )
    with h5py.File(tmp_path / f"{name}.h5") as h:
        fields = h["dgtd/rxs/rx1/Hz"][:]
        assert np.isfinite(fields).all() and np.linalg.norm(fields) > 0
        if resistance is not None:
            feed = h["dgtd/ports/feed"]
            v, vg, i = (feed[key][:] for key in ("Vtotal", "Vgenerator", "Itotal"))
            assert np.linalg.norm(i) > 0
            if resistance:
                np.testing.assert_allclose(v + resistance * i, vg, atol=1e-12)
            else:
                np.testing.assert_allclose(v, vg, atol=1e-12)
                assert feed["time_current"][0] > 0
        else:
            assert "dgtd/virtual_guides/port1" in h
            assert h["dgtd/eigenmode_ports/port1"].attrs["Termination"] == "VirtualWaveguide"
        return fields


@pytest.mark.parametrize("resistance", [0, 50, None])
def test_coupled_terminals(tmp_path, resistance):
    _patch(tmp_path, "patch", resistance)


@pytest.mark.gpu
@pytest.mark.parametrize("resistance", [0, 50, None])
def test_coupled_cuda(tmp_path, gpu_device, resistance):
    cpu = _patch(tmp_path, "cpu", resistance)
    gpu = _patch(tmp_path, "cuda", resistance, gpu=[gpu_device])
    np.testing.assert_allclose(gpu, cpu, atol=1e-10 * abs(cpu).max(), rtol=1e-8)


@pytest.mark.parametrize("mode, polarisation, length", [("TM", "z", 1.0), ("TE", "y", 0.25)])
def test_reciprocity_and_isolated_rc(mode, polarisation, length):
    """Power balance and the exact source-only evolution on one triangle."""
    from types import SimpleNamespace

    from gprMax.dgtd.backends import OpenMP
    from gprMax.dgtd.voltage2d import VoltageTerminals
    from gprMax.impedance_surfaces import SurfaceImpedanceModel
    from tests.dgtd.test_impedance2d import _guide

    op = _guide(mode, "rk4", SurfaceImpedanceModel("wall", D=0), cells=4)
    amplitude, h, resistance = 2.0, 0.25, 0.1
    src = g.VoltageSource((0.047, 0.093, np.inf), polarisation, resistance, "dc")
    wave = SimpleNamespace(calculate_value=lambda time, step: amplitude)
    terms = VoltageTerminals(op, [src], {"dc": wave}, h, 2)
    state, rhs = np.zeros(op.size), np.zeros(op.size)
    terms.bind(OpenMP(1), state, rhs, h)
    port = terms.bound[0]
    assert port.length == pytest.approx(length)
    capacitance = 0.5 * (0.25**2 / 2) / length**2
    assert port.beta == pytest.approx(1 / capacitance)

    # M_e lift = V^T, so the power done by any applied current is V I.
    response = port.lift.toarray().reshape(op.k, op.n, 3)
    weighted = op.mass @ response / op.inverse_mass[:, None, :]
    np.testing.assert_allclose(weighted.ravel(), port.voltage_row.toarray().ravel(), atol=1e-13)
    terms.relax(h / 4)
    terms.relax(3 * h / 4)
    voltage = (port.voltage_row @ state)[0]
    exact = amplitude * (1 - np.exp(-h / (resistance * capacitance)))
    assert voltage == pytest.approx(exact, rel=1e-12)
    assert op.energy(state.reshape(op.k, op.n, 3)) == pytest.approx(0.5 * capacitance * exact**2)
