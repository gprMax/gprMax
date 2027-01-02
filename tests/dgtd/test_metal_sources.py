"""Native source, terminal and modal-port parity on an Apple GPU."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.metal import Metal
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.plane_wave import PlaneWave
from gprMax.dgtd.verlet import VerletTerminals
from tests.dgtd.test_dgtd_api import _run_coupled
from tests.dgtd.test_dgtd_native_ports import _box
from tests.dgtd.test_dgtd_vector_modes import _modal_transient, _second_mode_guide
from tests.dgtd.test_plane_wave import operator, source

pytestmark = pytest.mark.gpu


def _compare(actual, expected, tolerance=2e-5):
    peak = np.max(np.abs(expected))
    assert peak > 0
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance * peak)


def test_resistive_network_without_poles(metal_dgtd_device):
    """Check the instantaneous and implicit currents of an initially open gap."""
    op = _box()
    backend = Metal.standalone(op, metal_dgtd_device)
    state, rhs = backend.zeros(op.size), backend.zeros(op.size)
    dt = 0.025
    objects = [
        g.RationalNetwork("load", conductance=1),
        g.NetworkTerminal(polarisation="x", network_id="load", id="feed", gap="gap"),
        g.NetworkExcitation("feed", "dc"),
        g.NetworkPort("feed"),
    ]
    waves = {"dc": SimpleNamespace(calculate_value=lambda t, dt: 2.0)}
    ports = NativePorts(objects, op, backend, state, rhs, dt, 2, waves, verlet=True)
    gap = ports.networks[0]
    terminals = VerletTerminals(ports, dt)
    terminals.bind(backend, state, rhs)
    ports.sample(0, 0.0)
    terminals.sample(0.0, ())
    history = gap.record.read(stop=1)
    rhs.get().fill(0.0)
    terminals.step()
    np.testing.assert_allclose(gap.current.get(), -2 / (1 + 0.5 * dt * gap.beta), rtol=1e-6)
    # Saved traces are independent of the reusable Metal allocation.
    gap.record.history.get().fill(0.0)
    np.testing.assert_allclose(history, -2.0)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_retarded_plane_wave_knots_and_gates(tmp_path, metal_dgtd_device):
    """Check both point samples and clipped interval means on an oblique sheet."""
    op, _ = operator(tmp_path)
    obj = source(m_vec=(1, -2, 3), start=0.25, stop=1.73)
    waves = {"ramp": SimpleNamespace(calculate_value=lambda t, dt: 0.3 + np.sin(7 * t))}
    dt = 0.0625
    cpu, gpu = OpenMP(1), Metal.standalone(op, metal_dgtd_device)
    expected, actual = cpu.zeros(op.size), gpu.zeros(op.size)
    reference = PlaneWave(obj, op, cpu, expected, waves, dt, 4.0, ())
    incident = PlaneWave(obj, op, gpu, actual, waves, dt, 4.0, ())
    for t, step in [(0.22, dt), (0.85, 0.0), (1.0, dt / 2), (1.72, dt), (2.0, 0.0)]:
        expected.fill(0)
        actual.get().fill(0)
        reference.stage(t, step)
        incident.stage(t, step)
        _compare(actual.get(), expected)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize(
    "drive,method",
    [("voltage", "verlet"), ("line", "lts-verlet"), ("hard", "verlet"), ("network", "lts-verlet")],
)
@pytest.mark.parametrize("segment", [False, True], ids=["point", "segment"])
def test_native_drive_yee_exchange(tmp_path, metal_dgtd_device, drive, method, segment):
    """A changing DG source must reach both the Yee receiver and the DG far field."""
    expected = _run_coupled(tmp_path, drive, method=method, segment=segment)
    actual = _run_coupled(
        tmp_path, drive, method=method, metal=True, precision="single", segment=segment
    )
    for observed, reference in zip(actual, expected):
        _compare(observed, reference)


@pytest.mark.integration
@pytest.mark.parametrize("virtual", [False, True])
def test_modal_launch_and_backing(tmp_path, metal_dgtd_device, virtual):
    op, objects, *_ = _second_mode_guide(virtual)
    traces = []
    gpu = Metal.standalone(op, metal_dgtd_device)
    for backend, filename in ((OpenMP(1), "cpu.h5"), (gpu, "gpu.h5")):
        path = tmp_path / filename
        fields = _modal_transient(backend, path, op, objects, "lts-ab3")
        with h5py.File(path) as h5:
            traces.append((fields, h5["eigenmode_ports/port1/S"][:]))
    for actual, expected in zip(traces[1], traces[0]):
        _compare(actual, expected)
