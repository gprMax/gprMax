"""Planar CUDA loads and observers, including mixed fields and compact hp rows."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from gprMax.dgtd.cuda2d import FieldView, IncidentLoads
from gprMax.dgtd.incident_profile import IncidentProfile
from gprMax.dgtd.ports2d import LinePort, Ports2D
from gprMax.dgtd.refinement2d import Pilot2D
from gprMax.dgtd.traces2d import LineDFT
from gprMax.dgtd.waves2d import PlaneWave2D, Waves2D
from tests.dgtd.test_hp_planar import _system
from tests.dgtd.test_standalone2d import _pair

pytestmark = pytest.mark.gpu


@pytest.fixture
def cuda(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    from gprMax import config
    from gprMax.dgtd.backends import CUDA

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w", "-DDG_MIXED"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))
        yield CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
    finally:
        context.pop()
        context.detach()


@contextmanager
def _resident():
    """No synchronous host upload or download while accumulating or injecting."""
    from pycuda.gpuarray import GPUArray

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected transfer in a planar CUDA time step")

    with pytest.MonkeyPatch.context() as patch:
        for name in ("set", "get"):
            patch.setattr(GPUArray, name, unexpected)
        yield


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("limits", [1, 2])
def test_edge_spectrum(cuda, dtype, limits):
    """Include a partial 64-bin tile, a checkpoint and both sides of a DG cut."""
    ids = np.array([[[0, 2, 1], [2, 4, 5]], [[8, 7, 6], [9, 7, 10]]])[:limits]
    host, device = (LineDFT(ids, 65) for _ in range(2))
    rng = np.random.default_rng(29)
    state = cuda.zeros(33).astype(dtype)
    assert device.bind_device(state)
    for i in range(5):
        values = rng.standard_normal(33).astype(dtype)
        weights = rng.normal(size=65) + 1j * rng.normal(size=65)
        state.set(values)
        host.sample(values.astype(float), weights)
        with _resident():
            device.sample(None, weights)
        if i in (2, 4):
            np.testing.assert_allclose(device.spectrum(), host.spectrum(), atol=1e-14)


@pytest.mark.parametrize("family,dtype", [("TM", np.float32), ("TE", np.float64)])
@pytest.mark.parametrize("indicator", ["gradient", "divergence"])
def test_pilot(cuda, family, dtype, indicator):
    op = _pair(family, "rk4", p=1)
    op.inverse_mass[:] = [[2, 3, 4], [5, 7, 11]]
    policy = SimpleNamespace(indicator=indicator)
    host, device = (Pilot2D(op, policy, steps=3) for _ in range(2))
    state = cuda.buffer(np.zeros(op.size, dtype))
    assert device.bind_device(state, cuda)
    for i in range(3):
        fields = np.random.default_rng(i).normal(size=op.size).astype(dtype)
        host.sample(fields)
        state.set(fields)
        if i < 2:
            with _resident():
                device.sample(None)
        else:
            device.sample(None)
    assert device.device_sample is None
    np.testing.assert_allclose(device.scores, host.scores, rtol=1e-14)
    invalid = Pilot2D(op, policy, steps=1)
    invalid.bind_device(state, cuda)
    fields[:] = np.nan
    state.set(fields)
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        invalid.sample(None)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("compact", [False, True])
def test_snapshot_and_energy(cuda, dtype, compact):
    op = _pair("TE", "rk4", p=2)
    prolong = _system(op, [2, 1]).space.prolong if compact else None
    op.inverse_mass[:] = [[2, 3, 4], [5, 7, 11]]
    op.mass[1] *= 1.75
    rng = np.random.default_rng(79)
    n = prolong.shape[1] if compact else op.size
    raw = rng.normal(size=n).astype(dtype)
    fields = (prolong @ raw if compact else raw.astype(float)).reshape(op.k, op.n, 3)
    state = cuda.buffer(np.r_[raw, dtype(np.nan)])
    view = FieldView(cuda, state, prolong)
    np.testing.assert_allclose(view.bind_energy(op)(None), op.energy(fields), rtol=1e-14)
    cells = np.array([0, 1, -1, 0])
    weights = rng.normal(size=(len(cells), op.n))
    snapshot = view.interpolate_snapshot(cells, weights, [1, -1, 0], stride=3)
    expected = np.einsum("ij,ijc->ci", weights, fields[cells])[[1, 2, 0]]
    expected[1] = 0
    expected[:, 2] = np.nan
    np.testing.assert_allclose(snapshot, expected, atol=1e-14)


@pytest.mark.parametrize("profiled", [False, True])
@pytest.mark.parametrize("method", ["verlet", "lts-ab3", "hp"])
def test_incident_loads(cuda, profiled, method):
    """A port and a gated wave overlap on the same rows and contour corners."""
    op = _pair("TE", "verlet" if method == "verlet" else "lts-ab3")
    restriction = _system(op, [2, 1]).space.restrict if method == "hp" else None
    op.inverse_mass[:] = [[2, 3, 4], [5, 7, 11]]
    rng = np.random.default_rng(19)
    wave = PlaneWave2D.__new__(PlaneWave2D)
    wave.field = np.array([0.2, -0.8, 0.5])
    wave.dt, wave.start, wave.stop = 1.0, 0.5, 4.25
    wave.table = rng.standard_normal(8)
    wave.profile = None
    if profiled:
        profile = wave.profile = IncidentProfile.__new__(IncidentProfile)
        profile.rows, profile.dt = np.arange(3), wave.dt
        profile.trace = rng.normal(size=(8, 3, 2))
        profile.arrival = np.array([0.25, 0.75, 1.25])
        wave.components = np.array([0, 0, 1])
    wave.lifts = [
        (np.array(dofs), csr_matrix(rng.normal(size=(4, 6))),
         np.array([[i, i + 1]]) if profiled else np.array([[0.25, 0.75]]))
        for i, dofs in enumerate(([0, 3, 8, 10], [3, 8, 20, 29]))
    ]
    waves = Waves2D.__new__(Waves2D)
    waves.waves = [wave]
    port = LinePort.__new__(LinePort)
    port.dt = 1.0
    port.dofs = np.array([0, 3, 8, 18, 20, 31])
    port.drive_signals = rng.normal(size=(3, 6))
    port.drive_basis = rng.normal(size=(3, len(port.dofs)))
    ports = Ports2D.__new__(Ports2D)
    ports.modal = [port]
    ids = np.array([0, 3, 10, 18, 20, 23, 26])
    active = np.isin(np.arange(op.size), ids)
    options = dict(active=active, step=0.5) if method == "verlet" else dict(ids=ids)
    rhs = cuda.zeros(op.size if method == "verlet" else len(ids))
    inject = IncidentLoads(cuda, op, (ports, waves), restriction).bind(rhs, **options)
    for time in (0.125, 0.625, 1.125, 2.5, 4.875, 5.75, 6.5, 8.125):
        fields = np.zeros((op.k, op.n, 3))
        ports.add(fields, time)
        if method == "verlet":
            waves.add_interval(fields, time, 0.5)
        else:
            waves.add(fields, time)
        expected = (fields * op.inverse_mass[:, None, :]).ravel()
        if restriction is not None:
            expected = restriction @ expected
        expected = expected * active if method == "verlet" else expected[ids]
        rhs.set(np.ones(rhs.size))
        with _resident():
            inject(time)
        np.testing.assert_allclose(rhs.get(), 1 + expected, rtol=2e-14, atol=2e-14)
