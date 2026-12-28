"""Numerical comparisons for the resident DGTD diagnostics and far fields."""

from types import SimpleNamespace

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.metal import Metal
from gprMax.dgtd.metal_observations import SurfaceSpectrum
from gprMax.dgtd.native_ntff import NativeNTFF
from gprMax.dgtd.native_ports import _History
from gprMax.dgtd.refinement import Pilot
from gprMax.dgtd.traces2d import LineDFT
from gprMax.ntff.conventions import engineering_dft
from gprMax.ntff.equivalent_currents import evaluate_love_currents
from tests.dgtd.test_curved_maxwell import _mesh
from tests.dgtd.test_dgtd_native_ntff import cube

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.mark.parametrize("indicator", ["gradient", "divergence"])
def test_metal_mixed_pilot(metal_dgtd_device, indicator):
    op = _mesh(1, 3)
    backend = Metal.standalone(op, metal_dgtd_device)
    policy = g.DGTDMeshRefinement(indicator=indicator)
    cpu, gpu = (Pilot(policy, op, 4, 0.1) for _ in range(2))
    rng = np.random.default_rng(28)
    for i in range(4):
        values = rng.standard_normal((op.k, op.n, 6)).astype(np.float32)
        cpu.sample(values, i)
        gpu.sample(backend.buffer(values).reshape(values.shape), i)
    cells, scores = cpu.marks(1)
    actual_cells, actual_scores = gpu.marks(1)
    np.testing.assert_array_equal(actual_cells, cells)
    np.testing.assert_allclose(actual_scores, scores, rtol=2e-6)


def test_metal_uniform_gradient_skips_refinement(metal_dgtd_device):
    lengths = np.array([0.3, 0.03, 0.06, 0.12, 0.13, 0.1])
    op = SimpleNamespace(
        k=len(lengths),
        n=4,
        nf=3,
        physical_count=len(lengths),
        inverse=np.eye(3) / lengths[:, None, None],
    )
    backend = Metal.standalone(op, metal_dgtd_device)
    values = np.zeros((len(lengths), 4, 6))
    values[:, 1, 0] = lengths
    pilot = Pilot(g.DGTDMeshRefinement(indicator="gradient"), op, 1, 0.1)
    pilot.sample(backend.buffer(values), 0)
    assert pilot.marks(0.25)[0].size == 0


def test_metal_snapshot_and_excluded_points(metal_dgtd_device):
    op = _mesh(3, 3)
    backend = Metal.standalone(op, metal_dgtd_device)
    rng = np.random.default_rng(283)
    fields = rng.standard_normal((op.k, op.n, 6))
    cells = np.array([2, 1, -1, 0])
    weights = rng.standard_normal((len(cells), op.n))
    components = [5, 0, 3]
    expected = np.einsum("ij,ijc->ci", weights, fields[cells])[components]
    expected[:, 2] = np.nan
    actual = backend.buffer(fields).interpolate_snapshot(cells, weights, components)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    assert backend.buffer(cells[:0]).get().shape == (0,)


def test_metal_dft_cancellation(metal_dgtd_device):
    """Small samples below one ulp must survive cancellation of two large pulses."""
    backend = Metal.standalone(_mesh(1, 2), metal_dgtd_device)
    dft = SurfaceSpectrum(backend, np.array([0], np.int32), 1)
    weight = np.array([1 - 1j])
    for value, repeat in [(1, 1), (2.0**-26, 128), (-1, 1)]:
        fields = backend.buffer(np.array([value], np.float32))
        for _ in range(repeat):
            dft.record(fields, weight)
    np.testing.assert_array_equal(dft.sums.get().view(np.complex64), weight * 2.0**-19)


@pytest.mark.parametrize("forward_only", [False, True])
def test_metal_line_spectra(metal_dgtd_device, forward_only, monkeypatch):
    """Discontinuous edge values, a partial frequency tile and a mid-run checkpoint."""
    backend = Metal.standalone(_mesh(1, 2), metal_dgtd_device)
    ids = np.array([[[0, 2, 1], [2, 4, 5]], [[8, 7, 6], [9, 7, 10]]])
    if forward_only:
        ids = ids[1:]
    data = np.random.default_rng(18).standard_normal((9, 11, 3)).astype(np.float32)
    phase = np.exp(-2j * np.pi * np.outer(np.arange(len(data)), np.linspace(0, 0.5, 67)))
    weights = np.hanning(len(data))[:, None] * phase
    dft = LineDFT(ids, weights.shape[1])
    assert not dft.bind_device(data[0])
    storage = backend.zeros(data[0].size + 2)
    state = storage[1:-1]
    monkeypatch.setattr(state, "get", lambda: pytest.fail("Full volume readback"))
    assert dft.bind_device(state)
    for i, fields in enumerate(data):
        storage.set(np.r_[np.nan, fields.ravel(), np.nan])
        dft.sample(None, weights[i])
        if i == 3:
            checkpoint = dft.spectrum()
    traces = data[:, ids].mean(axis=1, dtype=float)
    for count, actual in ((4, checkpoint), (len(data), dft.spectrum())):
        expected = np.einsum("tf,teqc->feqc", weights[:count], traces[:count])
        np.testing.assert_allclose(actual, expected, atol=7e-7, rtol=2e-6)


def test_metal_port_spectrum_with_time_offset(metal_dgtd_device, monkeypatch):
    """Late convergence blocks and partial final tiles retain absolute phase."""
    backend = Metal.standalone(_mesh(1, 2), metal_dgtd_device)
    start, stop, dt = 19317, 21407, 0.25e-12
    frequencies = np.array([0, 8.2e9, 51.33e9, 1.27e12, 0.5 / dt])
    values = np.random.default_rng(18).normal(size=(stop + 10, 5)).astype(np.float32)
    history = _History(backend, backend.zeros(5), len(values))
    history.history.set(values)
    monkeypatch.setattr(history, "read", lambda *args: pytest.fail("Full history readback"))
    actual = history.spectrum(frequencies, dt, start, stop)
    expected = engineering_dft(values[start:stop].astype(float), frequencies, dt, time_offset=start * dt)
    np.testing.assert_allclose(actual, expected, atol=1e-6 * np.abs(expected).max(), rtol=2e-6)


def test_metal_radiation_tiles(metal_dgtd_device):
    op = cube()
    op.k, op.nf = op.physical_count, op.ref.faces.shape[1]
    backend = Metal.standalone(op, metal_dgtd_device)
    objects = [
        g.NTFFSurface(p1=(0.11, 0.18, 0.07), p2=(0.91, 0.89, 0.87), id="box"),
        g.NTFFFrequencyTransform("box", "s", [0, 0.35, 2.5, 8.3]),
    ]
    cpu, gpu = (NativeNTFF(op, objects, 0.02, 12) for _ in range(2))
    rng = np.random.default_rng(23)
    for i in range(12):
        fields = rng.standard_normal(op.k * op.n * 6).astype(np.float32)
        cpu.record(fields, 0.02 * i)
        gpu.record(backend.buffer(fields), 0.02 * i)
    monitor = gpu.monitors["s"]
    # Split every weight between two identical patches to cross a tile boundary.
    for key in ("xyz", "normals", "area", "basis", "rows"):
        setattr(monitor, key, np.repeat(getattr(monitor, key), 2, axis=0))
    monitor.area *= 0.5
    assert len(monitor.xyz) > 1024
    rays = rng.standard_normal((137, 3))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    expected = evaluate_love_currents(
        cpu.monitors["s"].currents(),
        monitor.frequencies,
        rays,
        origin=monitor.origin,
        wave_speed=monitor.speed,
        impedance=monitor.impedance,
    )
    actual = monitor.total.evaluate(monitor, rays)
    np.testing.assert_allclose(actual, expected, atol=5e-6 * np.abs(expected).max(), rtol=5e-6)


@pytest.mark.parametrize("family,extension", [("TM", ".h5"), ("TE", ".vtkhdf")])
def test_metal_planar_snapshot(tmp_path, metal_dgtd_device, monkeypatch, family, extension):
    """Interpolate only the requested image, including points beyond the triangle mesh."""
    import h5py

    from gprMax.dgtd.monitors2d import FieldMonitors2D
    from tests.dgtd.test_standalone2d import _pair

    op = _pair(family, "ab3")
    backend = Metal.standalone(op, metal_dgtd_device)
    names = ["Hz", "Hy", "Ex", "Ez", "Hx", "Ey"]
    snap = g.Snapshot(
        p1=(-0.25, 0, 0), p2=(1.25, 1, np.inf), dl=(0.25, 0.25, 0),
        iterations=1, filename="plane", fileext=extension, outputs=names,
    )
    probes = FieldMonitors2D(op, [snap], 0.1, 2, tmp_path)
    u, v = op.uv.transpose(2, 0, 1)
    fields = (1 + u + 2 * v)[..., None] * np.array([1, 2, 3])
    # A standalone solve stores PML and material histories after the fields.
    resident = backend.buffer(np.r_[fields.ravel(), np.full(13, np.nan)])
    monkeypatch.setattr(resident, "get", lambda: pytest.fail("Full volume readback"))
    probes.bind_device(backend, resident)
    assert probes.device_snapshots
    probes.sample(None, 1)

    x = -0.25 + (np.arange(6)[:, None] + 0.5) * 0.25
    y = (np.arange(4)[None, :] + 0.5) * 0.25
    with h5py.File(tmp_path / ("plane" + extension)) as h:
        group = h if extension == ".h5" else h["VTKHDF/CellData"]
        assert set(group) == set(names)
        for name in names:
            scale = op.components.index(name) + 1 if name in op.components else 0
            expected = scale * (1 + x + 2 * y)
            expected[[0, -1]] = np.nan
            image = group[name][:]
            if extension == ".vtkhdf":
                image = image.T
            np.testing.assert_allclose(image, expected[..., None], atol=1e-6)
