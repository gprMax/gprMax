"""Resident CUDA diagnostics and graph regression checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.native_ports import _History


def test_wide_recording_offset():
    calls = []

    def kernel(name, count, signature, *fixed):
        assert (name, count, signature) == ("native_port_record", 3, "PPQ")
        return calls.append

    backend = SimpleNamespace(zeros=lambda n: object(), ab_kernel=kernel)
    history = _History(backend, np.zeros(3), 2**31)
    for i in (2**31 // 3, 2**31 // 3 + 1):
        history.save(np.int32(i))
    assert calls == [2**31 - 2, 2**31 + 1]


@pytest.fixture
def cuda(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule
    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))
        yield CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
@pytest.mark.parametrize("indicator", ["gradient", "divergence"])
def test_pilot(cuda, indicator):
    from gprMax.dgtd.refinement import Pilot
    from tests.dgtd.test_curved_maxwell import _mesh

    op = _mesh(1, 3)
    cpu, gpu = (Pilot(SimpleNamespace(indicator=indicator), op, 40, 1.0) for _ in range(2))
    bound = gpu.bind(cuda)
    for i in range(40):
        u = np.random.default_rng(i).normal(size=(op.k, 4, 6))
        cpu.sample(u, i)
        bound.sample(cuda.buffer(u).reshape(u.shape), i)
    del bound
    assert gpu.count == 33 and gpu.device_sample is None
    np.testing.assert_allclose(gpu.accumulated, cpu.accumulated, rtol=2e-14)
    np.testing.assert_array_equal(gpu.marks(0.5)[0], cpu.marks(0.5)[0])


@pytest.mark.gpu
def test_selected_interpolation_and_validation(cuda):
    from gprMax.dgtd.cuda_observations import snapshot, finite

    rng = np.random.default_rng(4)
    for n in (4, 10, 20, 35):
        state = rng.normal(size=(5, n, 6))
        fields = cuda.buffer(state)[n * 6 :].reshape((4, n, 6))
        cells = np.array([0, 3, -1, 2])
        w = rng.normal(size=(4, n))
        out = snapshot(cuda, fields, cells, w, [4, 1, 2])
        expected = np.einsum("pn,pnc->pc", w, state[cells + 1])[:, [4, 1, 2]].T
        expected[:, 2] = np.nan
        np.testing.assert_allclose(out, expected, atol=2e-14)
        assert finite(cuda, [fields, None])
        for bad in [np.nan, np.inf, -np.inf]:
            assert not finite(cuda, [fields, cuda.buffer(np.array([1.0, bad]))])


@pytest.mark.gpu
def test_resident_history(cuda, monkeypatch):
    from gprMax.ntff.conventions import engineering_dft
    from gprMax.dgtd.cuda_observations import terminal_spectrum

    rng = np.random.default_rng(27)
    x = rng.normal(size=(1151, 17))
    f = np.linspace(0.0, 1e9, 67)
    dt = 0.13e-9
    h = _History(cuda, cuda.zeros(17), len(x))
    for i, row in enumerate(x):
        h.values.set(row)
        h.save(i)
    np.testing.assert_array_equal(h.read(), x.T)
    monkeypatch.setattr(h, "read", lambda *a: pytest.fail("unexpected raw history"))
    for start, stop in [(17, 17), (747, 1126), (0, 1151)]:
        got = h.spectrum(f, dt, start, stop)
        ref = engineering_dft(x[start:stop], f, dt, time_offset=dt * start) if stop > start else 0
        np.testing.assert_allclose(got, ref, atol=3e-20, rtol=1e-12)
    v = _History(cuda, cuda.zeros(1), len(x))
    v.history.set(x[:, 0].copy())
    for resistance, tl in ((50.0, True), (10.0, False), (0.0, False)):
        drive = x[:, 1].copy()
        drive[:20] = np.nan
        port = SimpleNamespace(
            projection=v,
            R=resistance,
            tl=tl,
            voltage=lambda t: 1.0,
            free=v,
            beta=3.0,
            drive_derivatives=drive,
        )
        current = (
            ((2 if tl else 1) - x[:, 0]) / resistance
            if resistance
            else np.nan_to_num((drive - x[:, 0]) / 3)
        )
        got = terminal_spectrum(port, f, dt, 10, 1150)
        expected = engineering_dft(
            np.column_stack((x[:, 0], current))[10:1150], f, dt, time_offset=10 * dt
        )
        np.testing.assert_allclose(got, expected, atol=3e-20, rtol=1e-12)
