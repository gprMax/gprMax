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


@pytest.mark.gpu
@pytest.mark.parametrize("bins", [1, 64, 65, 67])
def test_surface(cuda, bins, monkeypatch):
    import gprMax as g
    from gprMax.dgtd.native_ntff import NativeNTFF
    from tests.dgtd.test_dgtd_native_ntff import cube
    from gprMax.ntff.equivalent_currents import evaluate_love_currents

    op = cube()
    objects = [
        g.NTFFSurface(p1=(0.11, 0.18, 0.07), p2=(0.91, 0.89, 0.87), id="box"),
        g.NTFFFrequencyTransform("box", "s", np.linspace(0, 8.3, bins), save_surface_dft=False),
    ]
    cpu, gpu = (NativeNTFF(op, objects, 0.02, 6) for _ in range(2))
    mon = gpu.monitors["s"]
    rng = np.random.default_rng(33)
    for key in ("xyz", "normals", "area", "basis", "rows"):
        setattr(mon, key, np.repeat(getattr(mon, key), 2, axis=0))
    mon.area *= 0.5
    assert len(mon.xyz) > 1024
    rays = rng.normal(size=(13, 3))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    old = None
    for i, scale in enumerate([0.0, 1.0, -0.5, 1.0e-8]):
        u = scale * rng.normal(size=op.physical_count * op.n * 6)
        cpu.record(u, 0.02 * i)
        gpu.record(cuda.buffer(u), 0.02 * i)
        if i == 0:
            monkeypatch.setattr(
                mon.total.sums, "get", lambda *a, **k: pytest.fail("nodal transfer")
            )
            if bins == 65:
                mon.total.capacity = 1024
        ref = cpu.monitors["s"].currents()
        stats, first = mon.total.norms(mon)
        assert first == (i == 0)
        for j, key in enumerate(("electric_current", "magnetic_current")):
            x = getattr(ref, key)
            y = getattr(old, key) if old is not None else x
            for k, z in enumerate([x, y, x - y]):
                norm = np.linalg.norm(
                    (z * np.sqrt(ref.area_weights)[:, None]).reshape(bins, -1), axis=1
                )
                np.testing.assert_allclose(stats[:, j, k], norm, atol=3e-15, rtol=1e-12)
        old = ref
    expected = evaluate_love_currents(
        ref, mon.frequencies, rays, origin=mon.origin, wave_speed=mon.speed, impedance=mon.impedance
    )
    actual = mon.total.evaluate(mon, rays)
    np.testing.assert_allclose(actual, expected, atol=1e-12 * np.max(np.abs(expected)), rtol=1e-11)
    result = mon.currents()
    for key in ("electric_current", "magnetic_current"):
        np.testing.assert_allclose(
            getattr(result, key), np.repeat(getattr(ref, key), 2, axis=1), atol=2e-15
        )
    gpu.record(cuda.buffer(np.full_like(u, np.nan)), 0.08)
    with pytest.raises(FloatingPointError):
        mon.total.evaluate(mon, rays)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.slow
def test_coupled_eigenmode_study_cuda(tmp_path, gpu_device):
    from tests.dgtd.test_probes_and_studies import _coupled_guide

    opts = dict(method="lts-verlet", geometry_only=False, order=1, pair=True)
    expected = _coupled_guide(tmp_path, **opts)
    actual = _coupled_guide(tmp_path, gpu=gpu_device, **opts)
    for observed, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            observed, reference, rtol=1e-8, atol=1e-10 * np.max(abs(reference))
        )


def test_capture_unsupported():
    from gprMax.dgtd.cuda_graph import _capture_supported

    backend = SimpleNamespace(graph_driver=object())
    assert not _capture_supported(backend, 801, "begin")
    assert backend.graph_driver is None
    with pytest.raises(RuntimeError):
        _capture_supported(backend, 700, "end")


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3", "network", "voltage"])
def test_replay_matches_direct(method, tmp_path, gpu_device, monkeypatch):
    import h5py
    from gprMax.dgtd import cuda_graph
    from gprMax.dgtd.runtime import DGTDRuntime
    from tests.dgtd.test_dgtd_api import _run_coupled
    from tests.dgtd.test_mesh_refinement import scene_for, run

    calls = []
    original = cuda_graph.GraphLaunch.__call__
    validate = DGTDRuntime.validate_final_fields
    states = []

    def observe(self):
        calls.append(1)
        return original(self)

    def save(runtime):
        states.extend(
            a.get()
            for a in [runtime.state, runtime.boundary_h, *runtime.histories]
            if a is not None
        )
        validate(runtime)

    monkeypatch.setattr(cuda_graph.GraphLaunch, "__call__", observe)
    monkeypatch.setattr(DGTDRuntime, "validate_final_fields", save)

    def solve(name):
        states.clear()
        path = tmp_path / name
        if method in ("network", "voltage"):
            path.mkdir()
            return [*_run_coupled(path, method, gpu=gpu_device, method="lts-verlet"), *states]
        with h5py.File(run(scene_for(False, method=method), path, gpu=[gpu_device])) as h:
            return [
                h[key][:]
                for key in (
                    "dgtd/final_fields",
                    "rxs/rx1/Ez",
                    "ports/feed/Vtotal",
                    "ports/feed/Itotal",
                )
            ]

    replay = solve("replay")
    assert len(calls) > 2
    calls.clear()
    monkeypatch.setattr(cuda_graph.GraphDriver, "available", classmethod(lambda cls: None))
    direct = solve("direct")
    assert not calls
    for a, b in zip(direct, replay, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.gpu
def test_partial_drive_table(cuda):
    from gprMax.dgtd.cuda_graph import driven

    dst = cuda.zeros(1)
    launch = cuda.ab_kernel(
        "native_port_lift",
        1,
        "PPPPdd",
        cuda.buffer(np.zeros(1, np.int32)),
        cuda.buffer(np.ones(1)),
        dst,
        0,
    )
    graph = driven(cuda, lambda: launch(0.0, 0.0), lambda i: [float(i)], 267)
    assert graph is not None
    for _ in range(267):
        graph()
    graph.close()
    assert dst.get()[0] == sum(range(267))


@pytest.mark.gpu
def test_sparse_projections_and_full_tiers(cuda):
    from scipy.sparse import csr_matrix
    from gprMax.dgtd.lts import _components

    rng = np.random.default_rng(31)
    for rows, width in [(1, 12), (75, 160), (109, 9)]:
        lengths = rng.integers(0, 2 * width, rows)
        lengths[0] = 0 if rows > 1 else width
        ptr = np.r_[0, lengths.cumsum()]
        matrix = csr_matrix(
            (rng.normal(size=ptr[-1]), rng.integers(0, 500, ptr[-1]), ptr), shape=(rows, 500)
        )
        x, bias = rng.normal(size=500), rng.normal(size=rows)
        src, dst = cuda.buffer(x), cuda.zeros(rows)
        for add in (False, True):
            dst.set(bias)
            cuda.matrix(matrix, src, dst, dst if add else None)()
            np.testing.assert_allclose(dst.get(), matrix @ x + (bias if add else 0), atol=1e-12)
    assert "csr_warp" in cuda.functions
    group = np.arange(0, 3200, 2, dtype=np.int32)
    ids = cuda.buffer(_components(group, 60))
    state = [rng.normal(size=3200 * 60) for _ in range(5)]
    a, b = [[cuda.buffer(v) for v in state] for _ in range(2)]
    mean, advance = cuda.ab_tier(SimpleNamespace(n=10), group, *a)
    ref = cuda.ab_kernel("ab_mean", ids.size, "PPPPPii", ids, *b[:4], 1, 0)
    step = cuda.ab_kernel("ab_advance", ids.size, "PPPPPd", ids, *b[:3], b[4])
    for dt in [0.0, 1e-4, 2e-4]:
        mean(0)
        ref()
        advance(dt)
        step(dt)
        for u, v in zip(a, b, strict=True):
            np.testing.assert_array_equal(u.get(), v.get())
