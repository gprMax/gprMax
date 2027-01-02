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
    for invalid in [-1, 2**31]:
        with pytest.raises(IndexError):
            history.save(invalid)

    from gprMax.dgtd.backends import CUDAKernels

    for count in [-1, 2**31]:
        with pytest.raises(ValueError, match="launch count"):
            CUDAKernels(None).ab_kernel("native_port_record", count, "PPQ")


@pytest.fixture
def cuda(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    from gprMax import config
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
    from gprMax.dgtd.cuda_observations import finite, snapshot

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
    from gprMax.dgtd.cuda_observations import terminal_spectrum
    from gprMax.ntff.conventions import engineering_dft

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
    from gprMax.ntff.equivalent_currents import evaluate_love_currents
    from tests.dgtd.test_dgtd_native_ntff import cube

    op = cube((0.11, 0.18, 0.07), (0.91, 0.89, 0.87))
    objects = [
        g.NTFFSurface(p1=(0.11, 0.18, 0.07), p2=(0.91, 0.89, 0.87), id="box"),
        g.NTFFFrequencyTransform("box", "s", np.linspace(0, 8.3, bins), save_surface_dft=False),
    ]
    cpu, gpu = (NativeNTFF(op, objects, 0.02, 6) for _ in range(2))
    mon = gpu.monitors["s"]
    rng = np.random.default_rng(33)
    for key in ("xyz", "normals", "area", "basis", "rows"):
        setattr(mon, key, np.repeat(getattr(mon, key), 4, axis=0))
    mon.area *= 0.25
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
            getattr(result, key), np.repeat(getattr(ref, key), 4, axis=1), atol=2e-15
        )
    gpu.record(cuda.buffer(np.full_like(u, np.nan)), 0.08)
    with pytest.raises(FloatingPointError):
        mon.total.evaluate(mon, rays)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.slow
def test_coupled_eigenmode_study_cuda(tmp_path, gpu_device):
    from tests.dgtd.test_probes_and_studies import _coupled_guide

    opts = {"method": "lts-verlet", "geometry_only": False, "order": 1, "pair": True}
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
    from gprMax.dgtd.bulk import BulkMedia
    from gprMax.dgtd.native_ports import _Lumped
    from gprMax.dgtd.runtime import DGTDRuntime
    from tests.dgtd.test_dgtd_api import _run_coupled
    from tests.dgtd.test_mesh_refinement import run, scene_for

    if cuda_graph.GraphDriver.available() is None:
        pytest.skip("CUDA driver does not provide graph replay")
    calls = []
    original = cuda_graph.GraphLaunch.__call__
    validate = DGTDRuntime.validate_final_fields
    states = []
    # Read the terminal material states before the standalone context is freed.
    bound = []
    bind = BulkMedia.bind

    def track(self, *args, **kwargs):
        media = bind(self, *args, **kwargs)
        bound.extend(media.polarizations)
        return media

    write = _Lumped.write

    def export(port, *args, **kwargs):
        states.extend(aux.get() for aux in bound)
        bound.clear()
        return write(port, *args, **kwargs)

    monkeypatch.setattr(BulkMedia, "bind", track)
    monkeypatch.setattr(_Lumped, "write", export)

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
            traces = _run_coupled(
                path, method, gpu=gpu_device, method="lts-verlet", host_courant=1.0
            )
            return [*traces, *states]
        with h5py.File(run(scene_for(False, method=method), path, gpu=[gpu_device])) as h:
            assert states and not bound
            return states + [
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

    if cuda.graph_driver is None:
        pytest.skip("CUDA driver does not provide graph replay")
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


def test_cpu_only_imports():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
sys.modules.update(pycuda=None, Metal=None)
from gprMax.dgtd import standalone, runtime, cuda_observations
from gprMax.dgtd.backends import field_precision
assert [field_precision(b) for b in ("OpenMP", "CUDA", "Metal")] == ["double", "double", "single"]
""",
        ],
        check=True,
    )


@pytest.mark.gpu
def test_compact_readback_only(cuda, monkeypatch):
    """Catch direct PyCUDA copies as well as GPUArray.get on arbitrary views."""
    from pycuda import driver, gpuarray

    from gprMax.dgtd.cuda_observations import finite, snapshot, trace_dft

    values = cuda.buffer(np.arange(60000, dtype=float))
    fields = values[60:].reshape((999, 10, 6))
    get = gpuarray.GPUArray.get

    def guard_get(array, *args, **kwargs):
        assert array.nbytes <= 32
        return get(array, *args, **kwargs)

    def guard_copy(fn):
        def checked(dest, *args, **kwargs):
            assert memoryview(dest).nbytes <= 32
            return fn(dest, *args, **kwargs)

        return checked

    monkeypatch.setattr(gpuarray.GPUArray, "get", guard_get)
    for name in ("memcpy_dtoh", "memcpy_dtoh_async"):
        monkeypatch.setattr(driver, name, guard_copy(getattr(driver, name)))
    assert finite(cuda, [fields])
    np.testing.assert_array_equal(snapshot(cuda, fields, [0], np.eye(1, 10), [2, 1]), [[62], [61]])
    result = trace_dft(cuda, values, 2, [0], 1.0, 7, 30000)
    np.testing.assert_array_equal(result[0], np.arange(14, 60000).reshape(-1, 2).sum(0))


@pytest.mark.gpu
def test_pilot_uniform_and_excluded(cuda):
    from gprMax.dgtd.refinement import Pilot

    op = SimpleNamespace(physical_count=3, inverse=np.tile(np.eye(3), (4, 1, 1)), yee=[1])
    data = np.zeros((4, 4, 6))
    data[:, 1, 0] = [1, 1, 500, 900]
    for ignored in ([2], [0, 1, 2]):
        pilot = Pilot(
            SimpleNamespace(indicator="auto"),
            op,
            3,
            1.0,
            pml=SimpleNamespace(elements=np.array(ignored)),
        )
        monitor = pilot.bind(cuda)
        for index in range(3):
            monitor.sample(cuda.buffer(data), index)
        assert pilot.count == 3 and pilot.method == "gradient"
        assert not len(pilot.marks(1.0)[0])
        np.testing.assert_allclose(pilot.accumulated, np.full(3 - len(ignored), 3.0))


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("coupled", [False, True])
def test_cuda_snapshot_and_refinement_lifetime(tmp_path, gpu_device, coupled):
    import h5py

    import gprMax as g
    from tests.dgtd.test_mesh_refinement import run, scene_for

    if coupled:
        policy = g.DGTDMeshRefinement(target_size=0.0011, max_work_ratio=1.0, indicator="gradient")
    else:
        policy = g.DGTDMeshRefinement(
            pilot_preset="coarse", max_passes=2, indicator="gradient", max_work_ratio=16
        )

    def solve(stem, device):
        folder = tmp_path / stem
        folder.mkdir()
        scene = scene_for(policy, coupled=coupled)
        if coupled:
            scene.single_use_objects = [
                obj
                for obj in scene.single_use_objects
                if not isinstance(obj, g.TimeStepStabilityFactor)
            ]
        region = scene.dgtd_region if coupled else scene.dgtd_domain
        for name, ext in [("snap", ".h5"), ("view", ".vtkhdf")]:
            region.add(
                g.Snapshot(
                    p1=(0.0405,) * 3,
                    p2=(0.0415,) * 3,
                    dl=(0.001,) * 3,
                    iterations=15,
                    filename=name,
                    outputs=("Hy", "Ez"),
                    fileext=ext,
                )
            )
        with h5py.File(run(scene, folder / "model", gpu=device)) as h:
            dg = h["dgtd"]
            trace = (dg if coupled else h)["rxs/rx1/Ez"][:]
            passes = dg["mesh_refinement"]
            assert len(passes) == (1 if coupled else 2)
            assert bool(passes["pass_1"].attrs["accepted"]) == (not coupled)
            result = [trace]
            for p in passes.values():
                assert p.attrs["samples"] == 33
                for key in ("scores", "marked_centers"):
                    result.append(p[key][:])
            mesh = dg.attrs["mesh_sha256"]
        with (
            h5py.File(next(folder.rglob("snap.h5"))) as snap,
            h5py.File(next(folder.rglob("view.vtkhdf"))) as vtk,
        ):
            assert snap.attrs["iteration"] == 15
            np.testing.assert_allclose(snap["Ez"][0, 0, 0], trace[15], atol=1e-13, rtol=1e-9)
            for key in ("Hy", "Ez"):
                value = snap[key][:]
                np.testing.assert_allclose(vtk["VTKHDF/CellData/" + key][:].ravel(), value.ravel())
                result.append(value)
        return mesh, result

    base, expected = solve("cpu", None)
    mesh, actual = solve("cuda", [gpu_device])
    assert base == mesh
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=5e-9)
