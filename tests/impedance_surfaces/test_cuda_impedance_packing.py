"""Shared CUDA and Metal boundary packing, row permutation and state ownership."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax import config
from gprMax.impedance_surfaces import ImpedanceSurfaceSystem
from gprMax.updates.cuda_impedance import CUDAImpedance
from gprMax.updates.impedance_packing import _pack_edges, _scratch_rows, _split_traces
from gprMax.updates.metal_impedance import MetalImpedance, upload

SHAPE = (3, 75, 4)


def _boundary(dtype, orders=(2, 64), poles=2):
    """Two-port edges with a negative H offset and a guide padding sample."""
    rng = np.random.default_rng(56)
    n = 72
    row = np.arange(n, dtype=np.int32)
    one = np.ones_like(row)
    edges = np.column_stack((one, one, row + 1, one, 2 * row, 2 * one, 2 * row, 2 * one))
    h = np.empty((2 * n, 4), np.int32)
    h[::2] = np.column_stack((0 * one, one, row + 1, 0 * one))
    h[1::2] = np.column_stack((2 * one, one, row + 1, 3 * one))
    order = sum(orders)
    offsets = np.arange(n + 1, dtype=np.int32) * poles
    models = np.tile(np.arange(2, dtype=np.int32), n)
    starts = np.repeat(order * row, 2) + models * orders[0]
    runtime = np.tile(np.array([0.83, 0.91], dtype=dtype), (n, 1))
    # Distinct even though all sample offsets and both models are identical.
    runtime[2, 0] = np.nextafter(runtime[2, 0], dtype(1))
    system = ImpedanceSurfaceSystem(
        edge_info=edges,
        edge_params=np.ones((n, 2), dtype=dtype),
        edge_runtime=runtime,
        edge_fraction=np.full(n, 0.75, dtype=dtype),
        h_info=h,
        h_weight=np.tile(np.array([0.25, -0.5], dtype=dtype), n),
        port_info=np.column_stack((models, starts)),
        port_g=np.full(n * 2, -0.5, dtype=dtype),
        port_g_over_Z0=np.tile(np.array([-0.1, -0.2], dtype=dtype), n),
        port_inv_Z0=np.tile(np.array([0.2, 0.4], dtype=dtype), n),
        port_normal=np.tile(np.array([[0, 1], [2, -1]], dtype=np.int8), (n, 1)),
        port_area=np.ones(2 * n, dtype=dtype),
        model_info=np.array([[orders[0], 0], [orders[1], orders[0]]], dtype=np.int32),
        model_f=rng.uniform(0.1, 0.8, max(1, order)).astype(dtype),
        model_q=rng.uniform(-0.03, 0.03, max(1, order)).astype(dtype),
        model_Z0=np.array([5, 2.5], dtype=dtype),
        state_y=rng.normal(size=max(1, n * order)).astype(dtype),
        model_ids=("first", "second"),
        pole_offsets=offsets,
        pole_coeffs=rng.uniform(-0.1, 0.1, (n * poles, 6)).astype(dtype),
        state_p=rng.normal(size=(n * poles, 2)).astype(dtype),
    )
    system.pml_edge_indices = row[:2]
    system.pml_edge_scale = np.array([0.25, 0.25], dtype=dtype)
    system.virtual_frozen_edges = edges[1:2, :4].copy()
    return system


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_warp_schedule_and_transposed_histories(dtype):
    system = _boundary(dtype)
    stencils, schedule, cells, rows, y, p = _pack_edges(system, SHAPE)
    # One ordinary group spanning three warps, and one each for PML,
    # frozen PML, and the edge differing by one ULP.
    assert sorted(stencils["size"]) == [1, 1, 1, 69]
    assert len(schedule) == 6
    np.testing.assert_array_equal(np.sort(rows), np.arange(system.edge_count))
    np.testing.assert_array_equal(np.sort(y), np.arange(len(system.state_y)))
    np.testing.assert_array_equal(np.sort(p), np.arange(len(system.state_p)))
    seen = []
    for group, first in schedule:
        s = stencils[group]
        lanes = np.arange(first, min(first + 32, s["size"]))
        packed = s["start"] + lanes
        seen.extend(packed)
        original = rows[packed]
        edge = system.edge_info[original]
        np.testing.assert_array_equal(cells[packed], np.ravel_multi_index(edge[:, 1:4].T, SHAPE))
        np.testing.assert_array_equal(s["runtime"], system.edge_runtime[original[0]])
        np.testing.assert_array_equal(s["order"], [2, 64])
        np.testing.assert_array_equal(s["coefficient"], [0, 2])
        for i in range(2):
            sample = system.h_info[edge[:, 4] + i]
            np.testing.assert_array_equal(sample[:, 0], s["h_component"][i])
            np.testing.assert_array_equal(
                np.ravel_multi_index(sample[:, 1:].T, SHAPE), cells[packed] + s["h_offset"][i]
            )
        for count, mapping, offset in ((66, y, "start_y"), (2, p, "start_p")):
            pole = np.arange(count)[:, None]
            slots = s[offset] + pole * s["size"] + lanes
            np.testing.assert_array_equal(mapping[slots], original * count + pole)
    np.testing.assert_array_equal(np.sort(seen), np.arange(system.edge_count))


@pytest.mark.unit
def test_compact_source_and_pml_buffers_share_overlapping_edges():
    system = _boundary(np.float64)
    # Two sources share the same edge. One of their rows is also inside a PML.
    driven = np.array([71, 0, 33, 33, 34], dtype=np.int32)
    stencils, _, _, rows, *_ = _pack_edges(system, SHAPE, driven)
    for field, mask, expected in (
        ("start_delta", stencils["start_delta"] == 0, np.unique(driven)),
        ("start_pml", stencils["pml_scale"] != 0, system.pml_edge_indices),
    ):
        selected = _scratch_rows(stencils, mask, field)
        np.testing.assert_array_equal(np.sort(rows[selected]), expected)
        for stencil in stencils[mask]:
            lanes = np.arange(stencil["size"])
            np.testing.assert_array_equal(
                selected[stencil[field] + lanes], stencil["start"] + lanes
            )


@pytest.mark.unit
def test_static_boundary_has_no_device_history_for_sentinel_storage():
    system = _boundary(np.float64, orders=(0, 0), poles=0)
    assert system.state_y.size == 1
    stencils, _, _, _, y, p = _pack_edges(system, SHAPE)
    assert not np.any(stencils["order"]) and not np.any(stencils["poles"])
    assert y.size == p.size == 0


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_split_trace_ids_follow_packed_lanes_without_changing_dense_offsets(dtype):
    system = _boundary(dtype)
    # Two geometrically coincident edges own independent electric fields.
    # Another rim edge sees both traces of a normal H as its last two samples.
    system.edge_info[3, :4] = system.edge_info[2, :4]
    system.h_info[6:8] = system.h_info[4:6]
    system.edge_info[5, 4:6] = (len(system.h_info), 5)
    system.h_info = np.vstack((system.h_info, system.h_info[[9, 10, 11, 12, 12]]))
    system.h_weight = np.append(system.h_weight, np.ones(5, dtype=dtype))
    trace = np.full(system.edge_count, -1, dtype=np.int32)
    trace[[3, 7, 20, 62]] = [2, 3, 0, 1]
    h_trace = np.full(len(system.h_info), -1, dtype=np.int32)
    h_trace[-1] = 0
    system.split = SimpleNamespace(edge_trace=trace, h_trace=h_trace)
    stencils, _, cells, rows, y, p = _pack_edges(system, SHAPE)
    table = _split_traces(system, stencils, rows)
    assert table.shape == (5, 6)
    np.testing.assert_array_equal(np.sort(y), np.arange(len(system.state_y)))
    np.testing.assert_array_equal(np.sort(p), np.arange(len(system.state_p)))
    for s in stencils:
        for lane in range(s["size"]):
            row = s["start"] + lane
            edge = system.edge_info[rows[row]]
            mapped = s["start_split"] + lane
            if trace[rows[row]] >= 0:
                assert s["component"] == 3
                assert table[mapped, 0] == trace[rows[row]]
            else:
                assert s["component"] == edge[0]
            for term in range(edge[5]):
                h = edge[4] + term
                if h_trace[h] >= 0:
                    assert s["h_component"][term] == 3
                    assert table[mapped, term + 1] == h_trace[h]
                else:
                    sample = system.h_info[h]
                    assert s["h_component"][term] == sample[0]
                    assert cells[row] + s["h_offset"][term] == np.ravel_multi_index(sample[1:], SHAPE)


@pytest.mark.unit
@pytest.mark.parametrize("field,model", [(np.float64, np.float32), (np.float32, np.float64)])
def test_metal_rejects_double_precision_before_upload(field, model):
    grid = SimpleNamespace(Ex=np.zeros(SHAPE, field), impedance_surfaces=_boundary(model))
    with pytest.raises(ValueError, match="single precision"):
        MetalImpedance(SimpleNamespace(grid=grid))


def _check_forcing(reference, host, wall, ey, driven, read, write):
    """Compare every edge and state against the independent Python recurrence."""
    dtype = host.Ey.dtype
    rng = np.random.default_rng(181)
    tol = 2e-5 if dtype == np.float32 else 1e-13
    np.testing.assert_array_equal(np.sort(wall.delta_rows), driven)
    assert read(wall.delta_e).size == len(driven)
    for _ in range(3):
        wall.before_pml()
        np.testing.assert_allclose(
            np.sort(read(wall._old)), np.sort(host.Ey[1, 1:3, 1]), rtol=tol, atol=tol
        )
        forcing = rng.normal(size=2).astype(dtype)
        with reference.capture_electric_pml(host):
            pre = read(ey).reshape(SHAPE)
            np.testing.assert_array_equal(pre[1, 1:3, 1], 0)
            pre[1, 1:3, 1] = host.Ey[1, 1:3, 1] = forcing
            write(ey, pre)
        delta = np.zeros(reference.edge_count, dtype=dtype)
        delta[driven] = rng.normal(size=len(driven))
        reference._pending_modal_delta = delta
        write(wall.delta_e, delta[wall.delta_rows])
        reference.update(host)
        wall.update()
        np.testing.assert_array_equal(read(wall.delta_e), 0)
    wall.download()
    np.testing.assert_allclose(read(ey).reshape(SHAPE), host.Ey, rtol=tol, atol=tol)
    np.testing.assert_allclose(wall.system.state_y, reference.state_y, rtol=tol, atol=tol)
    np.testing.assert_allclose(wall.system.state_p, reference.state_p, rtol=tol, atol=tol)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend,dtype", [("cuda", np.float32), ("cuda", np.float64), ("metal", np.float32)]
)
def test_device_forcing_and_frozen_history(monkeypatch, request, backend, dtype):
    monkeypatch.setattr("gprMax.impedance_surfaces._cython_update", None)
    rng = np.random.default_rng(180)
    fields = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    reference = _boundary(dtype)
    host = SimpleNamespace(**{name: rng.normal(size=SHAPE).astype(dtype) for name in fields})
    grid = SimpleNamespace(impedance_surfaces=deepcopy(reference), Ex=host.Ex)
    driven = np.array([0, 1, 33, 34, 70, 71], dtype=np.int32)
    if backend == "metal":
        dev = request.getfixturevalue("metal_device")
        import Metal

        from gprMax.updates.metal_updates import MetalCommandQueue

        queue = MetalCommandQueue(dev.newCommandQueue())
        updates = SimpleNamespace(
            grid=grid, dev=dev, cmdqueue=queue, metal=Metal, opts=Metal.MTLCompileOptions.new()
        )
        for name in fields:
            setattr(grid, name + "_dev", upload(updates, getattr(host, name)))
        wall = MetalImpedance(updates, driven=driven)

        def view(buffer):
            queue.synchronise()
            return np.frombuffer(buffer.contents().as_buffer(buffer.length()), np.float32)

        def write(buffer, data):
            view(buffer)[:] = data.ravel()

        _check_forcing(reference, host, wall, grid.Ey_dev, driven, view, write)
        return

    gpu_device = request.getfixturevalue("gpu_device")
    import pycuda.driver as drv
    from pycuda import gpuarray
    from pycuda.compiler import SourceModule

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": []}))
    context = drv.Device(gpu_device).make_context()
    try:
        grid.gpuarray = gpuarray
        for name in fields:
            setattr(grid, name + "_dev", gpuarray.to_gpu(getattr(host, name)))
        wall = CUDAImpedance(SimpleNamespace(grid=grid, source_module=SourceModule), driven=driven)
        _check_forcing(
            reference, host, wall, grid.Ey_dev, driven, gpuarray.GPUArray.get, gpuarray.GPUArray.set
        )
        del wall, grid
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
def test_metal_binary64_forcing_and_frozen_history(monkeypatch, metal_device):
    """Check shared binary64 states against the independent scalar recurrence."""
    from gprMax.updates.metal64 import Metal64

    monkeypatch.setattr("gprMax.impedance_surfaces._cython_update", None)
    rng = np.random.default_rng(180)
    reference = _boundary(np.float64)
    device = Metal64.standalone(None, metal_device)
    nx, ny, nz = np.subtract(SHAPE, 1)
    grid = SimpleNamespace(nx=nx, ny=ny, nz=nz, impedance_surfaces=deepcopy(reference))
    device.allocate(grid)
    host = SimpleNamespace()
    for name in device.fields:
        values = rng.normal(size=SHAPE)
        getattr(grid, name)[:] = values
        setattr(host, name, values)
    device.bind_wall(grid)
    wall = grid.impedance_surfaces
    for _ in range(3):
        forcing = rng.normal(size=2)
        delta = rng.normal(size=reference.edge_count)
        for boundary in (reference, wall):
            boundary._pending_pml_rhs = forcing
            boundary._pending_modal_delta = delta
        reference.update(host)
        device.wall.update()
        np.testing.assert_allclose(grid.Ey, host.Ey, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(wall.state_y, reference.state_y, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(wall.state_p, reference.state_p, rtol=1e-13, atol=1e-13)
