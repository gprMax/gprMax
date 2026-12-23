"""Sparse CUDA boundary setup, including row permutation and state ownership."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax import config
from gprMax.impedance_surfaces import ImpedanceSurfaceSystem
from gprMax.updates.cuda_impedance import CUDAImpedance, _pack_edges, _scratch_rows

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


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_device_forcing_and_frozen_history(monkeypatch, gpu_device, dtype):
    """Compare every edge and state against the independent Python recurrence."""
    import pycuda.driver as drv
    from pycuda import gpuarray
    from pycuda.compiler import SourceModule

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": []}))
    monkeypatch.setattr("gprMax.impedance_surfaces._cython_update", None)
    rng = np.random.default_rng(180)
    fields = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    reference = _boundary(dtype)
    host = SimpleNamespace(**{name: rng.normal(size=SHAPE).astype(dtype) for name in fields})
    actual = deepcopy(reference)
    context = drv.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(impedance_surfaces=actual, Ex=host.Ex, gpuarray=gpuarray)
        for name in fields:
            setattr(grid, name + "_dev", gpuarray.to_gpu(getattr(host, name)))
        driven = np.array([0, 1, 33, 34, 70, 71], dtype=np.int32)
        wall = CUDAImpedance(SimpleNamespace(grid=grid, source_module=SourceModule), driven=driven)
        np.testing.assert_array_equal(np.sort(wall.delta_rows), driven)
        assert wall.delta_e.size == len(driven) and wall._old.size == 2
        for _ in range(3):
            wall.before_pml()
            forcing = rng.normal(size=2).astype(dtype)
            with reference.capture_electric_pml(host):
                pre = grid.Ey_dev.get()
                np.testing.assert_array_equal(pre[1, 1:3, 1], 0)
                pre[1, 1:3, 1] = host.Ey[1, 1:3, 1] = forcing
                grid.Ey_dev.set(pre)
            delta = np.zeros(reference.edge_count, dtype=dtype)
            delta[driven] = rng.normal(size=len(driven))
            reference._pending_modal_delta = delta
            wall.delta_e.set(delta[wall.delta_rows])
            reference.update(host)
            wall.update()
            np.testing.assert_array_equal(wall.delta_e.get(), 0)
        wall.download()
        result = grid.Ey_dev.get()
        del wall, grid
    finally:
        context.pop()
        context.detach()
    tol = 2e-5 if dtype == np.float32 else 1e-13
    np.testing.assert_allclose(result, host.Ey, rtol=tol, atol=tol)
    np.testing.assert_allclose(actual.state_y, reference.state_y, rtol=tol, atol=tol)
    np.testing.assert_allclose(actual.state_p, reference.state_p, rtol=tol, atol=tol)
