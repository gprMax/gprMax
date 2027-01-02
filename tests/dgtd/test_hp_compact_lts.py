"""Cross-tier traces and trajectories for native-degree tetrahedral fields."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eigvalsh

from gprMax.dgtd.backends import CUDA, OpenMP
from gprMax.dgtd.hp import bind_projection, configure
from gprMax.dgtd.lts import (
    ABStepper,
    _compact_tiers,
    _compact_trace_pairs,
    _physical_trace_bound,
    ab_step_limits,
)
from gprMax.dgtd.reference import ReferenceTet
from gprMax.dgtd.rk4 import RK_A, RK_B
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.volume.run import cube


def _problem(order, levels):
    op = cube(2, order)
    rng = np.random.default_rng(432)
    degrees = rng.permutation(np.arange(op.k) % order + 1)
    op.spec.hp_refinement = _DegreePolicy(orders=degrees)
    configure(op, [])
    strides = 2 ** rng.permutation(np.arange(op.k) % levels)
    dt = np.min(ab_step_limits(op, []) / strides)
    return op, SimpleNamespace(dt=dt, steps=int(strides.max()), strides=strides)


@pytest.mark.parametrize("order,levels", [(2, 1), (3, 3), (4, 4), (6, 4)])
def test_compact_native_tiers_and_traces(order, levels):
    op, plan = _problem(order, levels)
    stride = plan.strides
    width, tiers = _compact_tiers(op, stride)
    if levels == 1:
        assert tiers.size == 1
    np.testing.assert_array_equal(
        np.repeat(tiers, width), np.repeat(stride, np.diff(op.hp.offsets) * 6)
    )
    # Independent receiver-side enumeration. Use the vertex powers of the
    # received nodes to identify the opposite face in the donor's basis.
    refs = {p: ReferenceTet(p) for p in np.unique(op.hp.orders)}
    wanted = {}
    for cell, neighbors in enumerate(op.plus):
        for face in neighbors:
            if face[0] < 0:
                continue
            other = face[0] // op.n
            if stride[other] == stride[cell]:
                continue
            (opposite,) = np.flatnonzero(~op.ref.powers[face % op.n].any(axis=0))
            native = refs[op.hp.orders[other]]
            nodes = op.hp.offsets[other] + native.faces[opposite]
            shared = wanted.setdefault((stride[other], stride[cell]), set())
            shared.update((nodes[:, None] * 6 + np.arange(6)).ravel())
    for donor, receiver, ids in _compact_trace_pairs(op, stride, np.unique(stride)):
        assert ids.dtype == np.int32
        np.testing.assert_array_equal(ids, sorted(wanted.pop((donor, receiver))))
    assert not wanted


def test_native_high_order_ab_bound():
    op, plan = _problem(6, 4)
    assert 0 < plan.dt < np.inf
    bound = _physical_trace_bound(op)
    for p in range(1, 7):
        ref = ReferenceTet(p)
        for cell in np.flatnonzero(op.hp.orders == p):
            trace = np.zeros_like(ref.mass)
            for nodes, scale in zip(ref.faces, op.faces[cell, :, 3]):
                trace[np.ix_(nodes, nodes)] += scale * ref.triangle.mass
            peak = eigvalsh(trace, ref.mass)[-1]
            assert peak <= bound[cell] * (1 + 1e-12)
            assert peak * plan.dt * plan.strides[cell] <= 0.5 + 1e-12


def test_compact_buffer_guards():
    op, plan = _problem(2, 2)
    fields = np.empty(op.size)
    args = OpenMP(1), op, plan, fields, fields, None, None, None
    with pytest.raises(ValueError, match="compact histories"):
        ABStepper(*args, packed=object(), compact=True)
    with pytest.raises(ValueError, match="buffer size"):
        ABStepper(*args, compact=True)


def _integrate(op, plan, backend, initial, compact=None):
    hp = op.hp
    state = backend.buffer((initial if compact else hp.prolongation @ initial).copy())
    rhs, drive = backend.zeros(state.size), backend.zeros(1)
    storage = [backend.zeros(1), backend.zeros(1)]
    update = backend.integrator(state, backend.zeros(state.size), rhs)
    if compact:
        flux, project = None, None
        evaluate = compact.bind(state, drive, rhs)
    else:
        flux = backend.zeros(op.k * 24 * op.nf)
        project = bind_projection(backend, op, rhs, 6)
        evaluate = backend.maxwell(op, state, drive, flux, rhs, storage)
    ab = ABStepper(backend, op, plan, state, rhs, drive, flux, storage, compact=compact)
    assert ab.mean.size == state.size
    if compact:
        _, tiers = _compact_tiers(op, plan.strides)
        pairs = list(_compact_trace_pairs(op, plan.strides, ab.groups))
        assert ab.tier_bytes == 4 * tiers.size + sum(ids.nbytes for _, _, ids in pairs)
        assert ab.register_bytes == state.dtype.itemsize * sum(len(ids) for src, dst, ids in pairs if src < dst)

    def startup():
        for i, (a, b) in enumerate(zip(RK_A, RK_B)):
            evaluate(i)
            if project:
                project()
            update(a, b, plan.dt)

    def advance():
        ab.half_step(startup)

    # Two RK intervals supply the histories. Exercise a direct AB interval
    # before graph capture and compare every subsequent endpoint as well.
    graph = None
    trajectory = []
    try:
        for i in range(7):
            if compact and i == 3 and hasattr(backend, "gpuarray"):
                from gprMax.dgtd.cuda_graph import capture

                graph = capture(backend, [advance], min_actions=1)
                if backend.graph_driver:
                    assert graph is not None
            (graph or advance)()
            field = state.get() if hasattr(state, "get") else state
            full = hp.prolongation @ field.reshape(-1, 6) if compact else field
            trajectory.append(full.flatten())
    finally:
        if graph:
            graph.close()
    return np.asarray(trajectory)


@pytest.mark.parametrize("order,levels", [(2, 1), (4, 3), (6, 4)])
def test_openmp_compact_ab3_trajectories(order, levels):
    from gprMax.dgtd.hp_maxwell import CompactMaxwell

    op, plan = _problem(order, levels)
    initial = np.random.default_rng(118).normal(size=(op.hp.offsets[-1], 6))
    expected = _integrate(op, plan, OpenMP(1), initial)
    backend = OpenMP(2)
    actual = _integrate(op, plan, backend, initial, CompactMaxwell(backend, op))
    error = np.linalg.norm(actual - expected, axis=1)
    assert np.all(error < 2e-11 * np.linalg.norm(expected, axis=1))


@pytest.mark.gpu
@pytest.mark.parametrize("order,levels", [(2, 1), (4, 3), (6, 4)])
def test_compact_ab3_trajectories(gpu_device, monkeypatch, order, levels):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.hp_maxwell import CompactMaxwell

    op, plan = _problem(order, levels)
    initial = np.random.default_rng(118).normal(size=(op.hp.offsets[-1], 6))
    expected = _integrate(op, plan, OpenMP(1), initial)
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        actual = _integrate(op, plan, backend, initial, CompactMaxwell(backend, op))
        error = np.linalg.norm(actual - expected, axis=1)
        assert np.all(error < 1e-10 * np.linalg.norm(expected, axis=1))
    finally:
        context.pop()
        context.detach()

@pytest.mark.gpu
@pytest.mark.parametrize("order,levels", [(2, 1), (4, 3), (6, 4)])
def test_metal_compact_ab3_trajectories(metal_dgtd_device, order, levels):
    """Compare native-degree GPU traces against the expanded Galerkin operator."""
    from gprMax.dgtd.hp_maxwell import CompactMaxwell
    from gprMax.dgtd.metal import Metal

    op, plan = _problem(order, levels)
    initial = np.random.default_rng(118).normal(size=(op.hp.offsets[-1], 6))
    expected = _integrate(op, plan, OpenMP(1), initial)
    backend = Metal.standalone(op, metal_dgtd_device)
    actual = _integrate(op, plan, backend, initial, CompactMaxwell(backend, op))
    error = np.linalg.norm(actual - expected, axis=1)
    assert np.all(error < 1e-5 * np.linalg.norm(expected, axis=1))
