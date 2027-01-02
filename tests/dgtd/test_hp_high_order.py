"""Tetrahedral P5 and P6 stand-alone field order and interface regressions."""

from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import CUDA, OpenMP
from gprMax.dgtd.geometry import mass_matrices
from gprMax.dgtd.hp import configure, transfer
from gprMax.dgtd.lts import ABStepper, ab_step_limits
from gprMax.dgtd.native_pml import NativePML
from gprMax.dgtd.reference import ReferenceTet
from gprMax.dgtd.rk4 import RK_A, RK_B
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.dgtd.vector_modes import ApertureFEM, port_order
from testing.dgtd.hp_refinement.controls import OrderSolver

from .test_curved_maxwell import _mesh
from .test_dgtd import _two_tets
from .test_hp_core import _check_energy


def test_standalone_order_limits():
    policy = _DegreePolicy(min_order=5, orders=[5, 6])
    solver = OrderSolver(field_order=6, hp_refinement=policy)
    domain = g.DGTDDomain((0, 0, 0), (1, 1, 1))
    domain.add(solver)
    domain.add(g.DGTDMesh(max_frequency=1e9))
    spec = domain.make_spec()
    assert spec.order == 6 and spec.geometry_order == 3
    assert spec.time_integrator == "lts-ab3"
    with pytest.raises(ValueError, match="standalone domain"):
        subgrid = g.SubGridDGTD((0, 0, 0), (1, 1, 1))
        subgrid.add(solver)
        subgrid.add(g.DGTDMesh(max_frequency=1e9))
        subgrid.make_spec()
    plane = g.DGTDDomain((0, 0, 0), (1, 1, np.inf))
    plane.add(solver)
    plane.add(g.DGTDMesh(max_frequency=1e9))
    assert plane.make_spec(mode="TM").order == 6
    assert g.DGTDSolver(field_order=5, backend="metal").field_order == 5
    assert OrderSolver(field_order=6, backend="metal", hp_refinement=policy).hp_refinement is policy
    with pytest.raises(ValueError, match="field_order"):
        OrderSolver(field_order=5, hp_refinement=policy)
    with pytest.raises(ValueError, match="field_order"):
        g.DGTDSolver(field_order=7)
    with pytest.raises(ValueError, match="degrees"):
        _DegreePolicy(orders=[1, 7])
    with pytest.raises(ValueError, match="order"):
        ReferenceTet(7)


@pytest.mark.parametrize("order,n,nf", [(5, 56, 21), (6, 84, 28)])
def test_automatic_degree_floor_budget_and_cfl(order, n, nf):
    op = _two_tets(order, "pec")
    assert op.n == n and op.nf == nf
    low = _two_tets(order - 1, "pec")
    op.spec.hp_refinement = _DegreePolicy(min_order=order - 1, pilot=False)
    hp = configure(op, [])
    np.testing.assert_array_equal(np.sort(hp.orders), [order - 1, order])
    assert hp.offsets[-1] == low.n + n
    np.testing.assert_allclose(op.dt_limits[hp.orders == order - 1], low.dt_limit)
    np.testing.assert_allclose(op.dt_limit / low.dt_limit, (order / (order + 1)) ** 2)
    op.spec.hp_refinement = _DegreePolicy(
        min_order=order - 1, pilot=False, max_dof_ratio=low.n / n
    )
    np.testing.assert_array_equal(configure(op, []).orders, [order - 1] * 2)


@pytest.mark.parametrize("low", range(1, 7))
@pytest.mark.parametrize("dim", [2, 3])
def test_mass_dual_recovers_lower_degree(dim, low):
    B, R = transfer(dim, low, 6)
    np.testing.assert_allclose(R @ B, np.eye(R.shape[0]), atol=3e-13)


@pytest.mark.parametrize("centered", [True, False])
@pytest.mark.parametrize("orders", [(1, 5), (2, 6), (6, 5), (5, 6, 2)])
def test_high_order_energy(orders, centered):
    op = _two_tets(max(orders), "pec") if len(orders) == 2 else _mesh(6, 3)
    _check_energy(op, orders, centered)


def test_aperture_can_use_higher_order_trace():
    ref = ReferenceTet(6)
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    medium = np.array([[1.0, 1.0, 0.0, 0.0, 1.0]])
    fem = ApertureFEM(points, [[0, 1, 2]], medium, ref.triangle.nodes, order="auto")
    assert fem.order == 2 and fem.trace.order == 6
    np.testing.assert_allclose(fem.trace_mass, ref.triangle.mass, atol=1e-14)
    assert port_order(4, 6) == 4
    for value in (5, "match"):
        with pytest.raises(ValueError, match="element_order"):
            port_order(value, 6)


def test_smooth_cavity_p_convergence():
    from testing.dgtd.hp_refinement.volume.run import run

    # A single cube split into six tetrahedra. Compare the full TM110
    # solution at one quarter period using the stable step of each degree.
    errors = [run(1, f"P{p}", 1)["field_error"] for p in (4, 5, 6)]
    assert errors[1] < errors[0] / 4
    assert errors[2] < errors[1] / 2


@pytest.mark.parametrize("method", ["rk4", "ab3"])
@pytest.mark.parametrize("p", [5, 6])
def test_random_cavity_stable_at_step_limit(p, method):
    """Exercise high-frequency modes alongside the static curl-free subspace."""
    op = _two_tets(p, "pec")
    backend = OpenMP(1)
    state = np.random.default_rng(4281).normal(size=op.size)
    rhs, drive = backend.zeros(op.size), backend.zeros(1)
    flux = backend.zeros(24 * op.k * op.nf)
    wall = [backend.zeros(1), backend.zeros(1)]
    action = backend.maxwell(op, state, drive, flux, rhs, wall)
    update = backend.integrator(state, backend.zeros(op.size), rhs)
    dt = op.dt_limit if method == "rk4" else ab_step_limits(op, []).min()

    def rk():
        for a, b in zip(RK_A, RK_B):
            action()
            update(a, b, dt)

    if method == "ab3":
        plan = SimpleNamespace(dt=dt, steps=1, strides=np.ones(op.k, dtype=int))
        advance = ABStepper(backend, op, plan, state, rhs, drive, flux, wall)

    def energy():
        fields = state.reshape(op.k, op.n, 6)
        return np.sum(fields * (op.ref.mass @ fields))

    initial = energy()
    for _ in range(256):
        if method == "ab3":
            advance.half_step(rk)
        else:
            rk()
    assert 0 < energy() < initial


def test_curved_p6_projected_damping():
    op = _mesh(6, 3)
    pml = NativePML(op, (0, 0, 0, 0, 0, 0.75))
    offsets, blocks = pml._operators()
    rows, cols = np.nonzero(offsets >= 0)
    forms = mass_matrices(op, pml.elements[rows]) @ blocks
    assert len(rows) and np.all(cols == 2)
    np.testing.assert_allclose(forms, forms.swapaxes(-1, -2), atol=1e-13)
    assert np.linalg.eigvalsh(forms).min() > -1e-13


def test_pml_checks_compiled_scratch_capacity(monkeypatch):
    backend = OpenMP(1)
    op = _two_tets(6, "pec")
    assert backend.kernels.MAX_TET_NODES >= op.n
    pml = NativePML(op, (0, 0, 0, 0, 0, 0.75))
    monkeypatch.delattr(backend.kernels, "MAX_TET_NODES")
    with pytest.raises(RuntimeError, match="Rebuild"):
        pml.bind(backend, backend.zeros(op.size), backend.zeros(op.size))


@pytest.mark.gpu
def test_p6_pml_stage_matches_cpu(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config

    op = _two_tets(6, "pec")
    pml = NativePML(op, (0.3, 0.4, 0.7, 0, 0, 0.6))
    operators = pml._operators()
    dt = min(op.dt_limit, pml.dt_limit)
    rng = np.random.default_rng(108)
    initial = rng.normal(size=op.size)
    loads = rng.normal(size=(5, op.size))

    def run(backend):
        state, rhs = backend.buffer(initial), backend.zeros(op.size)
        stage = pml.bind(backend, state, rhs, operators=operators)
        for a, b, data in zip(RK_A, RK_B, loads):
            if hasattr(rhs, "set"):
                rhs.set(data)
            else:
                rhs[:] = data
            stage(a, b, dt)
        return np.concatenate([x.get() if hasattr(x, "get") else x for x in (rhs, pml.q)])

    expected = run(OpenMP(1))
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        actual = run(CUDA(SimpleNamespace(grid=grid, source_module=SourceModule)))
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("p,method", [(5, "ab3"), (6, "lts-ab3")])
def test_standalone_trajectory_cpu_and_cuda(p, method, gpu_device, tmp_path):
    from .test_hp_volume import _run

    dt, fields, voltage = _run(tmp_path / "cpu", method, p, None, iterations=12)
    for precision, tolerance in [("native", 1e-10), ("mixed", 5e-6)]:
        h, actual, trace = _run(
            tmp_path / precision,
            method,
            p,
            None,
            gpu=[gpu_device],
            precision=precision,
            iterations=12,
        )
        assert dt == h
        assert np.linalg.norm(actual - fields) < tolerance * np.linalg.norm(fields)
        assert np.linalg.norm(trace - voltage) < tolerance * np.linalg.norm(voltage)
