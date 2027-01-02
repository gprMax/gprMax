"""Interface and energy identities for the common-trace hp discretization."""

from itertools import permutations, product

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.geometry import mass_matrices, quadrature
from gprMax.dgtd.hp import bind_projection, configure, transfer
from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver

from .test_curved_maxwell import _mesh
from .test_dgtd import _two_tets


@pytest.mark.parametrize("dim", (1, 2))
@pytest.mark.parametrize("left,right", list(product(range(1, 5), repeat=2)))
def test_oriented_face_mass(dim, left, right):
    x, w = quadrature(dim, 8)
    a, b, full = (Simplex(p, dim) for p in (left, right, 4))
    up, down = transfer(dim, left, 4)
    right_up, right_down = transfer(dim, right, 4)
    np.testing.assert_allclose(down @ up, np.eye(a.count), atol=6e-14)
    for perm in permutations(range(dim + 1)):
        # The exact cross mass is computed separately using positive quadrature.
        cross = a.basis(x).T @ (w[:, None] * b.basis(x[:, perm]))
        rotate = full.basis(full.nodes[:, perm])
        np.testing.assert_allclose(a.mass @ down @ rotate @ right_up, cross, atol=3e-14)
        inverse = full.basis(full.nodes[:, np.argsort(perm)])
        np.testing.assert_allclose(b.mass @ right_down @ inverse @ up, cross.T, atol=3e-14)


def _check_energy(op, degrees, centered):
    op.spec.hp_refinement = _DegreePolicy(orders=degrees)
    hp = configure(op, [])
    if centered:
        op.wall[:, :, 0] = -1
    rng = np.random.default_rng(904)
    backend = OpenMP(1)
    state = (hp.prolongation @ rng.normal(size=(hp.offsets[-1], 6))).ravel()
    rhs = np.empty_like(state)
    backend.maxwell(op, state, np.zeros(1), np.zeros(24 * op.k * op.nf), rhs)()
    project = bind_projection(backend, op, rhs, 6)
    ref = hp.projector @ rhs.reshape(-1, 6)
    if project:
        project()
    np.testing.assert_allclose(rhs.reshape(-1, 6), ref, atol=3e-11)
    m = mass_matrices(op, np.arange(op.k))
    weight = (m @ state.reshape(op.k, op.n, 6)) / op.bulk.inverse_mass(np.arange(op.k))[:, None]
    work = np.dot(rhs, weight.ravel())
    if centered:
        assert abs(work) < 5e-12
    else:
        assert work < 0


@pytest.mark.parametrize("degrees", list(product(range(1, 5), repeat=2)))
@pytest.mark.parametrize("centered", [False, True])
def test_affine_tetrahedral_energy(degrees, centered):
    _check_energy(_two_tets(4, "pec"), degrees, centered)


@pytest.mark.parametrize("degrees", [(1, 2, 3), (4, 1, 2), (2, 3, 4), (3, 3, 3)])
@pytest.mark.parametrize("centered", [False, True])
def test_curved_dielectric_energy(degrees, centered):
    _check_energy(_mesh(4, 3), degrees, centered)


def test_order_map_and_protected_budget():
    op = _two_tets(3, "pec")
    op.spec.hp_refinement = _DegreePolicy(orders=lambda xyz: np.where(xyz[:, 2] < 0, 2, 1))
    hp = configure(op, [], protected=[1])
    np.testing.assert_array_equal(hp.orders, [1, 3])
    np.testing.assert_array_equal(hp.offsets, [0, 4, 24])
    np.testing.assert_allclose(op.dt_limits[0], _two_tets(1, "pec").dt_limit)
    op.spec.hp_refinement = _DegreePolicy(orders=[1, 1], max_dof_ratio=0.5)
    with pytest.raises(ValueError, match="protected"):
        configure(op, [], protected=[1])
    op.spec.hp_refinement = _DegreePolicy(orders=lambda xyz: [1])
    with pytest.raises(ValueError, match="2 integer degrees"):
        configure(op, [])


@pytest.mark.parametrize(
    "invalid",
    [
        dict(orders=[False, 2]),
        dict(orders=[1, 2.1]),
        dict(orders=[-1]),
        dict(min_order=True),
        dict(min_order=7),
        dict(smoothness_threshold=0),
        dict(max_dof_ratio=np.nan),
        dict(refine_fraction=1.1),
        dict(pilot=1),
    ],
)
def test_invalid_parameters(invalid):
    with pytest.raises((ValueError, TypeError)):
        _DegreePolicy(**invalid)


def test_api():
    assert OrderSolver(hp_refinement=False).hp_refinement is None
    assert isinstance(OrderSolver(hp_refinement=True).hp_refinement, _DegreePolicy)
    with pytest.raises(TypeError, match="hp_refinement"):
        OrderSolver(hp_refinement="on")
    with pytest.raises(ValueError, match="field_order"):
        OrderSolver(field_order=2, hp_refinement=_DegreePolicy(orders=[3, 1]))
    with pytest.raises(ValueError, match="callable"):
        OrderSolver(
            field_order=2, hp_refinement=_DegreePolicy(orders=[1]), mesh_refinement=True
        )
    assert isinstance(OrderSolver(backend="metal", hp_refinement=True).hp_refinement, _DegreePolicy)


@pytest.mark.parametrize("dim", [2, 3])
def test_hp_resolution_and_automatic_floor(dim):
    from dataclasses import replace

    from .test_standalone2d import _pair

    if dim == 2:
        op = _pair("TM", "rk4", 3)
    else:
        op = _two_tets(3, "pec")

    def setup(**kwargs):
        policy = _DegreePolicy(pilot=False, **kwargs)
        if dim == 2:
            op.spec = replace(op.spec, hp_refinement=policy)
        else:
            op.spec.hp_refinement = policy
        return configure(op, [])

    # Both unit-speed cells have maximum edge sqrt(2).
    hp = setup()
    np.testing.assert_array_equal(np.sort(hp.orders), [2, 3])
    np.testing.assert_allclose(op.bulk.wavelength_resolution(op, [0, 1]), [np.inf, 2 / np.sqrt(2)])
    hp = setup(min_order=1, resolve_frequency=0.15)
    np.testing.assert_array_equal(hp.orders, [3, 3])
    with pytest.raises(ValueError, match="finer mesh"):
        setup(resolve_frequency=0.3)
    with pytest.raises(ValueError, match="max_dof_ratio"):
        setup(max_dof_ratio=0.8, resolve_frequency=0.15)
    hp = setup(orders=[1, 1], protect=lambda xyz: np.arange(len(xyz)) == 0)
    np.testing.assert_array_equal(hp.orders, [3, 1])
    np.testing.assert_array_equal(hp.protected, [True, False])
    with pytest.raises(ValueError, match="boolean"):
        setup(protect=lambda xyz: [0, 1])
    with pytest.raises(ValueError, match="automatic"):
        setup(orders=[1, 2], resolve_frequency=0.2)


@pytest.mark.gpu
@pytest.mark.parametrize("orders", [(1, 3, 4), (3, 1, 2), (4, 2, 2), (5, 6, 1)])
@pytest.mark.parametrize("device", ["cuda", "metal"])
def test_packed_curved_trajectories(request, monkeypatch, orders, device):
    from types import SimpleNamespace

    from gprMax.dgtd.hp_volume import PackedStages
    from gprMax.dgtd.lts import ABStepper
    from gprMax.dgtd.rk4 import RK_A, RK_B, RK_C

    op = _mesh(max(4, *orders), 3)
    op.spec.hp_refinement = _DegreePolicy(orders=orders)
    hp = configure(op, [])
    op.prepare_walls(2e-4, RK_C)
    rng = np.random.default_rng(100)
    initial = (hp.prolongation @ rng.normal(size=(hp.offsets[-1], 6))).ravel()

    def run(backend, compact):
        state = backend.buffer(initial.copy())
        rhs, drive = backend.zeros(op.size), backend.zeros(1)
        flux = None if compact else backend.zeros(op.k * 24 * op.nf)
        storage = [backend.zeros(1), backend.zeros(1)]
        action = backend.maxwell(op, state, drive, flux, rhs, storage)
        if compact:
            packed = PackedStages(backend, op, state, rhs)
            stage = packed.rk()
        else:
            packed = None
            update = backend.integrator(state, backend.zeros(op.size), rhs)
            project = bind_projection(backend, op, rhs, 6)

            def stage(a, b, h):
                project()
                update(a, b, h)

        plan = SimpleNamespace(dt=2e-4, steps=8, strides=np.array([1, 2, 4]))
        advance = ABStepper(backend, op, plan, state, rhs, drive, flux, storage, packed=packed)

        def startup():
            for i, (a, b) in enumerate(zip(RK_A, RK_B)):
                action(i)
                stage(a, b, plan.dt)

        for _ in range(6):
            advance.half_step(startup)
        return state.get() if compact else state

    expected = run(OpenMP(1), False)
    if device == "metal":
        from gprMax.dgtd.metal import Metal

        backend = Metal.standalone(op, request.getfixturevalue("metal_dgtd_device"))
        actual = run(backend, True)
        assert np.linalg.norm(actual - expected) < 1e-5 * np.linalg.norm(expected)
        return

    gpu_device = request.getfixturevalue("gpu_device")
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        actual = run(CUDA(SimpleNamespace(grid=grid, source_module=SourceModule)), True)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
    finally:
        context.pop()
        context.detach()


@pytest.mark.parametrize("z,expected", [(0.1, 1.25), (0, 2)])
def test_work_estimate_prices_dipole_trace_on_fast_tier(z, expected):
    from types import SimpleNamespace

    from gprMax.dgtd.refinement import cost

    op = _two_tets(3, "pec")
    op.spec.hp_refinement = _DegreePolicy(orders=[1, 2])
    src = g.HertzianDipole(p1=(0.2, 0.2, z), polarisation="z", waveform_id="pulse")
    hp = configure(op, [src])
    np.testing.assert_array_equal(hp.orders, [1, 2])
    plan = SimpleNamespace(op=op, dt=0.02, strides=np.array([2, 4]))
    assert cost(plan) == pytest.approx(expected / plan.dt)
    np.testing.assert_array_equal(plan.strides, [2, 4])
