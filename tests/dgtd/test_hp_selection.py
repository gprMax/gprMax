"""Automatic hp pilots, material transfer and budgeted standalone remeshing."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.geometry import mass_matrices
from gprMax.dgtd.hp_selection import Indicators, Sensor, needs_pilot, recommend
from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.refinement import Pilot, cost, pilot_settings
from gprMax.dgtd.refinement2d import Pilot2D
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver, with_orders
from tests.dgtd.test_curved_maxwell import _mesh
from tests.dgtd.test_dgtd import _two_tets
from tests.dgtd.test_mesh_refinement import run, scene_for
from tests.dgtd.test_standalone2d import _pair, _scene, requires_gmsh


def _settings(hp=True, refine=False, frequency=1e9):
    region = g.DGTDDomain()
    region.add(OrderSolver(field_order=3, hp_refinement=hp, mesh_refinement=refine))
    return pilot_settings(region, frequency)


def test_pilot_setup():
    for hp in (False, _DegreePolicy(pilot=False), _DegreePolicy(orders=[1])):
        assert not needs_pilot(OrderSolver(hp_refinement=hp))
    policy, mesh, solver = _settings(frequency=None)
    assert policy.hp and not policy.remesh and mesh.sizing(None) is None
    assert mesh.geometry_order == "auto"
    assert solver.field_order == 2 and not needs_pilot(solver)
    assert needs_pilot(OrderSolver(hp_refinement=True))
    policy, mesh, solver = _settings(refine=True)
    assert policy.remesh and mesh.max_frequency == 1e9 and solver.field_order == 2
    policy, _, solver = _settings(hp=_DegreePolicy(pilot=False), refine=True)
    assert solver.field_order == 1 and policy == g.DGTDMeshRefinement()
    gradient = g.DGTDMeshRefinement(indicator="gradient")
    with pytest.raises(ValueError, match="indicator"):
        _settings(refine=gradient)
    _, _, solver = _settings(hp=_DegreePolicy(pilot=False), refine=gradient)
    assert solver.field_order == 1


@pytest.mark.parametrize("family", ["TM", "TE", "3D"])
def test_only_tangential_trace_jumps_contribute(family):
    if family == "3D":
        op = _two_tets(2, "pec")
        fields = np.zeros((2, op.n, 6))
        fields[..., 0] = (op.ref.nodes @ op.xyz)[..., 0]
        fields[0, :, 2] = 1  # normal to z=0
        tangent = 0
    else:
        op = _pair(family, "rk4")
        fields = np.zeros((2, op.n, 3))
        fields[..., op.scalar] = op.uv[..., 0]
        fields[0, :, list(op.vector)] = 1  # normal to x+y=1
        tangent = op.vector[0]
    # The two faces have different nodal permutations. Shared linear
    # traces and jumps purely in the normal direction both cancel.
    sensor = Sensor(op, np.arange(2))
    sensor.sample(fields)
    np.testing.assert_array_equal(sensor.finish().residual, 0)
    fields[0, :, tangent] += 1
    original = fields.copy()
    sensor.sample(fields.ravel())
    np.testing.assert_array_equal(fields, original)
    data = sensor.finish()
    assert np.all(data.residual > 0) and np.all(data.jump_fraction > 0)
    np.testing.assert_allclose(data.jump_fraction, data.smoothness)
    np.testing.assert_array_equal(data.h_marks(1, 1), [])
    assert len(data.h_marks(0, 0.5)) == 1


@pytest.mark.parametrize("dimension", [2, 3])
def test_modal_energy_and_sample_budget(dimension):
    policy, _, _ = _settings()
    # The polynomials below are orthogonal to P1 with the physical mass.
    if dimension == 2:
        op = _pair("TM", "rk4")
        op.pml_nodes[1] = True
        x = op.uv[0, :, 0]
        signal = x**2 - 0.8 * x + 0.1
        pilot = Pilot2D(op, policy, steps=65)
    else:
        op = _two_tets(2, "pec")
        x = (op.ref.nodes @ op.xyz)[0, :, 0]
        signal = x**2 - 2 * x / 3 + 1 / 15
        pilot = Pilot(policy, op, 65, 1, pml=SimpleNamespace(elements=[1]))
    fields = np.zeros((2, op.n, 3 if dimension == 2 else 6))
    fields[0, :, 0] = signal
    fields[1, :, :] = 1e8  # Must have no effect on either indicator.
    for i in range(65):
        if dimension == 2:
            pilot.sample(fields if pilot.needs_fields(i) else None)
        else:
            pilot.sample(fields, i)
    if dimension == 2:
        pilot.targets(op)
        ids = pilot.marked
    else:
        ids, _ = pilot.marks(1)
    assert pilot.count == 33
    np.testing.assert_array_equal(ids, [0])
    np.testing.assert_allclose(pilot.indicators.smoothness, [1])
    np.testing.assert_array_equal(pilot.indicators.jump_fraction, [0])
    orders, priority, _ = recommend(op, policy.hp, pilot.indicators)
    # Both triangles/tets use the same material, hence the same nearest
    # pilot cell. Boundary protection is applied later by configure().
    np.testing.assert_array_equal(orders, [1, 1])
    np.testing.assert_allclose(priority, 0, atol=2e-14)


def test_transfer_respects_material_even_across_a_shifted_interface():
    op = _pair("TE", "rk4")
    op.mesh.tri_group = ["a", "b"]
    # The geometrically closest samples belong to the other material.
    data = Indicators(
        op.xyz.mean(axis=1)[::-1],
        np.array(["a", "b"]),
        np.array([1.0, 0.25]),
        np.array([0.75, 0.02]),
        np.array([0.0, 0.02]),
    )
    orders, priority, smoothness = recommend(op, _DegreePolicy(), data)
    np.testing.assert_array_equal(orders, [1, 2])
    np.testing.assert_allclose(smoothness, data.smoothness)
    assert 0 <= priority[0] < priority[1] <= 1
    np.testing.assert_array_equal(data.h_marks(0.1, 1), [0])


def test_protected_cells_do_not_take_the_last_available_promotion():
    op = _pair("TE", "rk4")
    hp = _DegreePolicy(refine_fraction=0.5)
    orders, _, _ = recommend(op, hp, protected=np.array([True, False]))
    assert orders[1] == 2


def test_quiet_and_nonfinite_pilots():
    op = _pair("TE", "rk4")
    sensor = Sensor(op, np.arange(2))
    policy = _DegreePolicy()
    for ids in (np.arange(2), np.array([], int)):
        quiet = Sensor(op, ids).finish()
        assert not len(quiet.h_marks(0.1, 1))
        np.testing.assert_allclose(recommend(op, policy, quiet), recommend(op, policy))
    sensor.sample(np.full((op.k, op.n, 3), np.nan))
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        sensor.finish()


def test_curved_interface_uses_mapped_metrics_and_physical_fields():
    op = _mesh(2, 2)
    ids = np.arange(op.k)
    sensor = Sensor(op, ids)
    # x is a common linear field. E is continuous despite a jump in epsilon.
    state = np.zeros((op.k, op.n, 6))
    state[..., 0] = (op.ref.nodes @ op.xyz)[..., 0]
    sensor.sample(state)
    np.testing.assert_array_equal(sensor.finish().residual, 0.0)
    state[1, :, 1] = 0.5
    sensor.sample(state)
    data = sensor.finish()
    np.testing.assert_array_equal(data.jump_fraction > 0, [True, True, False])
    np.testing.assert_allclose(data.smoothness, data.jump_fraction)


@pytest.mark.parametrize("dim", [2, 3])
def test_shared_affine_filters_match_physical_mass_projection(dim):
    op = _pair("TM", "rk4", p=3) if dim == 2 else _two_tets(3, "pec")
    ids = np.arange(op.k)
    sensor = Sensor(op, ids)
    assert sensor.mass.strides[0] == sensor.high_pass.strides[0] == 0
    state = np.random.default_rng(88).normal(size=(op.k, op.n, 3 if dim == 2 else 6))
    sensor.sample(state)
    physical = op.mass if dim == 2 else mass_matrices(op, ids)
    basis = Simplex(2, dim).basis(op.ref.nodes)
    cross = basis.T @ physical
    high = state - basis @ np.linalg.solve(cross @ basis, cross @ state)
    for signal, energy in ((state, sensor.total), (high, sensor.tail)):
        expected = (signal * (physical @ signal)).sum(axis=(1, 2))
        np.testing.assert_allclose(sensor.volume * energy, expected, rtol=1e-13)


def test_work_guard_includes_local_steps_and_storage():
    hp = SimpleNamespace(storage="compact", offsets=np.array([0, 3, 9]))
    plan = SimpleNamespace(op=SimpleNamespace(k=2, n=6, hp=hp), dt=0.1, strides=np.array([1, 2]))
    assert cost(plan) == pytest.approx(10)
    hp.storage = "expanded"
    assert cost(plan) == pytest.approx(15)


def _solve(path, dim, budget, gpu=None, metal=None):
    h = (
        False
        if budget is None
        else g.DGTDMeshRefinement(max_work_ratio=budget, target_size=0.0011 if dim == 3 else 0.009)
    )
    if dim == 2:
        scene = _scene("TM", "z", refine=h)
        scene.add(g.OMPThreads(n=2))
    else:
        scene = scene_for(h, method="rk4")
    region = scene.dgtd_domain
    region.solver = with_orders(region.solver, hp_refinement=True)
    with h5py.File(run(scene, path, gpu=gpu, metal=metal)) as h5:
        dg = h5["dgtd"]
        info = dg["mesh_refinement"]
        step = info["pass_1"]
        assert step.attrs["hp_pilot_degree"] == 2 and step.attrs["indicator"] == "hp"
        assert 0 < step.attrs["samples"] <= 33
        assert step["hp_centers"].attrs["units"] == "m"
        assert np.all(np.isfinite(step["hp_residual"][:])) and step["hp_residual"][:].max() > 0
        assert np.max(step["hp_smoothness"][:]) > 0.1
        assert np.max(step["hp_jump_fraction"][:]) > 0
        hp = dg["hp"]
        assert hp.attrs["strategy"] == "pilot" and hp.attrs["dof_ratio"] < 1
        orders = hp["orders"][:]
        assert np.unique(orders).tolist() == [1, 2]
        assert np.all(orders[hp["protected"][:]] == 2)
        if budget is None:
            assert "candidate_dt" not in step.attrs
        elif budget == 1:
            assert step.attrs["reason"] == "work budget exceeded"
        else:
            assert step.attrs["accepted"]
            assert step.attrs["candidate_mesh_sha256"] == dg.attrs["mesh_sha256"]
        assert (dg.attrs["mesh_sha256"] != info.attrs["base_mesh_sha256"]) == bool(
            step.attrs["accepted"]
        )
        assert np.isfinite(dg["final_fields"][:]).all()
        return orders, step["hp_smoothness"][:], h5["rxs/rx1/Ez"][:]


@requires_gmsh
@pytest.mark.parametrize("dimension", [2, 3])
def test_remesh_applies_pilot_orders(tmp_path, dimension):
    _solve(tmp_path / "accepted", dimension, 12)


@requires_gmsh
@pytest.mark.parametrize("dimension", [2, 3])
def test_rejected_h_preserves_pilot_orders_and_fresh_fields(tmp_path, dimension):
    base = _solve(tmp_path / "p", dimension, None)
    guarded = _solve(tmp_path / "guard", dimension, 1)
    for expected, actual in zip(base, guarded):
        np.testing.assert_allclose(actual, expected, rtol=5e-10, atol=1e-14)


@requires_gmsh
@pytest.mark.parametrize("dimension", [2, 3])
def test_imported_mesh_runs_same_physical_pilot(tmp_path, dimension):
    path = tmp_path / "base.dgtd.msh"
    for preview in (True, False):
        model = g.Scene()
        model.add(g.TimeWindow(iterations=15))
        model.add(g.OMPThreads(n=1))
        if dimension == 2:
            model.add(g.DomainMode(mode="TM"))
            domain = g.DGTDDomain((0, 0, 0), (0.03, 0.03, np.inf))
            point = (0.013, 0.014, np.inf)
        else:
            domain = g.DGTDDomain((0, 0, 0), (0.03,) * 3)
            point = (0.013, 0.014, 0.015)
        if preview:
            domain.add(g.DGTDMesh("coarse", max_frequency=2e9, max_size=0.01, geometry_order=1))
        else:
            original = path.read_bytes()
            domain.add(g.GmshGeometry(path))
            domain.add(OrderSolver(field_order=3, hp_refinement=True))
            domain.add(g.Waveform(wave_type="sine", amp=1, freq=2e9, id="pulse"))
            domain.add(g.HertzianDipole(point, "z", "pulse"))
        model.add(domain)
        result = run(model, tmp_path / ("base" if preview else "solution"), preview=preview)
    assert path.read_bytes() == original
    with h5py.File(result) as f:
        dg = f["dgtd"]
        report = dg["mesh_refinement/pass_1"]
        assert report.attrs["pilot_mesh_sha256"] == dg.attrs["mesh_sha256"]
        assert dg.attrs["geometry_order"] == 1 and dg.attrs["order"] == 3
        assert report.attrs["hp_pilot_degree"] == 2 and np.any(report["hp_residual"][:])
        assert "candidate_dt" not in report.attrs
        assert dg["hp"].attrs["strategy"] == "pilot"
        assert np.any(dg["final_fields"][:])


@requires_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize("dimension", [2, 3])
def test_pilot_cuda_parity(tmp_path, gpu_device, dimension):
    cpu = _solve(tmp_path / "cpu", dimension, 12)
    gpu = _solve(tmp_path / "gpu", dimension, 12, gpu=[gpu_device])
    for expected, actual in zip(cpu, gpu):
        np.testing.assert_allclose(actual, expected, rtol=5e-9, atol=1e-11)

@requires_gmsh
@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("dimension", [2, 3])
def test_pilot_metal_parity(tmp_path, metal_dgtd_device, dimension):
    orders, smoothness, trace = _solve(tmp_path / "cpu", dimension, 12)
    actual, scores, samples = _solve(tmp_path / "metal", dimension, 12, metal=True)
    np.testing.assert_array_equal(actual, orders)
    np.testing.assert_allclose(scores, smoothness, rtol=1e-4, atol=1e-5)
    assert np.linalg.norm(samples - trace) < 5e-5 * np.linalg.norm(trace)


def test_hp_jump_integrates_physical_tangential_trace_with_edge_measure():
    op = _pair("TM", "rk4", p=2)
    fields = np.zeros((2, op.n, 3))
    # The diagonal face runs from (1, 0) to (0, 1). The exact integral
    # of a squared quadratic trace x^4 along this edge is sqrt(2)/5.
    fields[0, :, op.scalar] = op.uv[0, :, 0] ** 2
    sensor = Sensor(op, np.arange(2))
    sensor.sample(fields)
    np.testing.assert_allclose(sensor.jump, np.sqrt(2) / (5 * op.perimeter))
