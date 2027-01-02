"""Cross-check optimization controls, work guards and observation-weighted selection."""

from dataclasses import replace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_goal import _transport, influence
from gprMax.dgtd.hp_selection import Indicators, _centers, _materials
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import with_orders
from testing.dgtd.hp_refinement.optimization.run import PROFILE, study
from testing.dgtd.hp_refinement.volume.run import cube
from tests.dgtd.test_mesh_refinement import requires_gmsh, run, scene_for
from tests.dgtd.test_standalone2d import _pair

BASE = _DegreePolicy(selector="cost", refine_fraction=1 / 3)


@pytest.mark.parametrize(
    "options",
    [
        {"cost_profile": ""},
        {"cost_profile": True},
        {"neighbor_weight": True},
        {"neighbor_weight": np.nan},
        {"neighbor_weight": -1},
        {"goal": "wrong"},
        {"goal_radius": 0.1},
        {"goal_strength": None},
        {"goal": "ports", "goal_strength": -2},
        {"goal": "receivers", "goal_radius": np.inf},
        {"goal": "ports", "goal_radius": False},
        {"selector": "legacy", "neighbor_weight": 1},
        {"selector": "legacy", "goal": "all"},
        {"selector": "legacy", "cost_profile": PROFILE},
        {"work_reference": "uniform"},
        {"work_reference": "arithmetic", "max_work_ratio": 0.3},
        {"selector": "legacy", "work_reference": "arithmetic"},
    ],
)
def test_validation(options):
    with pytest.raises(ValueError):
        replace(BASE, **options)


def test_profile_rejects_wrong_integrator_or_dimension():
    policy = replace(BASE, cost_profile=PROFILE)
    op = cube(1, 3)
    op.spec.time_integrator = "ab3"
    for other in [op, _pair("TM", "rk4")]:
        with pytest.raises(ValueError, match="native 3D RK4"):
            WorkModel(other, policy)


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("goal", [None, "receivers"])
def test_arithmetic_budget_has_fallback(n, goal):
    from testing.dgtd.hp_refinement.selection.run import pilot

    op = cube(n, 6)
    indicators = pilot(n, 1)
    objects = [g.Rx((0.37, 0.74, 0.55))]
    op.spec.hp_refinement = BASE
    old = configure(op, objects, pilot=indicators)
    policy = replace(BASE, cost_profile=PROFILE, work_reference="arithmetic", goal=goal)
    op.spec.hp_refinement = policy
    selected = configure(op, objects, pilot=indicators)
    np.testing.assert_array_equal(selected.estimates["arithmetic_orders"], old.orders)
    stats = selected.selection
    assert stats["budget_source"] == "arithmetic"
    assert stats["work_budget"] == pytest.approx(WorkModel(op, policy).total(old.orders))
    assert stats["predicted_work"] <= stats["work_budget"] * (1 + 1e-12)
    assert stats["predicted_error"] <= stats["arithmetic_error"]


@pytest.mark.parametrize("floor", [1, 3, 5, 6])
@pytest.mark.parametrize("weight", [0, 1])
def test_profile_limits_and_exact_marginals(floor, weight):
    op = cube(2, 6)
    policy = replace(BASE, min_order=floor, cost_profile=PROFILE, neighbor_weight=weight)
    op.spec.hp_refinement = policy
    model = WorkModel(op, policy)
    hp = configure(op, [], protected=[1, 12])
    assert hp.orders.min() >= floor and hp.orders[1] == hp.orders[12] == 6
    stats = hp.selection
    np.testing.assert_allclose(stats["predicted_work"], model.total(hp.orders))
    assert stats["predicted_work"] <= stats["work_budget"] * (1 + 1e-12)
    assert stats["predicted_error"] <= stats["legacy_error"]
    assert stats["cost_profile"] == model.profile.name
    assert stats["launch_work"] > 0 and ("mixed_faces" in stats) == bool(weight)
    # Include both introducing a new group and retiring a singleton.
    for degrees in [np.full(op.k, floor), hp.orders, np.r_[1, 2, 4, 5, np.full(op.k - 4, 3)]]:
        before = model.total(degrees)
        marginal = model.marginal(degrees)
        for k, p in enumerate(degrees):
            if p == 6:
                assert np.isinf(marginal[k])
                continue
            after = degrees.copy()
            after[k] += 1
            delta = model.total(after) - before
            price = (model.cost[k, p + 1] - model.cost[k, p]) * model.frequency(degrees)[k]
            assert marginal[k] == pytest.approx(max(price, delta), rel=1e-9)


@pytest.mark.parametrize("dimension", [2, 3])
def test_adjoint_reciprocity_and_target_reach(dimension):
    op = cube(2, 4) if dimension == 3 else _pair("TE", "rk4", 4)
    policy = replace(BASE, goal="receivers", goal_radius=0.14)
    point = (0.14, 0.23, 0.31 if dimension == 3 else np.inf)
    x = np.array([0.1, 0, 0])
    weight, seed, scale = influence(op, [g.RxArray(point, tuple(point + x), tuple(x))], policy)
    assert seed.sum() == pytest.approx(1)
    assert weight.max() == pytest.approx(1 + policy.goal_strength)
    assert np.all(weight >= 1) and weight.min() < weight.max()
    matrix = _transport(op, scale).toarray()
    dual = np.linalg.solve(matrix.T, seed)
    np.testing.assert_allclose(weight, 1 + policy.goal_strength * dual / dual.max(), rtol=2e-7)
    probe = np.arange(op.k)
    assert np.dot(dual, probe) == pytest.approx(np.dot(seed, np.linalg.solve(matrix, probe)))


def test_pec_disconnects_sensitivity_and_loss_reduces_it():
    op = _pair("TM", "rk4", 4)
    policy = replace(BASE, goal="receivers")
    rx = g.Rx((0.25, 0.25, np.inf))
    weight, _, _ = influence(op, [rx], policy)
    op.medium[1, 2] = 10
    damped, _, _ = influence(op, [rx], policy)
    assert weight[1] > damped[1] > 1
    op.plus[:] = -1
    isolated, _, _ = influence(op, [rx], policy)
    np.testing.assert_allclose(isolated, [9, 1])


def test_goal_changes_refinement_location():
    op = _pair("TM", "rk4", 3)
    policy = replace(BASE, goal="receivers", min_order=2, refine_fraction=0.5)
    op.spec = replace(op.spec, hp_refinement=policy)
    pilot = Indicators(_centers(op), _materials(op), np.ones(2), np.full(2, 0.25), np.zeros(2))
    for k in [0, 1]:
        x, y = _centers(op)[k]
        hp = configure(op, [g.Rx((x, y, np.inf))])
        assert hp.orders[k] == 3 and hp.orders[1 - k] == 2
        assert pilot.h_marks(0.1, 0.5, policy=policy, goal_op=op).tolist() == [k]
        np.testing.assert_array_equal(pilot.report()["hp_goal_weight"], hp.estimates["goal_weight"])


@pytest.mark.parametrize("dim", [2, 3])
def test_lumped_wave_goals_and_empty_targets(dim):
    op = cube(2, 4) if dim == 3 else _pair("TM", "rk4", 4)
    if dim == 3:
        op.spec.feed_frequency = 3e9
    points = (
        [(0.15, 0.2, 0.25), (0.8, 0.85, 0.75)]
        if dim == 3
        else [(0.15, 0.2, np.inf), (0.8, 0.85, np.inf)]
    )
    terminals = [g.VoltageSource(xyz, "z", r, "pulse") for xyz, r in zip(points, [50, 100])]
    ports = replace(BASE, goal="ports")
    _, v, _ = influence(op, terminals, ports)
    _, s, _ = influence(op, terminals, replace(ports, goal="s_parameters"))
    assert np.count_nonzero(v) == np.count_nonzero(s) == 2
    ratio = s[v > 0] / v[v > 0]
    assert ratio.max() / ratio.min() == pytest.approx(2.0)
    _, both, _ = influence(op, [*terminals, g.Rx(points[0])], replace(ports, goal="all"))
    assert both.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="matching observations"):
        influence(op, [], ports)


@requires_gmsh
def test_goal_replay_restores_only_forward_pilot(tmp_path):
    mesh = g.DGTDMeshRefinement(max_work_ratio=12, target_size=0.0011)
    seen = []
    for goal in ("receivers", "s_parameters"):
        scene = scene_for(mesh, method="rk4")
        region = scene.dgtd_domain
        policy = replace(BASE, goal=goal, pilot_cache=tmp_path / "cache", neighbor_weight=1)
        region.solver = with_orders(region.solver, hp_refinement=policy)
        with h5py.File(run(scene, tmp_path / goal)) as out:
            hp = out["dgtd/hp"]
            assert hp.attrs["goal"] == goal
            assert hp["goal_seed"][:].sum() == pytest.approx(1)
            step = out["dgtd/mesh_refinement/pass_1"]
            assert bool(step.attrs["pilot_cache_hit"]) == bool(seen)
            assert np.max(step["hp_goal_weight"][:]) > 1
            seen.append((step["hp_residual"][:], step["hp_goal_weight"][:]))
    np.testing.assert_array_equal(seen[0][0], seen[1][0])
    assert not np.allclose(seen[0][1], seen[1][1])


@requires_gmsh
@pytest.mark.gpu
def test_calibrated_compact_cuda_replay(tmp_path, gpu_device):
    from .test_hp_volume import _run

    policy = replace(BASE, cost_profile=PROFILE, goal="receivers", pilot_cache=tmp_path / "cache")
    cpu = _run(tmp_path / "cpu", "rk4", 6, policy, iterations=12)
    for key in ("cold", "replay"):
        actual = _run(tmp_path / key, "rk4", 6, policy, gpu=[gpu_device], iterations=12)
        for ref, value in zip(cpu, actual):
            np.testing.assert_allclose(value, ref, rtol=1e-9, atol=np.max(np.abs(ref)) * 1e-10)
        with h5py.File(tmp_path / f"{key}.h5") as f:
            assert bool(f["dgtd/mesh_refinement/pass_1"].attrs["pilot_cache_hit"]) == (
                key == "replay"
            )
            assert f["dgtd/hp"].attrs["storage"] == "compact"


def test_comparison_smoke():
    rows = {r["policy"]: r for r in study(1, 1, PROFILE)}
    assert len(rows) == 9
    assert rows["P6"]["field_error"] < rows["P5"]["field_error"]
    assert rows["matched"]["predicted_ms"] <= rows["current"]["predicted_ms"] * (1 + 1e-12)
    assert all(r["loop_ms"] > 0 and r["probe_error"] >= 0 for r in rows.values())
