"""Directed trace costs, exact repricing and constrained degree repair."""

from dataclasses import replace
from math import comb

import numpy as np
import pytest

from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_calibration import Calibration
from gprMax.dgtd.hp_neighbors import _prefix_work, refine
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.optimization.neighbors_planar import compare
from testing.dgtd.hp_refinement.volume.run import cube
from tests.dgtd.test_standalone2d import _pair


def _asymmetric_profile(tmp_path):
    p = np.arange(7, dtype=float)
    face = np.outer(p**2, p) * 0.03
    np.fill_diagonal(face, 0)
    path = tmp_path / "profile.json"
    Calibration("test", p**2, face, 0.5 * p).save(path)
    return path


@pytest.mark.parametrize("mode", ["TM", "TE"])
def test_planar_charge_uses_receiving_frequency_and_skips_walls(mode):
    op = _pair(mode, "rk4", 5)
    policy = _DegreePolicy(selector="cost", neighbor_weight=2)
    model = WorkModel(op, policy)
    costs = model.neighbors
    frequency = np.array([1.0, 4.0])
    orders = np.array([2, 5])
    assert costs.mixed_faces(orders) == 1
    # F2=3 and F5=6. Five RK stages each trace three components.
    np.testing.assert_allclose(costs.local(orders, frequency), frequency * 2 * 5 * 3 * 3 * 6)
    np.testing.assert_array_equal(costs.local(np.array([4, 4]), frequency), 0)
    assert costs.mixed_faces(5) == 0
    assert model.total(5) == WorkModel(op, None).total(5)


def test_calibrated_directions_are_distinct_and_scaled_once(tmp_path):
    op = cube(1, 6)
    policy = _DegreePolicy(selector="cost", cost_profile=_asymmetric_profile(tmp_path))
    model = WorkModel(op, policy)
    orders = np.full(op.k, 3)
    orders[0] = 6
    edges = op.plus[0, :, 0] // op.n
    expected = np.zeros(op.k)
    expected[0] = 2 * model.profile.face[6, 3]
    expected[edges[edges >= 0]] = model.profile.face[3, 6]
    assert model.neighbors.mixed_faces(orders) == 2
    freq = np.arange(1, op.k + 1)
    np.testing.assert_allclose(model.neighbors.local(orders, freq), expected * freq * 5)
    plain = WorkModel(op, replace(policy, neighbor_weight=0))
    assert plain.neighbors is None
    np.testing.assert_allclose(
        model.local(orders) - plain.local(orders), expected * model.frequency(orders) * 5
    )


@pytest.mark.parametrize("kind", ["lts-ab3", "rk4", "calibrated"])
def test_marginal_and_ranked_path_agree_with_exhaustive_repricing(tmp_path, kind):
    op = cube(2, 6)
    op.spec.time_integrator = "rk4" if kind == "calibrated" else kind
    policy = _DegreePolicy(
        selector="cost",
        neighbor_weight=2.5,
        cost_profile=_asymmetric_profile(tmp_path) if kind == "calibrated" else None,
    )
    model = WorkModel(op, policy, fast=[1, 7])
    rng = np.random.default_rng(101)
    old = rng.integers(1, 6, op.k)
    old[0] = 5
    baseline = model.total(old)
    marginal = model.marginal(old)
    for k, p in enumerate(old):
        new = old.copy()
        new[k] += 1
        floor = (model.cost[k, p + 1] - model.cost[k, p]) * model.frequency(old)[k]
        assert marginal[k] == pytest.approx(max(floor, model.total(new) - baseline), rel=1e-11)

    # The path changes both ends of faces, adds P6, and drops P1 and P2.
    new = rng.integers(3, 7, op.k)
    ids = rng.permutation(op.k)
    clock = model.rate[:, 6].max()
    path = _prefix_work(model, old, new, ids, clock)
    orders = old.copy()
    for k, charge in zip(ids, path):
        orders[k] = new[k]
        base = model.at_rate(orders, clock)
        extra = model.neighbors.local(orders, model.frequency(orders, clock))
        launch = model.launch[np.unique(orders)].sum() * clock
        assert charge == pytest.approx(base.sum() + extra.sum() + launch, rel=1e-11)


def test_repair_removes_isolated_promotion_at_equal_error():
    # Six tetrahedra form a ring around the body diagonal. Keeping an adjacent
    # P3 pair needs two mixed faces. Any separated pair would need four.
    op = cube(1, 3)
    policy = _DegreePolicy(selector="cost", neighbor_weight=2)
    model = WorkModel(op, policy)
    links = op.plus[:, :, 0] // op.n
    neighbor = links[0, links[0] >= 0][0]
    isolated = next(
        k
        for k in range(1, op.k)
        if k != neighbor and k not in links[0] and k not in links[neighbor]
    )
    minimum = np.full(op.k, 2, dtype=int)
    expected = minimum.copy()
    expected[[0, neighbor]] = 3
    trial = expected.copy()
    trial[isolated] = 3
    errors = np.tile([1.0, 1.0, 0.5, 0.1], (op.k, 1))
    counts = np.array([comb(p + 3, 3) for p in range(4)])
    orders = refine(
        model,
        errors,
        minimum,
        trial,
        np.ones(op.k, bool),
        3,
        counts,
        model.total(expected),
        counts[trial].sum(),
        model.rate[:, 3].max(),
    )
    np.testing.assert_array_equal(orders, expected)
    assert model.neighbors.mixed_faces(trial) == 4
    assert model.neighbors.mixed_faces(orders) == 2


@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_neighbour_policy_respects_hard_budgets_and_pins(method):
    op = cube(3, 6)
    op.spec.time_integrator = method
    policy = op.spec.hp_refinement = _DegreePolicy(
        selector="cost",
        neighbor_weight=3,
        min_order=3,
        refine_fraction=0.08,
        max_work_ratio=0.43,
        max_dof_ratio=0.61,
        pilot=False,
    )
    hp = configure(op, [], protected=[1, 3])
    assert np.all(hp.orders[hp.protected] == 6) and np.all(hp.orders >= 3)
    assert np.sum(hp.orders[~hp.protected] == 6) <= np.ceil(
        (~hp.protected).sum() * policy.refine_fraction
    )
    assert hp.offsets[-1] <= op.k * op.n * policy.max_dof_ratio
    assert hp.selection["work_ratio"] <= policy.max_work_ratio + 1e-12
    assert hp.selection["mixed_faces"] > 0
    assert hp.estimates["face_work"].sum() == pytest.approx(hp.selection["face_work_total"])
    assert hp.selection["predicted_work"] == pytest.approx(WorkModel(op, policy).total(hp.orders))
    np.testing.assert_array_equal(hp.orders, configure(op, [], protected=[1, 3]).orders)


def test_pointwise_and_full_field_comparison():
    data = {r["policy"]: r for r in compare("TM", 3, "lts-ab3", repeats=1)}
    assert set(data) == {"cost", "faces1", "faces4", "receiver", "receiver_faces1", "P5", "P6"}
    for row in data.values():
        assert 0 < row["relative_l2"] < 1e-3
        assert 0 < row["receiver_error"] < 1e-3
        assert 0 < row["loop_seconds"] and row["energy_ratio"] == pytest.approx(1, abs=1e-5)
        assert row["steps"] * row["dt"] == pytest.approx(row["duration"])
    assert data["P5"]["mixed_faces"] == data["P6"]["mixed_faces"] == 0
    assert data["faces1"]["mixed_faces"] > 0
