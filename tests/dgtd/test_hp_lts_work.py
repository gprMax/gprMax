"""Exact pricing of compact AB3 schedules during degree selection."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_calibration import LTSCalibration, load_profile
from gprMax.dgtd.hp_lts_work import optimize_schedule
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.volume.run import cube

PROFILE = (
    Path(__file__).resolve().parents[2]
    / "testing/dgtd/hp_refinement/lts/results/calibration-lts-titan-rtx.json"
)
BASE = _DegreePolicy(selector="cost", cost_profile=PROFILE, min_order=2, refine_fraction=1 / 3)


def _cube(levels=4, n=2):
    op = cube(n, 6)
    op.spec.time_integrator = "lts-ab3"
    op.spec.lts_levels = levels
    return op


def test_lts_roundtrip(tmp_path):
    source = load_profile(PROFILE)
    exchange = source.exchange.copy()
    profile = replace(source, exchange=exchange)
    assert isinstance(profile, LTSCalibration)
    exchange[:] = 0
    np.testing.assert_array_equal(profile.exchange, source.exchange)
    target = tmp_path / "device.json"
    profile.save(target)
    assert json.loads(target.read_text()) == json.loads(PROFILE.read_text())
    with pytest.raises(ValueError):
        profile.overhead[0] = 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("history", np.inf),
        ("history", -1),
        ("history", False),
        ("history", [1]),
        ("exchange", [-1, 0, 0]),
        ("exchange", [1, 2]),
        ("exchange", [1, np.nan, 1]),
        ("overhead", [1, 2, 3]),
        ("overhead", [1, 2, -1, 4]),
        ("overhead", [True] * 4),
    ],
)
def test_lts_invalid_profile(key, value, tmp_path):
    raw = json.loads(PROFILE.read_text())
    raw[key] = value
    path = tmp_path / "test.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="DGTD"):
        load_profile(path)
    del raw[key]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Missing"):
        load_profile(path)


@pytest.mark.parametrize("levels", range(1, 5))
@pytest.mark.parametrize("weight", [0, 1, 2.5])
def test_lts_path_and_promotions_equal_full_repricing(levels, weight):
    op = _cube(levels)
    model = WorkModel(op, replace(BASE, neighbor_weight=weight), fast=[1, 2])
    rng = np.random.default_rng(420 + levels)
    # Exercise several changes of the critical cell, tied thresholds,
    # nonconsecutive tiers, and the appearance and retirement of launches.
    model.rate[:] = np.arange(7) * rng.choice([1, 2, 4, 8], (op.k, 1))
    orders = rng.integers(1, 6, op.k, dtype=np.int32)
    orders[model.rate[:, 1] == 8] = 1
    clock = model.rate[:, 6].max()
    ids = np.concatenate(
        (rng.permutation(op.k), rng.integers(0, op.k, 2 * op.k), rng.permutation(op.k))
    )
    degrees = rng.integers(1, 7, len(ids))
    degrees[-op.k :] = 6
    path = model.lts.path(model, orders, ids, degrees, clock)
    current = orders.copy()
    for k, p, predicted in zip(ids, degrees, path):
        current[k] = p
        assert predicted == pytest.approx(model.local(current, clock=clock).sum(), rel=1e-11)
    assert model.lts.path(model, orders, ids[:0], degrees[:0], clock).size == 0
    start = model.total(orders)
    base = model.rate[model.cells, orders].max()
    requested = np.maximum(base, model.rate[model.cells, orders + 1])
    raw = model.lts.marginal(model, orders, orders + 1, base, requested)
    guarded = model.marginal(orders)
    frequency = model.frequency(orders)
    for k, p in enumerate(orders):
        updated = orders.copy()
        updated[k] += 1
        delta = model.total(updated) - start
        floor = (model.cost[k, p + 1] - model.cost[k, p]) * frequency[k]
        assert raw[k] == pytest.approx(delta, abs=1e-9, rel=1e-10)
        assert guarded[k] == pytest.approx(max(floor, delta), rel=1e-9)


@pytest.mark.parametrize("levels", [1, 2, 3, 4])
@pytest.mark.parametrize("weight", [None, 0])
def test_lts_guard_and_optional_tier_cap(levels, weight):
    op = _cube(levels, n=3)
    op.spec.hp_refinement = policy = replace(
        BASE,
        work_reference="arithmetic",
        auto_lts_levels=True,
        neighbor_weight=weight,
        max_dof_ratio=0.8,
    )
    hp = configure(op, [], protected=[2])
    model = WorkModel(op, policy)
    assert hp.orders[2] == 6
    assert hp.offsets[-1] <= op.k * op.n * 0.8
    assert hp.selection["predicted_error"] <= hp.selection["arithmetic_error"]
    assert model.total(hp.orders) <= model.total(hp.estimates["arithmetic_orders"]) * (1 + 1e-12)
    assert model.total(hp.orders) == pytest.approx(hp.selection["predicted_work"])
    # Compare all caps against fresh, independent models at the rounded clock.
    clock = model.rate[model.cells, hp.orders].max() * 1.08
    steps = np.rint(clock / model.frequency(hp.orders, clock)).astype(np.uint8)
    steps[0] = 1
    selected = optimize_schedule(op, steps, 1 / clock)
    assert np.all(selected <= steps)
    assert selected[0] == 1
    prices = hp.estimates["level_work"]
    assert hp.selection["scheduled_work"] == min(prices)
    for index, price in enumerate(prices):
        op.spec.lts_levels = index + 1
        other = WorkModel(op, policy, fast=[0])
        assert price == pytest.approx(other.local(hp.orders, clock=clock).sum(), rel=1e-12)


def test_auto_level_cap_requires_correct_profile():
    with pytest.raises(ValueError, match="auto_lts_levels"):
        replace(BASE, auto_lts_levels="yes")
    with pytest.raises(ValueError, match="auto_lts_levels"):
        replace(BASE, cost_profile=None, auto_lts_levels=True)
    rk = PROFILE.parents[2] / "optimization" / "results" / "calibration-titan-rtx.json"
    with pytest.raises(ValueError, match="auto_lts_levels"):
        WorkModel(cube(1, 6), replace(BASE, auto_lts_levels=True, cost_profile=rk))


def test_moving_source_reprices_a_frozen_lts_schedule():
    from gprMax import HertzianDipole
    from gprMax.dgtd.hp_work import reprice

    op = _cube()
    orders = np.ones(op.k, dtype=int)
    orders[0] = 6
    initial = WorkModel(op, BASE)
    original = initial.local(orders)
    saved = dict(predicted_work=original.sum(), work_budget=original.sum())
    records = dict(element_work=original)
    initial.lts.report(initial, orders, saved, records)
    source_cell = np.argmax(records["predicted_stride"])
    assert records["predicted_stride"][source_cell] > 1
    source = HertzianDipole(
        p1=tuple(op.xyz[source_cell].mean(axis=0)), polarisation="z", waveform_id="drive"
    )
    selection, values = reprice(
        op, BASE, orders, saved, records, fast=None, objects=[source], pml=None
    )
    repriced = WorkModel(op, BASE, fast=[source_cell])
    assert selection["current_work"] == pytest.approx(repriced.total(orders))
    assert not np.allclose(original, values["current_element_work"])
    np.testing.assert_allclose(values["current_element_work"], repriced.local(orders))
    np.testing.assert_array_equal(values["element_work"], original)
    assert selection["predicted_work"] == saved["predicted_work"]
