"""Validate the LTS calibration on raw observations and real compact schedules."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_calibration import LTSCalibration, load_profile
from gprMax.dgtd.hp_lts_work import optimize_schedule
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.lts import ab_step_limits, dyadic_strides
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.lts import calibrate_lts
from testing.dgtd.hp_refinement.volume.run import cube

PROFILE = Path(calibrate_lts.__file__).parent / "results" / "calibration-lts-titan-rtx.json"


@pytest.mark.gpu
def test_lts_device_sweep(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver

    import gprMax.config as config

    device = driver.Device(gpu_device)
    context = device.make_context()
    monkeypatch.setattr(config, "sim_config", None, raising=False)
    try:
        args = SimpleNamespace(output=tmp_path / "lts.json", n=5, stages=3, repeats=3, validate=[2])
        calibrate_lts.measure(device, args)
        profile = load_profile(args.output)
        assert isinstance(profile, LTSCalibration)
        assert profile.name == device.name()
        with (tmp_path / "lts-validation.csv").open() as f:
            samples = list(csv.DictReader(f))
        assert len(samples) == 20
        assert {r["cap"] for r in samples} == {"1", "8"}
        assert all(0 < float(r["measured_us"]) < np.inf for r in samples)
        assert any(float(r["exchange_us"]) > 0 for r in samples)
    finally:
        context.pop()
        context.detach()


def _observations():
    with PROFILE.with_suffix(".csv").open() as raw:
        reader = csv.reader(raw)
        next(reader)
        for kind, p, q, count, ratio, stages, *values in reader:
            assert int(stages) == 12 and len(values) == 9
            yield kind, int(p), int(q), int(count), int(ratio), np.array(values, float)


def test_raw_lts_measurements_reproduce_profile():
    rows = list(_observations())
    assert len(rows) == 360
    for part in calibrate_lts.AUXILIARY[1:]:
        assert {r[4] for r in rows if r[0] == part} == {2, 4, 8}
    expected = load_profile(PROFILE)
    actual = calibrate_lts.fit(expected.name, rows)
    assert isinstance(expected, LTSCalibration)
    for key in ("volume", "launch", "face", "history", "exchange", "overhead"):
        np.testing.assert_allclose(
            getattr(actual, key), getattr(expected, key), rtol=1e-10, atol=1e-13
        )
    assert np.count_nonzero(actual.face) == 30
    assert actual.history > 0 and np.all(actual.exchange > 0)


def test_lts_holdout_timings():
    with PROFILE.with_name(PROFILE.stem + "-validation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100
    with PROFILE.with_name(PROFILE.stem + "-levels.csv").open() as f:
        levels = list(csv.DictReader(f))
    assert len(levels) == 200
    policy = _DegreePolicy(selector="cost", cost_profile=PROFILE)
    models = {}
    for row in rows + levels:
        measured = np.median([float(v) for k, v in row.items() if k.startswith("sample")])
        predicted = sum(
            float(row[k + "_us"]) for k in ("maxwell", "face", "history", "exchange", "launches")
        )
        assert np.isfinite(predicted) and predicted > 0
        assert measured == pytest.approx(float(row["measured_us"]))
        assert predicted == pytest.approx(float(row["predicted_us"]))
        assert abs(predicted / measured - 1) == pytest.approx(float(row["relative_error"]))
        assert sum(int(row[f"stride{s}"]) for s in (1, 2, 4, 8)) == 6 * int(row["n"]) ** 3
        if int(row["cap"]) == 1:
            assert float(row["exchange_us"]) == 0
        # Reconstruct each held-out map independently of the GPU and
        # compare the selector's pricing with exact schedule enumeration.
        key = int(row["n"]), int(row["cap"])
        if key not in models:
            n, cap = key
            op = cube(n, 6)
            op.spec.time_integrator = "lts-ab3"
            op.spec.lts_levels = cap.bit_length()
            models[key] = op, WorkModel(op, policy)
        op, model = models[key]
        orders = calibrate_lts.validation_orders(op, list(map(int, row["degrees"])), row["layout"])
        clock = model.frequency(orders).max()
        assert model.total(orders) / clock == pytest.approx(predicted, rel=1e-12)

    # Compare the production cap choice against raw kernel counts in
    # every nontrivial schedule. Ignore duplicate caps on the same map.
    choices = list(calibrate_lts.compare_levels(levels))
    assert len(choices) == 33
    for chosen, best, baseline in choices:
        assert float(best["measured_us"]) <= min(float(chosen["measured_us"]), baseline)
        op, model = models[int(chosen["n"]), 8]
        op.spec.hp_refinement = _DegreePolicy(
            selector="cost", cost_profile=PROFILE, auto_lts_levels=True
        )
        orders = calibrate_lts.validation_orders(
            op, list(map(int, chosen["degrees"])), chosen["layout"]
        )
        op.hp = SimpleNamespace(orders=orders, selection={}, estimates={})
        rates = model.frequency(orders)
        strides = np.rint(rates.max() / rates).astype(np.uint8)
        result = optimize_schedule(op, strides, 1 / rates.max())
        np.testing.assert_array_equal(result, np.minimum(strides, int(chosen["cap"])))
        assert op.hp.selection["selected_lts_levels"] == int(chosen["cap"]).bit_length()
        cost = op.hp.selection["scheduled_work"] / rates.max()
        assert cost == pytest.approx(float(chosen["predicted_us"]), rel=1e-12)
    assert any(int(row["stride8"]) for row in rows)


@pytest.mark.parametrize("part", calibrate_lts.AUXILIARY)
def test_lts_missing_observations(part):
    with pytest.raises(ValueError, match=part):
        calibrate_lts.fit("invalid", [row for row in _observations() if row[0] != part])


@pytest.mark.parametrize("invalid", [np.inf, np.nan, 0.0, -1.0])
def test_lts_invalid_observation(invalid):
    with pytest.raises(ValueError, match="positive finite"):
        calibrate_lts.fit("invalid", [("history", 0, 0, 1024, 1, [1.0, invalid, 1.0])])


@pytest.mark.parametrize("levels", [1, 2, 3, 4])
def test_prediction_matches_real_schedule(levels):
    op = cube(4, 6)
    op.spec.time_integrator = "lts-ab3"
    op.spec.lts_levels = levels
    policy = _DegreePolicy(selector="cost", cost_profile=PROFILE)
    model = WorkModel(op, policy)
    orders = np.random.default_rng(53).integers(1, 7, op.k)
    op.spec.hp_refinement = _DegreePolicy(orders=orders)
    configure(op, [])
    limits = ab_step_limits(op, [])
    strides = dyadic_strides(limits, limits.min(), 2 ** (levels - 1))
    np.testing.assert_allclose(model.frequency(orders), 1 / (strides * limits.min()))
    parts = calibrate_lts.predict(load_profile(PROFILE), op, strides)
    assert (parts["exchange"] > 0) == (levels > 1)
    assert model.total(orders) * limits.min() == pytest.approx(sum(parts.values()), rel=1e-12)
