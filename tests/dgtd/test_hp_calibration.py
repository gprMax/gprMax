"""Calibration uses the same ordered transfers and units as the hp work model."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.hp_calibration import Calibration, load_profile
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.optimization import calibrate
from testing.dgtd.hp_refinement.volume.run import cube

PROFILE = Path(calibrate.__file__).parent / "results" / "calibration-titan-rtx.json"


def _data():
    return json.loads(PROFILE.read_text())


def test_roundtrip_does_not_mutate_or_alias_inputs(tmp_path):
    data = _data()
    volume = np.asarray(data["volume"])
    profile = Calibration(data["name"], volume, data["face"], data["launch"])
    volume[1] = 0
    assert profile.volume[1] > 0
    with pytest.raises(ValueError):
        profile.face[1, 2] = 1
    target = tmp_path / "profile.json"
    profile.save(target)
    got = load_profile(str(target))
    assert got.name == profile.name
    for field in ("volume", "face", "launch"):
        np.testing.assert_array_equal(getattr(got, field), getattr(profile, field))


@pytest.mark.parametrize(
    "field,value",
    [
        ("name", ""),
        ("format", "fp32"),
        ("volume", [0, 1, 2, 3, 4, 5, 5]),
        ("volume", [0, 3, 2, 4, 5, 6, 7]),
        ("launch", [0, 1, 2, 3, 4, 5, -2]),
        ("launch", [0, 1, 2, 3, np.inf, 5, 6]),
        ("face", [[0]] * 7),
        ("face", np.eye(7).tolist()),
        ("volume", [0] * 6),
        ("volume", list("0123456")),
        ("face", np.full((7, 7), np.nan).tolist()),
    ],
)
def test_invalid_profile(tmp_path, field, value):
    data = _data()
    data[field] = value
    target = tmp_path / "invalid.json"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="DGTD"):
        load_profile(target)


def test_captured_timings_reproduce_profile():
    rows = []
    with PROFILE.with_suffix(".csv").open() as raw:
        reader = csv.reader(raw)
        next(reader)
        for kind, p, q, k, stages, *values in reader:
            assert int(stages) > 1 and len(values) >= 3
            rows.append((kind, int(p), int(q), int(k), np.array(values, float)))
    expected = load_profile(PROFILE)
    actual = calibrate.fit(expected.name, rows)
    for key in ("volume", "launch", "face"):
        np.testing.assert_allclose(
            getattr(actual, key), getattr(expected, key), rtol=1e-10, atol=1e-13
        )
    assert np.count_nonzero(actual.face) == 30
    validation = PROFILE.with_name(PROFILE.stem + "-validation.csv")
    with validation.open() as raw:
        rows = list(csv.DictReader(raw))
    assert len(rows) == 50
    for row in rows:
        measured = np.median(
            [float(v) for k, v in row.items() if k.endswith("_us") and k.startswith("sample")]
        )
        assert measured == pytest.approx(float(row["measured_us"]))
        relative_error = abs(float(row["predicted_us"]) / measured - 1)
        assert relative_error == pytest.approx(float(row["relative_error"]))


def test_distinct_directional_increments_and_units():
    op = cube(2, 6)
    policy = _DegreePolicy(selector="cost", cost_profile=PROFILE)
    model = WorkModel(op, policy)
    orders = np.resize(np.arange(1, 7), op.k)
    cost = calibrate.predict(load_profile(PROFILE), op, orders)
    clock = model.rate[model.cells, orders].max()
    assert model.total(orders) == pytest.approx(cost * clock * 5)
    assert model.total(6) == pytest.approx(
        (model.profile.volume[6] * op.k + model.profile.launch[6]) * 5 * model.rate[:, 6].max()
    )
    neighbors = model.neighbors
    assert neighbors.table[5, 6] != neighbors.table[6, 5]
    np.testing.assert_allclose(neighbors.table, model.profile.face * 5)


def test_interior_batches_measure_four_directed_transfers():
    op = cube(5, 6)
    red, ids = calibrate._checkerboard(op, 5)
    adjacent = op.plus[ids, :, 0] // op.n
    assert (adjacent >= 0).all()
    assert red[ids].all() and not red[adjacent].any()


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("lts", [False, True])
def test_metal_calibration(metal_dgtd_device, tmp_path, lts):
    """Measure actual FP32 commands and price a mixed P1–P6 test map."""
    from gprMax.dgtd.hp_calibration import LTSCalibration
    from testing.dgtd.hp_refinement.lts import calibrate_lts

    driver = calibrate_lts if lts else calibrate
    args = SimpleNamespace(
        output=tmp_path / "metal.json", n=5, stages=3, repeats=3, validate=[2], metal=True
    )
    driver.measure(metal_dgtd_device, args)
    profile = load_profile(args.output)
    assert isinstance(profile, LTSCalibration) == lts
    assert profile.backend == "metal" and profile.name == metal_dgtd_device.name()
    assert (np.diff(profile.volume) > 0).all()
    with (tmp_path / "metal-validation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (20 if lts else 10)
    assert all(0 < float(r["measured_us"]) < np.inf for r in rows)
    op = cube(2, 6)
    op.spec.time_integrator = "lts-ab3" if lts else "rk4"
    policy = _DegreePolicy(selector="cost", cost_profile=args.output, auto_lts_levels=lts)
    model = WorkModel(op, policy)
    assert model.total(np.resize(np.arange(1, 7), op.k)) > 0


def test_noisy_data_fit_has_positive_promotions_and_nonnegative_transfers():
    rows = []
    for p in calibrate.DEGREES:
        for k in [32, 256, 4096]:
            timing = 5 + k * (p if p != 3 else 1.5)
            rows.append(("volume", p, p, k, [timing, timing, 1e6]))
            for q in calibrate.DEGREES:
                extra = 0 if p == q else (p - q) * 0.01
                t = timing + 4 * k * extra
                rows.append(("face", p, q, k, [t, t, 1e6]))
    profile = calibrate.fit("synthetic", rows)
    np.testing.assert_allclose(profile.volume, [0, 1, 2, 2.02, 4, 5, 6])
    np.testing.assert_allclose(profile.launch[1:], 5)
    assert profile.face[3, 2] == pytest.approx(0.01)
    assert profile.face[2, 3] == 0


@pytest.mark.gpu
def test_calibrate_on_device(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver

    import gprMax.config as config

    device = driver.Device(gpu_device)
    context = device.make_context()
    monkeypatch.setattr(config, "sim_config", None, raising=False)
    try:
        args = SimpleNamespace(
            output=tmp_path / "profile.json", n=5, stages=3, repeats=3, validate=[2]
        )
        calibrate.measure(device, args)
        profile = load_profile(args.output)
        assert profile.name == device.name()
        assert (np.diff(profile.volume) > 0).all()
        with (tmp_path / "profile-validation.csv").open() as f:
            samples = list(csv.DictReader(f))
        assert len(samples) == 10
        assert all(float(row["measured_us"]) > 0 for row in samples)
    finally:
        context.pop()
        context.detach()
