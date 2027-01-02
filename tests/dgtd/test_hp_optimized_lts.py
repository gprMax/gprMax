"""Regression checks for the measured LTS-AB3 hp comparisons."""

import csv
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax.config as config
from gprMax.dgtd.hp import configure
from gprMax.dgtd.lts import ab_step_limits, dyadic_strides
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.lts.optimized_lts import (
    PROFILE,
    _integrate,
    _operator,
    _pack,
    study,
)


@pytest.mark.parametrize("grade,maximum", [(1, 1), (2, 2), (4, 4), (8, 8)])
def test_actual_tier_spread(grade, maximum):
    op = _operator(3, 6, 4, grade)
    limits = ab_step_limits(op, [])
    strides = dyadic_strides(limits, limits.min(), 8)
    assert strides.max() == maximum and strides.min() == 1
    np.testing.assert_array_equal(op.vertices.min(axis=0), np.zeros(3))
    np.testing.assert_array_equal(op.vertices.max(axis=0), np.ones(3))


def test_common_time_and_half_step():
    rows = list(study(1, 1, factors=(1, 2)))
    assert {r["policy"] for r in rows} == {"P5", "P6", "current", "calibrated", "guarded"}
    for coarse, fine in zip(rows[::2], rows[1::2]):
        assert coarse["policy"] == fine["policy"]
        assert coarse["fine_ticks"] * 2 == fine["fine_ticks"]
        assert coarse["scheduled_ms"] * 2 == pytest.approx(fine["scheduled_ms"])
        assert coarse["field_error"] == pytest.approx(fine["field_error"], rel=1e-3)
        for r in (coarse, fine):
            assert r["fine_ticks"] * r["fine_dt"] == pytest.approx(0.5 / np.sqrt(2))
            assert 0 < r["steady_ms"] < r["loop_ms"]
            assert 0 < r["energy_ratio"] <= 1 + 1e-8
            assert r["rk_ticks"] == 2 and r["exchange_fraction"] == 0


@pytest.mark.parametrize("floor", [2, 6])
def test_pack_matches_sparse_projection(floor):
    op = _operator(2, 6, 4, 4)
    op.spec.hp_refinement = _DegreePolicy(
        selector="cost", min_order=floor, cost_profile=PROFILE
    )
    hp = configure(op, [])
    initial = np.random.default_rng(82).standard_normal((op.k, op.n, 6))
    packed = _pack(hp, initial).reshape(-1, 6)
    np.testing.assert_allclose(packed, hp.restriction @ initial.reshape(-1, 6), atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("floor", [2, 6])
def test_full_and_mixed_compact_restarts(gpu_device, monkeypatch, floor):
    from pycuda import driver

    op = _operator(2, 6, 4, 8)
    op.spec.hp_refinement = _DegreePolicy(
        selector="cost", min_order=floor, cost_profile=PROFILE
    )
    hp = configure(op, [])
    assert hp.active == (floor != 6)
    limits = ab_step_limits(op, [])
    strides = dyadic_strides(limits, limits.min(), 8)
    assert np.any(strides > 1)
    plan = SimpleNamespace(dt=limits.min(), steps=8, strides=strides)
    start = np.random.default_rng(847).standard_normal((hp.offsets[-1], 6))
    initial = (hp.prolongation @ start).reshape(op.k, op.n, 6)
    expected, _ = _integrate(op, initial, plan, 5, repeats=1, cuda=False)
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        actual, stats = _integrate(op, initial, plan, 5, repeats=3, cuda=True)
        assert stats["compact"] and stats["register_bytes"] > 0
        assert stats["rk_ticks"] == 2 * max(strides)
        assert 0 < stats["steady_ms"] < stats["loop_ms"]
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
    finally:
        context.pop()
        context.detach()


def _records(name):
    with PROFILE.with_name(f"optimized-lts-{name}.csv").open(newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize(
    "name,count", [("cpu", 20), ("cuda", 80), ("large", 20), ("levels", 40), ("auto", 32)]
)
def test_archived_matched_controls(name, count):
    rows = _records(name)
    assert len(rows) == count
    cases = {}
    for row in rows:
        same = tuple(row[k] for k in ("mode", "floor", "levels", "grade", "n", "substeps"))
        series = cases.setdefault(same, {})
        policy = row["policy"]
        assert policy not in series
        series[policy] = row
        duration = 0.5 / np.hypot(int(row["mode"][2]), 1)
        assert int(row["fine_ticks"]) * float(row["fine_dt"]) == pytest.approx(duration)
        assert int(row["fine_ticks"]) == int(row["steps"]) * 2 ** (int(row["levels"]) - 1)
        assert 0 < float(row["energy_ratio"]) <= 1 + 1e-8
        assert 0 < float(row["steady_ms"]) < float(row["loop_ms"])
        assert all(
            0 < float(row[key]) < np.inf
            for key in ("field_error", "probe_error", "predicted_ms", "scheduled_ms")
        )
        cells = int(row["tetrahedra"])
        assert sum(int(row[f"stride{s}"]) for s in (1, 2, 4, 8)) == cells
        degrees = {p: int(row[f"p{p}"]) for p in range(2, 7)}
        assert sum(degrees.values()) == cells
        assert sum(6 * v * comb(p + 3, 3) for p, v in degrees.items()) == int(row["active_dofs"])
        if name != "cpu":
            assert row["backend"] == "CUDA" and row["repeats"] == "3"
            if policy in ("auto", "calibrated", "guarded"):
                assert row["compact"] == "True"
    for series in cases.values():
        guard = series["guarded"]
        if name == "auto":
            assert set(series) == {"guarded", "auto"}
            capped = series["auto"]
            for key in (
                "fine_dt",
                "fine_ticks",
                "active_dofs",
                "mixed_faces",
                "predicted_ms",
                "work_ratio",
                "p2",
                "p3",
                "p4",
                "p5",
                "p6",
            ):
                assert guard[key] == capped[key]
            assert float(capped["scheduled_ms"]) <= float(guard["scheduled_ms"]) * (1 + 1e-12)
            assert int(capped["selected_lts_levels"]) <= int(capped["levels"])
        else:
            assert set(series) == {"P5", "P6", "current", "calibrated", "guarded"}
            assert float(guard["work_ratio"]) <= float(series["current"]["work_ratio"]) * (
                1 + 1e-12
            )


def test_archived_backend_and_timestep_agreement():
    def index(name, factor):
        keys = ("mode", "floor", "levels", "grade", "n", "policy")
        return {
            tuple(r[k] for k in keys): r for r in _records(name) if int(r["substeps"]) == factor
        }

    cpu, half, gpu = index("cpu", 1), index("cpu", 2), index("cuda", 1)
    assert len(cpu) == 10 and cpu.keys() == half.keys() <= gpu.keys()
    for case, row in cpu.items():
        assert int(row["fine_ticks"]) * 2 == int(half[case]["fine_ticks"])
        for key in (
            "active_dofs",
            "mixed_faces",
            "cross_tier_faces",
            "stride1",
            "stride2",
            "stride4",
            "stride8",
        ):
            assert row[key] == half[case][key] == gpu[case][key]
        for key in ("field_error", "probe_error"):
            assert float(gpu[case][key]) == pytest.approx(float(row[key]), rel=1e-9, abs=0)
        assert float(half[case]["field_error"]) == pytest.approx(
            float(row["field_error"]), rel=1e-5, abs=0
        )
