"""Numerical checks of pilot-driven selection on analytic Maxwell solutions."""

import numpy as np
import pytest

from testing.dgtd.hp_refinement.selection.selection_planar import compare, pilot_fields, problem


@pytest.mark.parametrize("case,n,method", [("TM", 3, "rk4"), ("TE", 4, "lts-ab3")])
def test_automatic_planar_comparison(case, n, method):
    rows = {r["policy"]: r for r in compare(case, n, method, substeps=(1,))}
    assert set(rows) == {"legacy", "cost", "P5", "P6"}
    for name, row in rows.items():
        assert sum(row[f"p{p}"] for p in range(3, 7)) == row["triangles"] == 2 * n * n
        assert row["dofs"] == sum(3 * (p + 1) * (p + 2) // 2 * row[f"p{p}"] for p in range(3, 7))
        assert row["samples"] == (33 if name in ("legacy", "cost") else 0)
        assert row["steps"] * row["dt"] == pytest.approx(np.sqrt(2) / 4)
        assert 0 < row["relative_l2"] < 5e-4
        assert row["energy_ratio"] == pytest.approx(1, abs=1e-5)
        if method == "rk4":
            assert row["visited_entries"] == 5 * row["steps"] * row["nnz"]
    assert rows["P6"]["relative_l2"] < rows["P5"]["relative_l2"] / 3
    assert rows["P6"]["work_ratio"] == pytest.approx(1)
    assert rows["cost"]["error_proxy"] <= rows["legacy"]["error_proxy"] * (1 + 1e-12)
    assert rows["cost"]["predicted_work"] <= rows["legacy"]["predicted_work"] * (1 + 1e-12)
    assert rows["cost"]["visited_entries"] < rows["P6"]["visited_entries"]
    if method == "lts-ab3":
        assert rows["P5"]["max_stride"] > 1
        assert rows["cost"]["relative_l2"] < rows["legacy"]["relative_l2"]


@pytest.mark.parametrize("case", ["TM32", "TE23"])
def test_shorter_wavelength_on_graded_mesh(case):
    (row,) = compare(case, 4, "rk4", policies=("cost",), substeps=(1,))
    assert row["duration"] == pytest.approx(0.5 / np.sqrt(13))
    assert 0 < row["relative_l2"] < 0.005
    assert row["energy_ratio"] == pytest.approx(1, abs=0.001)


def test_planar_pulse_pilot_and_dyadic_step_halving():
    pilot, steps, samples = pilot_fields(problem("pulse", 8))
    assert steps >= samples == 33
    assert pilot.degree == 2
    assert pilot.residual.shape == (64,)
    assert np.max(pilot.residual) > 0
    assert np.max(pilot.jump_fraction) > 0.5
    nominal, half = compare("pulse", 8, "lts-ab3", policies=("cost",))
    assert 0 < nominal["relative_l2"] < 0.05
    assert half["relative_l2"] == pytest.approx(nominal["relative_l2"], rel=0.01)
    assert half["steps"] == 2 * nominal["steps"]
    assert half["max_stride"] == nominal["max_stride"]
    # RK startup is paid once at each dt. Every other matrix visit doubles.
    startup = 5 * 8 * nominal["nnz"]
    assert half["visited_entries"] == 2 * nominal["visited_entries"] - startup
