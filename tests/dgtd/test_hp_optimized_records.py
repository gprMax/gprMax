"""Check the archived hp experiments without making timing assertions about other GPUs."""

import csv
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2] / "testing" / "dgtd" / "hp_refinement" / "optimization" / "results"


def _measurements(label):
    with (ROOT / f"{label}.csv").open(newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize(
    "label,count",
    [
        ("optimized-cpu", 72),
        ("optimized-cuda", 144),
        ("optimized-guard", 64),
        ("optimized-large", 32),
        ("neighbors-planar", 154),
    ],
)
def test_archived_fields_and_counts(label, count):
    rows = _measurements(label)
    assert len(rows) == count
    planar = label == "neighbors-planar"
    keys = ("case", "method", "n") if planar else ("mode", "n", "floor", "substeps")
    dim = 2 if planar else 3
    cases = {}
    for row in rows:
        series = cases.setdefault(tuple(row[k] for k in keys), {})
        policy = row["policy"]
        assert policy not in series
        series[policy] = row
        degrees = {p: int(row[f"p{p}"]) for p in range(3 if planar else 2, 7)}
        elements = int(row["triangles" if planar else "tetrahedra"])
        assert sum(degrees.values()) == elements
        nodes = sum(v * comb(p + dim, dim) for p, v in degrees.items())
        assert (3 if planar else 6) * nodes == int(row["dofs" if planar else "active_dofs"])
        if policy in ("P5", "P6"):
            assert degrees[int(policy[1])] == elements and int(row["mixed_faces"]) == 0
        assert 0 < float(row["energy_ratio"]) <= 1 + 1e-9
        metrics = (
            ("relative_l2", "receiver_error", "loop_seconds")
            if planar
            else ("field_error", "probe_error", "loop_ms")
        )
        assert all(0 < float(row[k]) < np.inf for k in metrics)
    for series in cases.values():
        assert {"P5", "P6", "cost" if planar else "current"} <= series.keys()
        if label in ("optimized-guard", "optimized-large"):
            assert float(series["guarded"]["work_ratio"]) <= float(
                series["current"]["work_ratio"]
            ) * (1 + 1e-12)


def test_archived_cpu_cuda_and_half_step_controls():
    def index(label, substeps):
        return {
            (r["mode"], r["floor"], r["n"], r["policy"]): r
            for r in _measurements(label)
            if int(r["substeps"]) == substeps
        }

    cpu, half = index("optimized-cpu", 1), index("optimized-cpu", 2)
    gpu = index("optimized-cuda", 1)
    assert len(cpu) == 36 and cpu.keys() == half.keys() <= gpu.keys()
    for key, row in cpu.items():
        for degree in range(2, 7):
            p = f"p{degree}"
            assert row[p] == gpu[key][p] == half[key][p]
        assert int(row["steps"]) * 2 == int(half[key]["steps"])
        for target, tol in [(gpu, 1e-9), (half, 1e-6)]:
            assert float(target[key]["field_error"]) == pytest.approx(
                float(row["field_error"]), rel=tol, abs=0
            )


def test_archived_exact_pilot_replays():
    rows = _measurements("pilot-reuse")
    assert len(rows) == 15
    for source in ("0.055", "0.057", "0.065"):
        data = {r["policy"]: r for r in rows if r["source_x_m"] == source}
        replay = data["replay"]
        assert replay["hit"] == replay["same_source"] == "True"
        assert float(replay["pilot_evolution_s"]) == float(replay["relative_l2_vs_fresh"]) == 0
        assert int(replay["changed_orders"]) == 0
        assert replay["relative_l2_vs_P6"] == data["fresh"]["relative_l2_vs_P6"]
        assert data["shared"]["hit"] == str(source != "0.055")
