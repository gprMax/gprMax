"""Consistency of the LTS point-source protection experiment and its controls."""

import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from testing.dgtd.hp_refinement.lts.lts_protected import POLICIES, RADII_MM, RECEIVERS, SOURCE, protect

ROOT = Path(__file__).resolve().parents[2] / "testing" / "dgtd" / "hp_refinement" / "lts" / "results"


def test_source_and_near_probe_mask():
    points = np.array([SOURCE, *RECEIVERS, SOURCE, RECEIVERS[0], SOURCE])
    points[3:, 2] += [0.011, 0.013, 0.026]
    np.testing.assert_array_equal(protect(points, 12), [True, True, False, True, False, False])
    np.testing.assert_array_equal(protect(points, 25), [True, True, False, True, True, False])


@pytest.mark.parametrize("policy", POLICIES)
def test_archived_protected_runs(policy):
    study = json.loads((ROOT / "lts-protected.json").read_text())
    application = json.loads((ROOT / "lts-application.json").read_text())
    assert study["reference"] == application["reference"] == "P6-half"
    for key in ("window_s", "samples", "receivers_m"):
        assert study[key] == application[key]
    previous = application["cases"][policy]
    assert study["mesh_sha256"] == previous["mesh_sha256"]
    cases = study["cases"][policy]
    zero = cases["0"]
    for key in ("relative_l2", "loop_seconds", "total_seconds", "active_dofs"):
        assert zero[key] == previous[key]
    assert zero["observation_degrees"] == [5, 5, 6] and zero["protected"] == 0
    last = 0
    for radius in RADII_MM:
        row = cases[str(radius)]
        assert last < row["protected"] <= row["degrees"][-1]
        last = row["protected"]
        assert row["observation_degrees"][:2] == [6, 6]
        assert sum(row["time_strides"].values()) == sum(row["degrees"]) == study["tetrahedra"]
        nodes = sum(n * comb(p + 3, 3) for p, n in enumerate(row["degrees"], 1))
        assert row["active_dofs"] == 6 * nodes
        assert 0 < row["budget_fraction"] <= 1 + 1e-12
        assert 0 < row["loop_seconds"] < row["total_seconds"]
        assert np.all(np.isfinite(row["relative_l2"])) and min(row["relative_l2"]) > 0
        for metric, value in row["ratios_to_unprotected"].items():
            assert value == pytest.approx(row[metric] / zero[metric])


def test_two_receiver_errors_from_raw_traces():
    study = json.loads((ROOT / "lts-protected.json").read_text())
    application = json.loads((ROOT / "lts-application.json").read_text())
    cases = dict(application["cases"])
    for policy, rows in study["cases"].items():
        for radius in RADII_MM:
            cases[f"{policy}-{radius}mm"] = rows[str(radius)]
    with (ROOT / "lts-traces.csv").open() as stream:
        names = stream.readline().strip().split(",")
        values = np.loadtxt(stream, delimiter=",").T
    assert values.shape == (2 * len(cases) + 1, study["samples"])
    assert np.all(np.isfinite(values))
    columns = dict(zip(names, values, strict=True))
    np.testing.assert_array_equal(
        columns["time_s"], np.linspace(0, study["window_s"], study["samples"])
    )
    for i, label in enumerate(("near", "slab")):
        ref = columns[f"{study['reference']}_{label}"]
        assert np.linalg.norm(ref) > 0
        for name, row in cases.items():
            signal = columns[f"{name}_{label}"]
            error = np.linalg.norm(signal - ref) / np.linalg.norm(ref)
            assert error == pytest.approx(row["relative_l2"][i], rel=1e-12, abs=0)
            if "peak_abs_V_per_m" in row:
                assert np.max(np.abs(signal)) == row["peak_abs_V_per_m"][i]
