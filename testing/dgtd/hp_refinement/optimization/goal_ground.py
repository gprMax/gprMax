"""Measure receiver weighting and neighbour costs on the buried-pipe echo.

The first target/background pair primes two independent P2 pilot entries.
Each timed policy then uses the same cached pilot for each geometry. All
production fields start from zero and only the scoring stage sees P4.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
from testing.dgtd.hp_refinement.controls import with_orders
from testing.dgtd.hp_refinement.ground import run as ground
from testing.dgtd.hp_refinement.selection.selection_ground import relative_l2


def solve(directory, case, label, present):
    scene = ground.scene(case, present)
    region = scene.dgtd_domain
    goal = "receivers" if label in ("goal", "goal_neighbors") else None
    hp = replace(
        region.solver.hp_refinement,
        selector="cost",
        goal=goal,
        neighbor_weight=1.0 if label == "goal_neighbors" else None,
        pilot_cache=directory / "pilot",
    )
    region.solver = with_orders(region.solver, hp_refinement=hp)
    path = directory / f"{case}_{label}_{int(present)}.h5"
    start = perf_counter()
    g.run(
        scenes=[scene],
        outputfile=path.with_suffix(""),
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    report, trace = ground.measure(path, perf_counter() - start)
    with h5py.File(path) as file:
        dg = file["dgtd"]
        attrs = dg["hp"].attrs
        step = dg["mesh_refinement/pass_1"].attrs
        assert attrs["order_floor"] == 2 and attrs["order_ceiling"] == 3
        assert attrs["refine_fraction"] == 0.35
        assert attrs.get("goal") == goal
        assert step["pilot_cache_hit"] == (label != "cold")
        assert step["pilot_cache_same_excitation"]
        assert attrs["predicted_work"] <= attrs["work_budget"] * (1 + 1e-12)
        report.update(
            pilot_hit=bool(step["pilot_cache_hit"]),
            pilot_s=float(step["pilot_seconds"]),
            pilot_key=step["pilot_cache_key"],
            work_fraction=float(attrs["predicted_work"] / attrs["work_budget"]),
        )
        if goal:
            report.update(
                goal=goal,
                goal_strength=float(attrs["goal_strength"]),
                goal_radius_m=float(attrs["goal_radius"]),
            )
        if label == "goal_neighbors":
            assert attrs["neighbor_weight"] == 1
            report.update(neighbor_weight=1.0, mixed_faces=int(attrs["mixed_faces"]))
        orders = dg["hp/orders"][:]
    print(case, label, present, report["total_s"], report["pilot_hit"], flush=True)
    return report, trace, orders


def compare(directory):
    archive = Path(ground.__file__).parent / "results" / "echoes.csv"
    saved = np.genfromtxt(archive, delimiter=",", names=True)
    np.testing.assert_allclose(saved["time_s"], ground.TIMES, rtol=0, atol=1e-22)
    reference = saved["reference_V_per_m"]
    result = dict(
        reference="testing/dgtd/hp_refinement/ground/results/echoes.csv, reference_V_per_m",
        gate_ns=[1.60, 2.50],
        uniform_p3_relative_l2=relative_l2(saved["uniform_V_per_m"], reference),
        p4_check_relative_l2=relative_l2(saved["check_V_per_m"], reference),
    )
    pilots = {}
    for case in ("p", "hp"):
        baseline = {}
        policies = result[case] = {}
        labels = ["cost", "goal", "goal_neighbors"]
        if case == "p":
            labels.insert(0, "cold")
        for label in labels:
            runs, traces = {}, {}
            for tag in ("absent", "present"):
                report, trace, orders = solve(directory, case, label, tag == "present")
                assert pilots.setdefault(tag, report["pilot_key"]) == report["pilot_key"]
                if label == "cold":
                    baseline[tag] = trace
                if label == "cost":
                    if case == "p":
                        np.testing.assert_array_equal(trace, baseline[tag])
                    baseline[tag] = report["mesh_sha256"], orders
                if label.startswith("goal"):
                    mesh, previous = baseline[tag]
                    report["same_mesh_as_cost"] = mesh == report["mesh_sha256"]
                    if report["same_mesh_as_cost"]:
                        report["changed_degrees"] = int(np.count_nonzero(previous != orders))
                runs[tag], traces[tag] = report, trace
            echo = traces["present"] - traces["absent"]
            policies[label] = dict(
                relative_l2_vs_p4=relative_l2(echo, reference),
                paired_time_s=sum(v["total_s"] for v in runs.values()),
                paired_loop_s=sum(v["time_loop_s"] for v in runs.values()),
                runs=runs,
            )
            print(
                case,
                label,
                policies[label]["relative_l2_vs_p4"],
                policies[label]["paired_time_s"],
                flush=True,
            )
    assert pilots["present"] != pilots["absent"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        summary = compare(Path(tmp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
