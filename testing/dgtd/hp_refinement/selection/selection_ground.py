"""Check P2–P3 cost selection against receiver echoes from the buried-pipe study.

Run four pairs of double-precision OpenMP LTS-AB3 solves. Only the selector
changes within each comparison. Scores use the archived uniform P4 echo.
The receiver trace and reference are never available to the selector.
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


def solve(path, case, selector, present):
    model = ground.scene(case, present)
    region = model.dgtd_domain
    policy = replace(region.solver.hp_refinement, selector=selector)
    region.solver = with_orders(region.solver, hp_refinement=policy)
    start = perf_counter()
    g.run(
        scenes=[model],
        outputfile=path.with_suffix(""),
        cpu_precision="double",
        log_level=40,
        hide_progress_bars=True,
    )
    report, trace = ground.measure(path, perf_counter() - start)
    with h5py.File(path) as f:
        hp = f["dgtd/hp"].attrs
        assert hp["selector"] == selector and hp["strategy"] == "pilot"
        assert hp["order_floor"] == 2 and hp["order_ceiling"] == 3
        assert hp["refine_fraction"] == 0.35
        if selector == "cost":
            ratio = hp["predicted_work"] / hp["legacy_work"]
            assert ratio <= 1 + 1e-12
            report["predicted_work_over_legacy_on_this_mesh"] = float(ratio)
    return report, trace


def relative_l2(echo, target):
    delta = (echo - target)[ground.GATE]
    return float(np.linalg.norm(delta) / np.linalg.norm(target[ground.GATE]))


def compare(directory):
    archived = Path(ground.__file__).parent / "results" / "echoes.csv"
    saved = np.genfromtxt(archived, delimiter=",", names=True)
    np.testing.assert_allclose(saved["time_s"], ground.TIMES, rtol=0, atol=1e-22)
    ref = saved["reference_V_per_m"]
    result = dict(
        reference="testing/dgtd/hp_refinement/ground/results/echoes.csv, reference_V_per_m",
        gate_ns=[1.60, 2.50],
        p4_check_relative_l2=relative_l2(saved["check_V_per_m"], ref),
        uniform_p3_relative_l2=relative_l2(saved["uniform_V_per_m"], ref),
    )
    for case in ("p", "hp"):
        pairs, echoes = {}, {}
        for selector in ("legacy", "cost"):
            runs, traces = {}, {}
            for tag in ("absent", "present"):
                path = directory / f"{case}_{selector}_{tag}.h5"
                runs[tag], traces[tag] = solve(path, case, selector, tag == "present")
                print(case, selector, tag, runs[tag], flush=True)
            echo = echoes[selector] = traces["present"] - traces["absent"]
            pairs[selector] = dict(
                relative_l2_vs_p4=relative_l2(echo, ref),
                pre_echo_rms_V_per_m=float(np.sqrt(np.mean(echo[ground.TIMES <= 1.35e-9] ** 2))),
                paired_time_s=sum(r["total_s"] for r in runs.values()),
                runs=runs,
            )
        pairs["cost_vs_legacy_relative_l2"] = relative_l2(echoes["cost"], echoes["legacy"])
        pairs["legacy_vs_archive_relative_l2"] = relative_l2(
            echoes["legacy"], saved[f"{case}_V_per_m"]
        )
        pairs["same_meshes"] = all(
            pairs["cost"]["runs"][tag]["mesh_sha256"] == pairs["legacy"]["runs"][tag]["mesh_sha256"]
            for tag in ("absent", "present")
        )
        result[case] = pairs
        print(case, {s: pairs[s]["relative_l2_vs_p4"] for s in echoes}, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Summary JSON file")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        summary = compare(Path(temp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
