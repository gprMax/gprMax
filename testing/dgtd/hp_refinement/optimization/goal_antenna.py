"""Check cost and S-parameter-aware orders against two inset-antenna references."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
from examples.dgtd.mesh_refinement.inset import FREQUENCIES, build_scene
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.antenna.run import measure
from testing.dgtd.hp_refinement.controls import with_orders


def run(directory, case, gpu):
    directory.mkdir(exist_ok=True, parents=True)
    name = directory / case
    target = name.with_suffix(".h5")
    if target.exists():
        raise FileExistsError(target)
    scene = build_scene()
    domain = scene.dgtd_domain
    domain.mesh = replace(domain.mesh, geometry_order=1)
    options = dict(goal="s_parameters", goal_strength=32.0) if case == "s11" else {}
    hp = _DegreePolicy(
        selector="cost",
        min_order=1,
        refine_fraction=0.35,
        resolve_frequency=FREQUENCIES[-1],
        **options,
    )
    domain.solver = with_orders(domain.solver, hp_refinement=hp)
    start = perf_counter()
    g.run(scenes=[scene], outputfile=name, gpu=[gpu], log_level=40, hide_progress_bars=True)
    report = measure(target, perf_counter() - start)
    with h5py.File(target) as h:
        info = h["dgtd/hp"]
        for key in ("predicted_work", "legacy_work", "work_ratio", "work_budget"):
            report[key] = float(info.attrs[key])
        if case == "s11":
            report.update(options)
        if report["predicted_work"] > report["work_budget"] * (1 + 1e-12):
            raise AssertionError("Exceeded hp work limit")
    name.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def compare(directory):
    archived = Path(__file__).parents[1] / "antenna/results/antenna.json"
    result = {"archived_p": json.loads(archived.read_text())["p"]}
    for case in ("cost", "s11"):
        data = json.loads((directory / f"{case}.json").read_text())
        if data["mesh_sha256"] != result["archived_p"]["mesh_sha256"]:
            raise ValueError("The archived legacy comparison used a different mesh")
        result[case] = data
    with h5py.File(directory / "cost.h5") as base, h5py.File(directory / "s11.h5") as goal:
        a, b = base["dgtd/hp"], goal["dgtd/hp"]
        np.testing.assert_array_equal(a["legacy_orders"][:], b["legacy_orders"][:])
        if np.count_nonzero(a["legacy_orders"][:] == 1) != result["archived_p"]["p1"]:
            raise ValueError("The archived legacy comparison used different degree counts")
        if b.attrs["goal"] != "s_parameters" or b.attrs["goal_strength"] != 32:
            raise ValueError("Unexpected antenna goal settings")
        result["s11"]["goal_radius_m"] = float(b.attrs["goal_radius"])
        result["s11"]["seed_cells"] = int(np.count_nonzero(b["goal_seed"][:]))
        result["changed_orders"] = int(np.count_nonzero(a["orders"][:] != b["orders"][:]))
    cost, s11 = (np.loadtxt(directory / f"{label}.csv", delimiter=",") for label in ("cost", "s11"))
    np.testing.assert_array_equal(cost[:, 0], s11[:, 0])
    result["rms_s11_change"] = float(
        np.sqrt(np.mean(np.sum((cost[:, 1:] - s11[:, 1:]) ** 2, axis=1)))
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cases", nargs="*", choices=("cost", "s11"), default=["cost", "s11"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    for case in args.cases:
        print(run(args.output, case, args.gpu), flush=True)
    if args.summary is not None:
        args.summary.write_text(json.dumps(compare(args.output), indent=2) + "\n")
