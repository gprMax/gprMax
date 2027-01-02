"""Compare local and uniform P2/Q2 DGTD subgrids against a PEC sphere Mie series."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from examples.dgtd._shared.runner import run_case
from examples.dgtd.pec_sphere.sampling import FREQ, RADIUS
from examples.dgtd_subgrid.pec_sphere.host import CENTER
from examples.dgtd_subgrid.pec_sphere.run_dgtd import build_scene
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import with_orders
from testing.dgtd.pec_sphere.run_orders import evaluate


def shell(xyz):
    """Use linear fields in the finer mesh next to the metal surface."""
    return np.where(np.linalg.norm(xyz - CENTER, axis=1) < RADIUS + 0.004, 1, 2)


POLICIES = {
    "uniform": None,
    "linear": _DegreePolicy(orders=lambda xyz: np.ones(len(xyz), dtype=int)),
    "shell": _DegreePolicy(orders=shell),
    "geometry": _DegreePolicy(pilot=False),
    "geometry_50": _DegreePolicy(pilot=False, refine_fraction=0.50),
    "pilot": _DegreePolicy(),
    "pilot_50": _DegreePolicy(refine_fraction=0.50),
    "pilot_80": _DegreePolicy(refine_fraction=0.80),
    # Lower the sensor threshold to include rougher elements on this
    # well-resolved surface in the proposed h-refinement region.
    "remesh_p2": _DegreePolicy(min_order=2, smoothness_threshold=0.01),
    "remesh": _DegreePolicy(refine_fraction=0.50, smoothness_threshold=0.01),
}


def write_summary(path, report):
    """Store relative errors in linear units with one column per frequency."""
    columns = [
        "tetrahedra",
        "p1_cells",
        "dof_ratio",
        "n_h",
        "n_2h",
        "n_4h",
        "n_8h",
        "h_s",
        "solve_s",
        "wall_s",
        "band_rms",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", *columns, *(f"error_{f / 1e9:g}GHz" for f in FREQ), "mesh"])
        for case, row in report["cases"].items():
            values = [row[key] for key in columns] + row["errors"]
            writer.writerow([case, *(f"{v:.12g}" for v in values), row["mesh"]])


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    meshes = {}
    report = dict(frequencies_hz=FREQ.tolist(), cases={})
    for case in args.cases:
        policy = POLICIES[case]
        remesh = case in ("remesh", "remesh_p2")
        pilot = policy is not None and policy.pilot and policy.orders is None
        scene = build_scene(order=2, geometry_order=2, mesh_refinement=remesh)
        region = scene.dgtd_region
        region.solver = with_orders(region.solver, hp_refinement=policy)
        start = perf_counter()
        prefix = run_case(scene, args, case)
        wall = perf_counter() - start
        # Reuse the published study's checks of the host clock, incident
        # power, map degree, interface profile and complete angular record.
        row = evaluate(prefix, "subgrid", 2, 2, pilot)
        row.update(wall_s=wall, p1_cells=0, dof_ratio=1.0)
        with h5py.File(prefix.with_suffix(".h5")) as h:
            if policy is not None:
                hp = h["dgtd/hp"]
                orders = hp["orders"][:]
                np.testing.assert_array_equal(orders[hp["protected"][:]], 2)
                row.update(
                    p1_cells=int(np.count_nonzero(orders == 1)),
                    dof_ratio=float(hp.attrs["dof_ratio"]),
                    strategy=str(hp.attrs["strategy"]),
                )
            if pilot and row["strategy"] != "pilot":
                raise ValueError(f"Missing field pilot for {case}")
        if meshes.setdefault(remesh, row["mesh"]) != row["mesh"]:
            raise ValueError(f"Mesh changed across equivalent sizing policies in {case}")
        report["cases"][case] = row
        (args.output / "sphere.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        write_summary(args.output / "sphere.csv", report)
        print(
            f"{case}  DOF fraction {row['dof_ratio']:.3f}  RMS error {row['band_rms']:.3%}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/hp_refinement/sphere"))
    parser.add_argument("--cases", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--gpu", type=int, help="CUDA device index, defaults to CPU")
    parser.set_defaults(geometry_only=False)
    run(parser.parse_args())
