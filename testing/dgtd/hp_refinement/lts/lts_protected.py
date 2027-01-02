"""Test local P6 protection around the source and near probe of lts_application.

Use the HDF5 files and sidecars of the unprotected study as the zero-radius
controls and uniform P6 half-Courant trace reference. Every protected run
performs its own forward pilot and starts the production fields from zero.
"""

import argparse
import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
from testing.dgtd.hp_refinement.controls import with_orders
from testing.dgtd.hp_refinement.lts.lts_application import POLICIES as BASE_POLICIES
from testing.dgtd.hp_refinement.lts.lts_application import (
    PROFILE,
    RECEIVERS,
    TIMES,
    WINDOW,
    scene_for,
    traces,
)

SOURCE = (0.028, 0.042, 0.041)
RADII_MM = (12, 25)
POLICIES = ("current-2", "guarded-2")


def protect(centres, radius_mm):
    """Protect cells whose barycentre is within either closed ball."""
    limit = radius_mm * 1e-3
    return (np.linalg.norm(centres - SOURCE, axis=1) <= limit) | (
        np.linalg.norm(centres - RECEIVERS[0], axis=1) <= limit
    )


def run(path, policy, radius_mm, profile, gpu):
    if path.with_suffix(".h5").exists():
        raise FileExistsError(path.with_suffix(".h5"))
    scene = scene_for(policy, profile)
    domain = scene.dgtd_domain
    hp = replace(domain.solver.hp_refinement, protect=partial(protect, radius_mm=radius_mm))
    domain.solver = with_orders(domain.solver, hp_refinement=hp)
    start = perf_counter()
    g.run(
        scenes=[scene],
        outputfile=path,
        gpu=[gpu],
        hide_progress_bars=True,
        log_level=40,
    )
    seconds = perf_counter() - start
    path.with_suffix(".json").write_text(json.dumps(dict(total_seconds=seconds)) + "\n")


def observation_cells(h):
    """Locate the source and both probes independently using barycentric coordinates."""
    dg = h["dgtd"]
    cells = dg["vertices"][:][dg["tet"][:]]
    affine = np.concatenate([cells, np.ones((*cells.shape[:2], 1))], axis=2)
    inverse = np.linalg.inv(affine)
    ids = []
    for i, point in enumerate((SOURCE, *RECEIVERS)):
        obj = dg["point_sources/src1"] if not i else h[f"rxs/rx{i}"]
        np.testing.assert_array_equal(obj.attrs["Position"], point)
        bary = np.r_[point, 1.0] @ inverse
        inside = np.flatnonzero(np.all(bary > 1e-10, axis=1))
        assert len(inside) == 1
        ids.append(int(inside[0]))
    np.testing.assert_array_equal(dg["point_sources/src1/elements"][:], [ids[0]])
    return np.array(ids), cells.mean(axis=1)


def measure(path, policy, radius_mm, mesh, reference, cells, centres, current):
    with h5py.File(path.with_suffix(".h5")) as h:
        dg, hp = h["dgtd"], h["dgtd/hp"]
        assert dg.attrs["mesh_sha256"] == mesh and dg.attrs["backend"] == "CUDA"
        assert dg.attrs["time_integrator"] == "lts-ab3" and dg.attrs["lts_levels"] == 4
        assert dg.attrs["field_precision"] == "double" and hp.attrs["storage"] == "compact"
        assert hp.attrs["strategy"] == "pilot" and hp.attrs["order_floor"] == 2
        assert hp.attrs["order_ceiling"] == 6
        assert hp.attrs["predicted_work"] <= hp.attrs["work_budget"] * (1 + 1e-12)
        if policy == "guarded-2":
            np.testing.assert_array_equal(hp["arithmetic_orders"][:], current)
        orders = hp["orders"][:]
        mask = hp["protected"][:].astype(bool)
        np.testing.assert_array_equal(mask, protect(centres, radius_mm))
        assert np.all(orders[mask] == 6)
        assert not radius_mm or mask[cells[:2]].all()
        strides = dg["element_time_stride"][:]
        assert strides[cells[0]] == 1
        row = dict(
            protected=int(mask.sum()),
            observation_degrees=orders[cells].tolist(),
            degrees=np.bincount(orders, minlength=7)[1:].tolist(),
            active_dofs=int(hp.attrs["active_dofs"]),
            fine_step_ps=float(dg.attrs["integration_dt"] * 1e12),
            time_strides={str(k): int(np.sum(strides == k)) for k in (1, 2, 4, 8)},
            budget_fraction=float(hp.attrs["predicted_work"] / hp.attrs["work_budget"]),
            pilot_seconds=float(dg["mesh_refinement/pass_1"].attrs["pilot_seconds"]),
            loop_seconds=float(dg.attrs["time_loop_seconds"]),
            total_seconds=json.loads(path.with_suffix(".json").read_text())["total_seconds"],
        )
    signal = traces(path.with_suffix(".h5"))
    row["relative_l2"] = (
        np.linalg.norm(signal - reference, axis=1) / np.linalg.norm(reference, axis=1)
    ).tolist()
    return row, orders


def study(args):
    ref = args.baseline / "P6-half.h5"
    reference = traces(ref)
    with h5py.File(ref) as h:
        mesh = h["dgtd"].attrs["mesh_sha256"]
        cells, centres = observation_cells(h)
    cases = {}
    for radius in (0, *RADII_MM):
        current = None
        for policy in POLICIES:
            path = args.baseline / policy if not radius else args.output / f"{policy}-{radius}mm"
            if radius and not args.summarize_only:
                run(path, policy, radius, args.profile, args.gpu)
            row, orders = measure(path, policy, radius, mesh, reference, cells, centres, current)
            if policy == "current-2":
                current = orders
            if radius:
                base = cases[policy]["0"]
                row["ratios_to_unprotected"] = {
                    k: row[k] / base[k] for k in ("active_dofs", "loop_seconds", "total_seconds")
                }
            cases.setdefault(policy, {})[str(radius)] = row
            print(policy, radius, row, flush=True)
    return dict(
        reference="P6-half",
        window_s=WINDOW,
        samples=len(TIMES),
        mesh_sha256=mesh,
        tetrahedra=len(centres),
        observation_cells=cells.tolist(),
        source_m=SOURCE,
        receivers_m=RECEIVERS,
        cases=cases,
    )


def write_traces(path, baseline, output):
    """Store unscaled Ez in V/m at the same physical times used for scoring."""
    columns = {"time_s": TIMES}
    inputs = [baseline / f"{name}.h5" for name in BASE_POLICIES]
    inputs.extend(output / f"{policy}-{radius}mm.h5" for radius in RADII_MM for policy in POLICIES)
    for source in inputs:
        near, slab = traces(source)
        columns[f"{source.stem}_near"] = near
        columns[f"{source.stem}_slab"] = slab
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        path,
        np.column_stack(tuple(columns.values())),
        delimiter=",",
        header=",".join(columns),
        comments="",
        fmt="%.17g",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument(
        "--baseline", type=Path, required=True, help="lts_application output folder"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--traces", type=Path, help="CSV of raw Ez samples from both studies")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    result = study(args)
    args.summary.parent.mkdir(exist_ok=True, parents=True)
    args.summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.traces is not None:
        write_traces(args.traces, args.baseline, args.output)
