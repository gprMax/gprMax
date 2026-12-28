"""Run the coarse-preset PEC sphere with automatic geometry, local steps and one pilot."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import numpy as np

from examples.dgtd.pec_sphere import run_dgtd as standalone
from examples.dgtd.pec_sphere.sampling import FREQ, read_rcs, read_solve_seconds, relative_error, rms
from examples.dgtd._shared.runner import run_case
from examples.dgtd_subgrid.pec_sphere import run_dgtd as coupled
from testing.dgtd.subgrid_pec_sphere.plot import mie_cuts, normalized_rcs, sphere_target


def evaluate(prefix, mode, p, q, refine):
    with h5py.File(prefix.with_suffix(".h5")) as h:
        dg = h["dgtd"]
        a = dg.attrs
        method = "lts-verlet" if mode == "subgrid" else "lts-ab3"
        if (a["order"], a["geometry_order"], a["time_integrator"], a["lts_levels"]) != (
            p,
            q,
            method,
            4,
        ):
            raise ValueError("Unexpected field, mesh or time stepping configuration")
        if sphere_target(dg) is not None:
            raise ValueError("Expected a PEC sphere")
        band = h["ntff/box/frequency/band"]
        if mode == "subgrid":
            if h.attrs["Iterations"] != 334 or a["interface_matching"] != "broadband":
                raise ValueError("Expected the complete full-Courant broadband subgrid run")
            np.testing.assert_allclose(
                h.attrs["dt"] * 299792458 * np.sqrt(3) / 0.0025, 1, rtol=1e-10
            )
            sigma, scale = normalized_rcs(h)
            weakest = 10 * np.log10(scale.min() / scale.max())
            seconds = read_solve_seconds(prefix.with_suffix(".log"))
        else:
            np.testing.assert_allclose(
                (h.attrs["Iterations"] - 1) * h.attrs["dt"], 2.4e-9, atol=0, rtol=1e-10
            )
            if not np.all(band["rcs_valid"][:]):
                raise ValueError("Weak incident field in standalone sphere run")
            sigma = read_rcs(h)
            weakest = np.min(band["incident_relative_power_db"][:])
            seconds = float(a["time_loop_seconds"])
        errors = relative_error(sigma, mie_cuts(None))
        strides = dg["element_time_stride"][:]
        counts = [int(np.sum(strides == s)) for s in (1, 2, 4, 8)]
        if sum(counts) != a["tetrahedra"] or not np.isfinite(errors).all():
            raise ValueError("Invalid tier counts or scattering samples")
        row = dict(
            mode=mode,
            p=p,
            q=q,
            backend=str(a["backend"]),
            integrator=method,
            matching=str(a.get("interface_matching", "")),
            gmsh=str(a["gmsh_version"]),
            tetrahedra=int(a["tetrahedra"]),
            curved=int(a["curved_tetrahedra"]),
            mesh=str(a["mesh_sha256"]),
            h_s=float(a["integration_dt"]),
            solve_s=seconds,
            weakest_incident_db=float(weakest),
            band_rms=float(rms(errors)),
            errors=errors.tolist(),
            **dict(zip(("n_h", "n_2h", "n_4h", "n_8h"), counts)),
        )
        if refine:
            report = dg["mesh_refinement"]
            pilot = report["pass_1"].attrs
            row.update(
                base=int(report.attrs["base_tetrahedra"]),
                base_hash=str(report.attrs["base_mesh_sha256"]),
                refinement_s=float(report.attrs["elapsed_seconds"]),
                accepted=bool(pilot["accepted"]),
                reason=str(pilot["reason"]),
                pilot=int(pilot.get("pilot_tetrahedra", 0)),
                work_ratio=float(pilot.get("work_ratio", 0)),
            )
            if (row["mesh"] != row["base_hash"]) != row["accepted"]:
                raise ValueError("Mesh does not agree with refinement report")
    return row


def run(output, gpu, modes, orders, refine, controls, repeats):
    output.mkdir(parents=True, exist_ok=False)
    cases = [
        (mode, p, q)
        for p in orders
        for mode in modes
        for q in (sorted({1, min(p, 3)}) if controls else [min(p, 3)])
    ]
    jobs = [
        (m, p, q, i)
        for i in range(repeats)
        for m, p, q in (cases if i % 2 == 0 else reversed(cases))
    ]
    report = dict(
        pid=os.getpid(),
        command=sys.argv,
        gpu=gpu,
        refine=refine,
        frequencies_hz=FREQ.tolist(),
        jobs=jobs,
        completed=[],
        status="running",
    )
    path = output / "manifest.json"

    def save():
        path.write_text(json.dumps(report, indent=2, allow_nan=False))

    save()
    try:
        for mode, p, q, i in jobs:
            name = f"{mode}_p{p}_q{q}_{i}"
            print("Starting", name, flush=True)
            args = argparse.Namespace(output=output, gpu=gpu, geometry_only=False)
            opts = dict(
                order=p,
                geometry_order="auto" if q == min(p, 3) else q,
                integrator="auto",
                mesh_refinement=refine,
            )
            start = perf_counter()
            if mode == "subgrid":
                scene = coupled.build_scene(boundary_size=None, interface_matching="auto", **opts)
            else:
                scene = standalone.build_scene(size=None, **opts)
            prefix = run_case(scene, args, name)
            elapsed = perf_counter() - start
            row = evaluate(prefix, mode, p, q, refine)
            report["completed"].append(dict(case=name, wall_s=elapsed, **row))
            save()
            print(name, row["band_rms"], row["solve_s"], row.get("reason"), flush=True)
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument(
        "--modes", nargs="+", choices=("standalone", "subgrid"), default=["subgrid", "standalone"]
    )
    parser.add_argument("--orders", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument(
        "--linear-controls", action="store_true", help="Repeat P2–P4 with Q1 geometry"
    )
    parser.add_argument("--no-refinement", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if (
        args.repeats < 1
        or len(set(args.orders)) != len(args.orders)
        or len(set(args.modes)) != len(args.modes)
    ):
        parser.error("Use distinct modes and orders and a positive repeat count")
    run(
        args.output,
        args.gpu,
        args.modes,
        args.orders,
        not args.no_refinement,
        args.linear_controls,
        args.repeats,
    )
