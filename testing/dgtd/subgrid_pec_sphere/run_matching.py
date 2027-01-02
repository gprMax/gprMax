"""Run the full-Courant PEC sphere once for each matching option and refined Yee."""

import argparse
import json
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py

from gprMax.dgtd import INTERFACE_MATCHING
from examples.dgtd._shared.runner import run_case
from examples.dgtd_subgrid.pec_sphere import run_dgtd
from testing.dgtd.subgrid_pec_sphere import run_fdtd


def run(output, gpu, refine=True):
    output.mkdir(parents=True, exist_ok=False)
    jobs = ["fdtd_hsg", *INTERFACE_MATCHING]
    manifest = dict(
        pid=os.getpid(),
        command=sys.argv,
        gpu=gpu,
        jobs=jobs,
        completed=[],
        status="running",
        mesh_refinement=refine,
        integrator="lts-verlet",
    )
    path = output / "manifest.json"

    def save():
        path.write_text(json.dumps(manifest, indent=2))

    save()
    try:
        for name in jobs:
            print(f"Starting {name}", flush=True)
            args = argparse.Namespace(output=output, gpu=gpu, geometry_only=False)
            if name == "fdtd_hsg":
                prefix = run_case(run_fdtd.build_scene(), args, "fdtd_hsg_r3", yee_subgrid=True)
            else:
                args.output = output / name
                scene = run_dgtd.build_scene(
                    interface_matching=name,
                    host_courant=1.0,
                    mesh_refinement=refine,
                )
                prefix = run_case(scene, args, "dgtd_subgrid_p2")
            with h5py.File(prefix.with_suffix(".h5")) as h:
                if name != "fdtd_hsg":
                    attrs = h["dgtd"].attrs
                    expected = "broadband" if name == "auto" else name
                    if (attrs["time_integrator"], attrs["lts_levels"], attrs["geometry_order"]) != (
                        "lts-verlet",
                        4,
                        2,
                    ):
                        raise ValueError("Expected P2/Q2 with up to four local time steps")
                    if refine:
                        pilot = h["dgtd/mesh_refinement/pass_1"].attrs
                        manifest.setdefault("refinement", {})[name] = str(pilot["reason"])
                    if attrs["interface_matching_requested"] != name or attrs["interface_matching"] != expected:
                        raise ValueError(f"Unexpected interface for {name}")
                    if attrs["mesh_sha256"] != manifest.setdefault("mesh", str(attrs["mesh_sha256"])):
                        raise ValueError(
                            "DG mesh changed across profiles. Repeat with --no-refinement to hold it fixed."
                        )
                if h.attrs["dt"] != manifest.setdefault("dt", float(h.attrs["dt"])):
                    raise ValueError("Host steps differ")
            manifest["completed"].append(name)
            save()
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--no-refinement", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/subgrid_pec_sphere/matching"))
    args = parser.parse_args()
    run(args.output, args.gpu, not args.no_refinement)
