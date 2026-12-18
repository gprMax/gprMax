"""Run the full-Courant PEC sphere once for each matching option and refined Yee."""

import argparse
import json
import os
import sys
from pathlib import Path

import h5py

from gprMax.dgtd import INTERFACE_MATCHING
from testing.dgtd.runner import run_case
from testing.dgtd.subgrid_pec_sphere import run_dgtd, run_fdtd


def run(output, gpu):
    output.mkdir(parents=True, exist_ok=False)
    jobs = ["fdtd_hsg", *INTERFACE_MATCHING]
    manifest = dict(pid=os.getpid(), command=sys.argv, gpu=gpu, jobs=jobs, completed=[], status="running")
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
                scene = run_dgtd.build_scene(interface_matching=name, host_courant=1.0)
                prefix = run_case(scene, args, "dgtd_subgrid_p2")
            with h5py.File(prefix.with_suffix(".h5")) as h:
                if name != "fdtd_hsg":
                    attrs = h["dgtd"].attrs
                    expected = "broadband" if name == "auto" else name
                    if attrs["interface_matching_requested"] != name or attrs["interface_matching"] != expected:
                        raise ValueError(f"Unexpected interface for {name}")
                    if attrs["mesh_sha256"] != manifest.setdefault("mesh", str(attrs["mesh_sha256"])):
                        raise ValueError("DG mesh changed across matching runs")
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
    parser.add_argument("--output", type=Path, default=Path("runs/subgrid_pec_sphere/matching"))
    args = parser.parse_args()
    run(args.output, args.gpu)
