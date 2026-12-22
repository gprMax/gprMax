"""Exercise every interface, including the full projected delay, in a closed PEC cavity."""

import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from gprMax.dgtd import INTERFACE_MATCHING
from testing.dgtd.subgrid_interface_matching.compare import mesh
from testing.dgtd.subgrid_stability.run_dgtd import run


def sweep(output, gpu, steps, interval):
    output.mkdir(parents=True, exist_ok=False)
    profiles = ["broadband-phase", "none", "compact", "broadband", "auto"]
    assert set(profiles) == set(INTERFACE_MATCHING)
    manifest = dict(
        pid=os.getpid(), command=sys.argv, gpu=gpu, status="running", steps=steps, interval=interval,
        profiles=profiles, completed=[], box_cells=8, host_courant=1.0,
    )

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))

    save()
    try:
        for name in profiles:
            print(f"Starting {name}", flush=True)
            # Eight host cells across. Each Kuhn cube spans two host cells.
            lattice = mesh(size=np.full(3, 4), spacing=0.006, midpoint=5)
            with patch("gprMax.dgtd.runtime.read_mesh", return_value=lattice):
                report = run(
                    output / name, 2, steps, interval, gpu, host_courant=1.0,
                    interface_matching=name, wide=True, integrator="verlet", geometry_order=1,
                )
            resolved = "broadband" if name == "auto" else name
            if (
                report["outcome"] != "completed" or report["last_sample_step"] != steps
                or report["interface_matching_requested"] != name
                or report["interface_matching"] != resolved
                or report["mesh_hash"] != manifest.setdefault("mesh", report["mesh_hash"])
                or report["host_dt_s"] != manifest.setdefault("host_dt_s", report["host_dt_s"])
            ):
                raise ValueError(f"Invalid matching run for {name}")
            if name == "broadband-phase":
                with h5py.File(output / name / "dgtd_subgrid_p2.h5") as h:
                    for component in ("E", "H"):
                        blocks = h[f"dgtd/yee_storage/{component}_additions"][:]
                        if not np.all(np.linalg.norm(blocks, axis=(1, 2)) > 0):
                            raise ValueError(f"Inactive phase correction for {component}")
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
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("runs/subgrid_stability/matching"))
    args = parser.parse_args()
    sweep(args.output, args.gpu, args.steps, args.interval)
