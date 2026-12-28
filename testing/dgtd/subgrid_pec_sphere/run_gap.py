"""Compare both Verlet clocks on a PEC sphere separated from a cube by 0.25 mm."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import gprMax as g
from examples.dgtd.pec_sphere.sampling import RADIUS, read_fields, read_solve_seconds
from examples.dgtd._shared.runner import add_lts_levels, case_parser, run_case
from examples.dgtd_subgrid.pec_sphere.host import CENTER, INNER_HI, INNER_LO, build_host


def build_scene(integrator, lts_levels=4):
    scene = build_host()
    scene.add(g.TimeStepStabilityFactor(f=0.5))
    region = g.SubGridDGTD(INNER_LO, INNER_HI, id="sphere")
    region.add(g.Sphere(p1=CENTER, r=RADIUS, material_id="pec"))
    region.add(g.Box(p1=(0.0594, 0.0594, 0.07625), p2=(0.0606, 0.0606, 0.07745), material_id="pec"))
    region.add(
        g.DGTDMesh(
            preset="coarser",
            max_frequency=6e9,
            max_size=0.0025,
            boundary_size=0.003,
            curvature_points=60,
        )
    )
    region.add(g.DGTDSolver(time_integrator=integrator, lts_levels=lts_levels))
    scene.add(region)
    return scene


def compare(folder):
    report = {}
    baseline = None
    fields = []
    for method in ("verlet", "lts-verlet"):
        with h5py.File(folder / (method + ".h5")) as h:
            dg = h["dgtd"]
            attrs = dg.attrs
            if attrs["time_integrator"] != method or attrs["interior_flux"] != "centered":
                raise ValueError(f"Unexpected integrator in {method}.h5")
            run = (attrs["mesh_sha256"], h.attrs["dt"], h.attrs["Iterations"], attrs["backend"])
            if baseline is not None and run != baseline:
                raise ValueError("Compare identical meshes, host clocks, windows and backends")
            baseline = run
            fields.append(read_fields(h))
            if attrs["lts_levels"] > 1 and not 0 < attrs["slow_tetrahedra"] < attrs["tetrahedra"]:
                raise ValueError(
                    "The gap benchmark requires at least two active electric time levels"
                )
            report[method] = dict(
                dt_s=float(attrs["dt"]),
                lts_levels=int(attrs["lts_levels"]),
                steps_per_host=2 * int(attrs["substeps_per_half_step"]),
                slow_tetrahedra=int(attrs.get("slow_tetrahedra", 0)),
                solve_s=read_solve_seconds(folder / (method + ".log")),
            )
            if method == "lts-verlet":
                report[method]["stride_counts"] = {
                    str(int(s)): int(n)
                    for s, n in zip(*np.unique(dg["element_time_stride"][:], return_counts=True))
                }
            report["mesh_sha256"] = str(attrs["mesh_sha256"])
            report["tetrahedra"] = int(attrs["tetrahedra"])
    norm = np.linalg.norm(fields[0])
    if not norm or not np.linalg.norm(fields[1]):
        raise ValueError("Missing scattered field")
    report["relative_complex_field_difference"] = float(
        np.linalg.norm(fields[1] - fields[0]) / norm
    )
    report["speedup"] = report["verlet"]["solve_s"] / report["lts-verlet"]["solve_s"]
    return report


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.set_defaults(output=Path("runs/subgrid_gap"))
    add_lts_levels(parser)
    args = parser.parse_args()
    for method in ("verlet", "lts-verlet"):
        if (args.output / (method + ".log")).exists():
            parser.error(
                "Choose a fresh --output directory to keep the two timing records together"
            )
    for method in ("verlet", "lts-verlet"):
        run_case(build_scene(method, args.lts_levels), args, method)
    if not args.geometry_only:
        result = json.dumps(compare(args.output), indent=2)
        (args.output / "comparison.json").write_text(result + "\n")
        print(result)
