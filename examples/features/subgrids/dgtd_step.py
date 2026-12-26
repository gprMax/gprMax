"""Preview a probe-fed STEP assembly or a fitted 2D section of its substrate."""

import argparse
import json
from math import inf
from pathlib import Path

import gprMax as g

ASSEMBLY = Path(g.__file__).parent / "toolboxes/STEPtoVoxel/examples/patch_antenna"


def scene(mode="3D", *, coupled=False, sheets=False, cache_dir=None):
    """Build a geometry check. The excluded port1 marker does not drive the antenna."""
    model = g.Scene()
    planar = mode != "3D"
    if planar:
        model.add(g.DomainMode(mode=mode))
    model.add(g.TimeWindow(iterations=2))
    model.add(g.OMPThreads(n=2))
    lo = (0.020, 0.020, 0 if planar else 0.020)
    hi = (0.044, 0.044, inf if planar else 0.028)
    if coupled:
        model.add(g.Domain(p1=(0.064, 0.064, inf if planar else 0.048)))
        model.add(g.Discretisation(p1=(0.002,) * 3))
        model.add(g.PMLThickness(thickness=3))
        region = g.SubGridDGTD(lo, hi)
    else:
        region = g.DGTDDomain(lo, hi)
    region.add(
        g.STEPGeometry(
            path=ASSEMBLY / "PROBE_FED.stp",
            materials=ASSEMBLY / "materials.csv",
            origin=(0.032, 0.032, 0.024),
            section=0.023746 if planar else None,
            sheet_faces={"PATCH": "z-", "GROUND": "z+"} if sheets else {},
            cache_dir=cache_dir,
        )
    )
    region.add(
        g.DGTDMesh(
            preset="normal", max_frequency=12e9, max_size=0.002, geometry_order=2, match_yee=coupled
        )
    )
    region.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet" if coupled else "rk4"))
    model.add(region)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("3D", "TM", "TE"), default="3D")
    parser.add_argument("--coupled", action="store_true", help="Match the mesh to a Yee host")
    parser.add_argument(
        "--sheets", action="store_true", help="Replace patch and ground by PEC faces"
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("step_patch"))
    args = parser.parse_args()
    model = scene(args.mode, coupled=args.coupled, sheets=args.sheets, cache_dir=args.cache_dir)
    g.run(scenes=[model], outputfile=args.output, geometry_only=True, cpu_precision="double")
    report = json.loads(args.output.with_suffix(".dgtd.step.json").read_text())
    print(f"Mesh has {report['elements']} elements, fine step {report['integration_dt_s']:.6g} s")
    print("CAD markers", report["markers"])
