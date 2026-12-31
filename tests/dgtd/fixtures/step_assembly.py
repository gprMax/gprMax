"""Preview a probe-fed STEP assembly or a fitted 2D section of its substrate."""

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
