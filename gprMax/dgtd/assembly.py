"""Describe already placed CAD bodies for the isolated DGTD mesher."""

from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np

from ..cad import Assembly


@dataclass(frozen=True)
class AssemblyPlacement:
    """A snapshot of placed geometry plus DGTD-only section and cache settings."""

    assembly: Assembly
    section: float | None
    cache_dir: Path | None

    def __post_init__(self):
        if self.section is not None and (
            isinstance(self.section, bool) or not isinstance(self.section, Real) or not np.isfinite(self.section)
        ):
            raise ValueError("CAD section must be a finite coordinate in metres")
        if self.cache_dir is not None:
            object.__setattr__(self, "cache_dir", Path(self.cache_dir).expanduser().resolve())

    def _options(self, cad, plane):
        if (plane is None) != (self.section is None):
            raise ValueError("A CAD assembly requires section in 2D and forbids it in 3D")
        from .bulk import axis_ids

        opaque = {"pec", "pmc", *cad["impedance_walls"]}
        records = []
        assignments = self.assembly.assignments()
        # The mesh painter visits equal priorities in reverse file order,
        # giving the first occurrence the same precedence as the voxelizer.
        for name in sorted(reversed(assignments), key=lambda k: assignments[k][1]):
            material, priority = assignments[name]
            body = self.assembly.parts[name]
            record = self.assembly.metadata.get(name, {})
            marker = record.get("marker")
            if record.get("excluded") and not marker:
                continue
            if record.get("source") == "representation_order_fallback":
                raise ValueError(f"Ambiguous STEP part {name!r} identified only by file order")
            if not marker:
                if body.material_ids is not None:
                    if material is not None or body.dimension != 3 or body.hybrid:
                        raise ValueError("Directional material_ids requires a single bulk material assignment")
                    material = axis_ids(body.material_ids)
                    record = dict(record, material_ids=body.material_ids)
                if not material:
                    raise ValueError(f"Missing CAD material assignment for {name!r}")
                if (body.dimension == 2 or body.hybrid) and material not in opaque:
                    raise ValueError(f"CAD sheet {name!r} requires an opaque wall material")
            records.append(
                dict(
                    record,
                    name=name,
                    marker=marker,
                    material=material,
                    priority=priority,
                    brep=body.brep,
                    bounds_m=body.bounds,
                )
            )
        return dict(path=self.assembly.source or "CAD assembly", records=records, section=self.section)

    def configure(self, cad, plane, instances):
        """Pass portable BReps and scale native tools to the same millimetre frame."""
        items = [self, *instances]
        if any(item.section != self.section for item in items):
            raise ValueError("All CAD placements must use the same global section")
        caches = {str(item.cache_dir) for item in items if item.cache_dir}
        if len(caches) > 1:
            raise ValueError("Use one CAD cache_dir per DGTD mesh")
        cad["step"] = dict(
            placements=[item._options(cad, plane) for item in items],
            path=self.assembly.source or "CAD assembly",
            section=self.section,
            cache_dir=next(iter(caches), None),
        )
        scale_to_mm(cad)


def scale_to_mm(cad):
    """Convert native entities to the millimetre frame of STEP and BRep imports."""
    cad["bounds"] = (np.asarray(cad["bounds"]) * 1000).tolist()
    cad["planes"] = (np.asarray(cad["planes"]) * 1000).tolist()
    lengths = {
        "p1",
        "p2",
        "p3",
        "r",
        "r1",
        "r2",
        "xr",
        "yr",
        "zr",
        "thickness",
        "radius",
        "ctr1",
        "ctr2",
        "extent1",
        "extent2",
        "coil_radius",
        "wire_radius",
        "pitch",
        "limits",
        "depth",
    }
    cad["solids"] = [
        (
            kind,
            {k: (np.asarray(v) * 1000).tolist() if k in lengths and v is not None else v for k, v in p.items()},
        )
        for kind, p in cad["solids"]
    ]
    for kind, params in cad["solids"]:
        if kind == "Grass" and params["rough"]:
            params["rough"] = dict(params["rough"], limits=(np.asarray(params["rough"]["limits"]) * 1000).tolist())
