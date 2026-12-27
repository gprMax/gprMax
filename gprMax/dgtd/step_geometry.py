"""STEP declarations and the boundary between SI models and millimetre CAD."""

import json
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import _geometry_origin


def _step_path(path):
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() not in (".stp", ".step") or not path.is_file():
        raise ValueError(f"STEPGeometry requires an existing .step or .stp file: {path}")
    return path


@dataclass(frozen=True)
class STEPGeometry:
    """Import a placed STEP assembly inside a bounded DGTD domain or subgrid.

    Supply a STEPtoVoxel assignment CSV or a mapping from component names to
    material IDs (None excludes a part). CSV priorities increase with precedence.
    A mapping uses insertion order, last wins. Assignments apply after native
    solids. Rotate by x, y, z angles in degrees in rotate_order about the CAD
    origin (default) or bounding box centre ("bbox"), then translate by origin
    in global metres. Add distinct placements in order, later parts win.
    In 2D, section is the global
    coordinate in metres along the invariant axis before projection.

    sheet_faces selects an extremal planar face of a metal solid, e.g.
    {"PATCH": "z-"}. Omit it to retain the conductor thickness. cache_dir
    enables reuse of identical meshes across processes and parameter sweeps.
    """

    path: Path | str
    materials: Path | str | dict[str, str | None]
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotate_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    section: float | None = None
    sheet_faces: dict[str, str] = field(default_factory=dict)
    cache_dir: Path | str | None = None
    rotate_about: str = "origin"
    rotate_order: str = "xyz"

    def __post_init__(self):
        object.__setattr__(self, "path", _step_path(self.path))
        object.__setattr__(self, "origin", _geometry_origin(self.origin))
        angles = np.asarray(self.rotate_deg, dtype=float)
        if angles.shape != (3,) or not np.isfinite(angles).all():
            raise ValueError("rotate_deg needs three finite angles")
        object.__setattr__(self, "rotate_deg", tuple(map(float, angles)))
        if self.rotate_about not in ("origin", "bbox"):
            raise ValueError("STEP rotate_about must be origin or bbox")
        if not isinstance(self.rotate_order, str) or sorted(self.rotate_order) != list("xyz"):
            raise ValueError("STEP rotate_order must be a permutation of xyz")
        if self.section is not None and (
            isinstance(self.section, bool)
            or not isinstance(self.section, Real)
            or not np.isfinite(self.section)
        ):
            raise ValueError("STEP section must be a finite coordinate in metres")
        if self.cache_dir is not None:
            object.__setattr__(self, "cache_dir", Path(self.cache_dir).expanduser().resolve())
        if isinstance(self.materials, dict):
            if not self.materials:
                raise ValueError("STEPGeometry needs a material assignment for each part")
            for part, material in self.materials.items():
                if (
                    not isinstance(part, str)
                    or not part.strip()
                    or (
                        material is not None
                        and (not isinstance(material, str) or not material.strip())
                    )
                ):
                    raise ValueError("Map named STEP parts to material names or None")
        else:
            path = Path(self.materials).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"Missing STEP materials CSV: {path}")
            object.__setattr__(self, "materials", path)
        if not isinstance(self.sheet_faces, dict) or any(
            face not in ("x-", "x+", "y-", "y+", "z-", "z+") for face in self.sheet_faces.values()
        ):
            raise ValueError("STEP sheet_faces selects x-, x+, y-, y+, z- or z+")

    @staticmethod
    def inspect(path):
        """List occurrence names and approximate bounds in metres in the original CAD frame."""
        from .step_mesh import _run

        options = dict(path=str(_step_path(path)), rotate_deg=(0, 0, 0))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "step.json").write_text(json.dumps(options))
            _run(directory, ["-m", "gprMax.dgtd.step_brep", tmp], "inspection")
            return json.loads((directory / "parts.json").read_text())

    def assignments(self):
        if isinstance(self.materials, dict):
            return {
                name: (material, i) for i, (name, material) in enumerate(self.materials.items())
            }
        from gprMax.toolboxes.STEPtoVoxel.converter import _read_assignments

        return {
            part: (a.material.name if a.include else None, a.priority)
            for part, a in _read_assignments(self.materials).items()
        }

    def material_objects(self, existing):
        """Use complete scalar CSV seeds only where the scene has no explicit definition."""
        if isinstance(self.materials, dict):
            return []
        from gprMax.toolboxes.STEPtoVoxel.converter import _read_assignments
        from gprMax.user_objects.cmds_multiuse import Material

        skip = {"free_space", "pec", "pmc", *existing}
        definitions = {}
        for entry in _read_assignments(self.materials).values():
            m = entry.material
            if not entry.include or m.name in skip:
                continue
            if None in (m.er, m.se, m.mr, m.sm):
                raise ValueError(
                    f"Supply a material definition or complete STEP CSV fields for {m.name!r}"
                )
            if definitions.setdefault(m.name, m) != m:
                raise ValueError(f"Conflicting STEP material definitions for {m.name!r}")
        return [
            Material(id=m.name, er=m.er, se=m.se, mr=m.mr, sm=m.sm) for m in definitions.values()
        ]

    def _options(self, cad, plane):
        if (plane is None) != (self.section is None):
            raise ValueError("STEPGeometry requires section in 2D and forbids it in 3D")
        assignments = self.assignments()
        opaque = {"pec", "pmc", *cad["impedance_walls"]}
        for part in self.sheet_faces:
            if part not in assignments or assignments[part][0] not in opaque:
                raise ValueError(f"STEP sheet {part!r} requires an opaque wall material")
        return dict(
            path=str(self.path),
            assignments=assignments,
            origin=self.origin,
            rotate_deg=self.rotate_deg,
            rotate_about=self.rotate_about,
            rotate_order=self.rotate_order,
            sheet_faces=self.sheet_faces,
            section=None if plane is None else float(self.section),
            cache_dir=str(self.cache_dir) if self.cache_dir else None,
        )

    def configure(self, cad, plane, instances=()):
        """Keep OCC booleans at native millimetre scale, including host cutting planes."""
        step = cad["step"] = self._options(cad, plane)
        if instances:
            others = [obj._options(cad, plane) for obj in instances]
            if any(obj.section != self.section for obj in instances):
                raise ValueError("All STEP placements must use the same global section")
            caches = {item["cache_dir"] for item in [step, *others] if item["cache_dir"]}
            if len(caches) > 1:
                raise ValueError("Use one STEP cache_dir per DGTD mesh")
            step.update(instances=others, cache_dir=next(iter(caches), None))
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
                {
                    k: (np.asarray(v) * 1000).tolist() if k in lengths and v is not None else v
                    for k, v in p.items()
                },
            )
            for kind, p in cad["solids"]
        ]
        for kind, params in cad["solids"]:
            if kind == "Grass" and params["rough"]:
                params["rough"] = dict(
                    params["rough"], limits=(np.asarray(params["rough"]["limits"]) * 1000).tolist()
                )
