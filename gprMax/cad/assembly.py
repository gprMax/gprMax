"""Named exact geometry, independent of grids and solver configuration."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .geometry import CADGeometry
from .transforms import Placement


@dataclass
class Assembly(Placement):
    """Placed bodies in global metres. Add in order of increasing priority.

    Adding a body modifies the collection. Placement and material assignment
    return new collections and leave the original bodies intact.
    """

    parts: dict[str, CADGeometry] = field(default_factory=dict)
    metadata: dict[str, dict] = field(default_factory=dict)
    source: str | None = None
    _definitions: tuple = field(default=(), repr=False)

    def add(self, body: CADGeometry, *, name: str):
        """Append a uniquely named solid or sheet to this assembly."""
        if not isinstance(body, CADGeometry):
            raise TypeError("An assembly part must be a CADGeometry")
        if not isinstance(name, str) or not name.strip() or name in self.parts:
            raise ValueError(f"Expected a unique non-empty part name, got {name!r}")
        self.parts[name] = body
        self.metadata[name] = {"uid": len(self.parts), "name": name}
        return self

    def add_marker(self, name, position, endpoint=None):
        """Mark a source, receiver or port by a point or line in global metres."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex

        from . import occ
        from .voxelization.markers import classify_marker_name

        kind = classify_marker_name(name)
        if not kind:
            raise ValueError("A marker name must start with source, receiver or port")
        p = occ.xyz(position) * 1000
        if endpoint is not None:
            q = occ.xyz(endpoint) * 1000
            if np.linalg.norm(q - p) <= occ.TOL:
                raise ValueError("The two ends of a line marker must be distinct")
            shape = occ.line(p, q)
        else:
            shape = BRepBuilderAPI_MakeVertex(occ.point(p)).Vertex()
        self.add(CADGeometry._reference(shape), name=name)
        self.metadata[name]["marker"] = kind
        return self

    def __getitem__(self, name):
        return self.parts[name]

    @property
    def bounds(self):
        """Lower and upper corners of the complete assembly in metres."""
        if not self.parts:
            raise ValueError("An empty assembly has no bounds")
        boxes = np.array([part.bounds for part in self.parts.values()])
        return tuple(boxes[:, 0].min(axis=0)), tuple(boxes[:, 1].max(axis=0))

    def transformed(self, **kwargs):
        """Apply the same global affine transformation to every occurrence."""
        parts = {key: part.transformed(**kwargs) for key, part in self.parts.items()}
        return replace(self, parts=parts, metadata={key: dict(row) for key, row in self.metadata.items()})

    def inspect(self):
        """List names, source metadata and current bounds in metres."""
        return [dict(self.metadata.get(name, {}), name=name, bounds_m=body.bounds) for name, body in self.parts.items()]

    def assigned(self, materials, *, sheet_faces=None):
        """Map part names to material IDs or None, or read a material CSV.

        Later mapping entries win overlaps. CSV priorities increase with
        precedence. Select an extremal planar face with e.g. {"patch": "z-"}.
        """
        definitions = ()
        if isinstance(materials, (str, Path)):
            from .io.assignments import read_assignments

            rows = read_assignments(Path(materials))
            definitions = tuple(row.material for row in rows.values() if row.include)
            assignments = {
                name: (row.material.name if row.include else None, row.priority) for name, row in rows.items()
            }
        else:
            assignments = {key: (value, i) for i, (key, value) in enumerate(materials.items())}
        if assignments.keys() != self.parts.keys():
            raise ValueError(
                f"Missing {sorted(self.parts.keys() - assignments.keys())}, "
                f"unknown {sorted(assignments.keys() - self.parts.keys())} in CAD material assignments"
            )
        sheets = sheet_faces or {}
        if sheets.keys() - self.parts.keys():
            raise ValueError("Unknown CAD part in sheet_faces")
        parts, metadata = {}, {}
        for name in self.parts:
            material, priority = assignments[name]
            if material is not None and (not isinstance(material, str) or not material.strip()):
                raise ValueError("Map named CAD parts to material IDs or None")
            record = dict(self.metadata.get(name, {}), priority=priority, excluded=material is None)
            if isinstance(materials, (str, Path)):
                record["geometry_tag"] = rows[name].geometry_tag
            if material and record.get("marker"):
                raise ValueError(f"Exclude STEP marker {name!r} from material assignments")
            body = self.parts[name]
            if name in sheets:
                body = body.extremal_face(sheets[name])
                record["sheet_face"] = sheets[name]
            parts[name] = body.assigned(material_id=material)
            metadata[name] = record
        return replace(self, parts=parts, metadata=metadata, _definitions=definitions)

    def assignments(self):
        """Return the assigned material and priority for each occurrence."""
        return {
            name: (body.material_id, self.metadata.get(name, {}).get("priority", i))
            for i, (name, body) in enumerate(self.parts.items())
        }

    def ordered_parts(self):
        """Paint high priorities last. At a CSV tie the first file occurrence wins."""
        priorities = self.assignments()
        for name in sorted(reversed(self.parts), key=lambda key: priorities[key][1]):
            record = self.metadata.get(name, {})
            if not record.get("excluded") and not record.get("marker"):
                yield name, self.parts[name]

    def write_step(self, path):
        """Export a named assembly, retaining component placements."""
        from .io.step import write_assembly

        return write_assembly(self, path)
