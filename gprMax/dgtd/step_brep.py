"""Isolate XCAF assembly transfer from the OpenCASCADE library used by Gmsh."""

import json
import sys
from pathlib import Path

from gprMax.toolboxes.STEPtoVoxel.markers import classify_marker_name


def _write(shape, path, binding):
    if binding == "cadquery-ocp":
        from OCP.BRepTools import BRepTools
        from OCP.TopTools import TopTools_FormatVersion

        # Version 1 is readable by older Gmsh builds. No triangulation or normals.
        write = getattr(BRepTools, "Write_s", None) or BRepTools.Write
        write(
            shape, str(path), False, False, TopTools_FormatVersion.TopTools_FormatVersion_VERSION_1
        )
    else:
        from OCC.Core.BRepTools import breptools

        breptools.Write(shape, str(path))
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("Failed to transfer STEP boundary representation")


def export_parts(directory):
    """Resolve STEP names and positions once per occurrence, before Boolean operations."""
    try:
        from gprMax.toolboxes.STEPtoVoxel import step_parser as parser
        from gprMax.toolboxes.STEPtoVoxel._occ import BACKEND
    except ImportError as exc:
        raise ImportError("STEPGeometry needs gprMax[step] or pythonocc-core") from exc

    options = json.loads((directory / "step.json").read_text())
    # A fresh STEPCAF reader normalises file units to millimetres by default.
    cfg = parser.ParserConfig(
        force_units_to_metres=False,
        rotate_about="bbox_global" if options.get("rotate_about") == "bbox" else "origin",
        rotate_order=options.get("rotate_order", "xyz"),
        enable_global_rotation=any(options["rotate_deg"]),
        rotate_deg=options["rotate_deg"],
    )
    parts, shapes = parser.placed_parts(options["path"], cfg)
    mapping = options.get("assignments")
    names = {p.name for p in parts}
    if mapping is not None and (names != set(mapping) or len(names) != len(parts)):
        raise ValueError(
            f"STEP assignments must match unique occurrences. Missing {sorted(names - mapping.keys())}, "
            f"unknown {sorted(mapping.keys() - names)}"
        )
    records = []
    for part in parts:
        marker = classify_marker_name(part.name)
        loc = part.occurrence_location.Transformation()
        record = dict(
            uid=part.uid,
            name=part.name,
            raw_name=part.raw_step_name,
            step_id=part.step_entity_id,
            source=part.name_source,
            confidence=part.name_confidence,
            occurrence_path=part.occurrence_path,
            marker=marker,
            occurrence_transform_mm=[[loc.Value(i, j) for j in range(1, 5)] for i in range(1, 4)],
        )
        if mapping is None:
            box = parser.Bnd_Box()
            parser.brepbndlib.Add(shapes[part.uid], box)
            values = [v * 1e-3 for v in box.Get()]
            records.append(dict(record, bounds_m=[values[:3], values[3:]]))
            continue
        material, priority = mapping[part.name]
        if material is None and not marker:
            continue
        if part.name_source == "representation_order_fallback":
            raise ValueError(f"Ambiguous STEP part {part.name!r} identified only by file order")
        if marker and material is not None:
            raise ValueError(f"Exclude STEP marker {part.name!r} from the material assignments")
        if part.uid not in shapes or shapes[part.uid].IsNull():
            raise ValueError(f"Missing CAD shape for {part.name!r}")
        _write(shapes[part.uid], directory / f"{part.uid}.brep", BACKEND)
        records.append(dict(record, material=material, priority=priority))
    (directory / "parts.json").write_text(json.dumps(records))


if __name__ == "__main__":
    export_parts(Path(sys.argv[1]))
