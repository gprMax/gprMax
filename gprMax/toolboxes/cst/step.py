"""Explicit import and verification of a named, global CST STEP export.

CST writes one product for an entire flat model, with the actual shape names
on the manifold entities. A disconnected CST solid has several such entities
with the same name. STEP does not encode CST's electrical material definitions.
"""

import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gprMax.cad import CADGeometry

from .coordinates import SolidFrame
from .geometry import Solid


_UNASSIGNED = "__unassigned_step__"


def _embedded_assembly(records, p):
    """Only open a numbered record from the archive, never a path in VBA."""
    from gprMax.cad import read_step as read_cad

    p.reject("scaletounit", "healing", "updatematerialpropertiesfrommateriallibrary")
    if "read" not in p.fields or not p.flag("importattributes", True):
        raise ValueError("CST STEP.Read needs named STEP attributes")
    source = p.text("filename")
    match = re.fullmatch(r"\*([^/\\:*?<>|]*)(\.stp|\.step)", source, re.I)
    identifier = p.text("id")
    if not match or not re.fullmatch(r"[0-9]+", identifier):
        raise ValueError("Expected an embedded CST STEP filename and numeric ID")
    key = f"{match[1]}_{identifier}{match[2]}".encode().lower()
    if key not in records:
        raise ValueError(f"Missing embedded STEP record for {source!r}, ID {identifier}")
    data = records[key].read()
    # XCAF can open files referenced by a multi-file assembly. Archive
    # imports must be self-contained, including their product definitions.
    if re.search(rb"\b(?:DOCUMENT_FILE|EXTERNAL_SOURCE|EXTERNALLY_DEFINED_ITEM|REFERENCE)\s*[(;]", data, re.I):
        raise ValueError("An embedded CST STEP assembly must be self-contained")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "geometry.step"
        path.write_bytes(data)
        return read_cad(path)


def _import_name(info):
    """Preserve explicit CST names, or the hierarchy of a named product."""
    from gprMax.cad.io.step_metadata import is_generated_name

    raw = info["raw_name"]
    if not raw or info["confidence"] not in ("exact", "high") or ":" in raw:
        raise ValueError(f"No reliable part name in embedded CST STEP for {raw!r}")
    if "|" in raw:
        component, name = raw.rsplit("|", 1)
        if not component or not name:
            raise ValueError(f"Incomplete CST STEP name {raw!r}")
        return f"{component}:{name}"
    if info["source"] == "xcaf_definition":
        parents = [v for v in info["occurrence_path"] if v and not is_generated_name(v)]
        if parents:
            return f"{'/'.join([*parents, raw])}:{raw}"
    return f"default:{raw}"


def import_embedded(history, p):
    """Replay STEP.Read in the active frame, retaining subsequent CAD edits."""
    from gprMax.cad import occ
    from .topology import Body
    from .transforms import free_name

    assembly = _embedded_assembly(history.step_files, p)
    model = history.cad
    for key, geometry in assembly.parts.items():
        info = assembly.metadata[key]
        name = _import_name(info)
        if name in history.solids:
            name = free_name(name, history.solids)
        # Only CST exports with component|solid names identify material
        # by presentation layer. Other layers may just be drawing numbers.
        layers = info["layers"]
        material = layers[0] if "|" in info["raw_name"] and len(layers) == 1 else _UNASSIGNED
        shape = geometry.shape()
        if model.local and p.flag("importtoactivecoordinatesystem", True):
            shape = occ.transform(shape, model.frame.axes, model.frame.origin)
        body = Body(shape)
        if geometry.dimension == 2:
            faces = list(occ.parts(shape, "Face"))
            if len(faces) == 1:
                body.faces[1] = faces[0]
        model.put(name, material, body)


def check_embedded_materials(project, geometry_only):
    """Allow geometry inspection while requiring assignments for simulation."""
    missing = [s.name for s in project.solids.values() if s.active and s.material == _UNASSIGNED]
    if missing:
        message = f"Assign CST materials to imported STEP bodies {missing}"
        if not geometry_only:
            raise ValueError(message)
        project.material_issues[_UNASSIGNED] = message


def _shapes(path):
    from gprMax.cad.io.step import read_named_entities

    for raw, shape in read_named_entities(path):
        component, sep, part = raw.rpartition("|")
        if not sep or not component or not part:
            raise ValueError(f"Missing CST component and solid name on STEP entity {raw!r}")
        yield component.replace("|", "/") + ":" + part, shape


def _measurements(name, entry, geom):
    """Match SI measurements, including CST's two-sided convention for sheets."""
    if isinstance(entry, dict):
        for field, value in (
            ("volume_m3", geom.volume),
            ("area_m2", geom.area),
            ("cst_area_m2", geom.area + geom.sheet_area),
        ):
            if field not in entry:
                continue
            reference = entry[field]
            if (
                isinstance(reference, bool)
                or not isinstance(reference, (float, int))
                or not np.isfinite(reference)
                or reference < 0
            ):
                raise ValueError(f"Invalid CST {field} for {name!r}")
            yield field, value, reference


def _material(name, entry, geom=None):
    """A CST measurement can catch a valid STEP solid representing the wrong region."""
    if geom is not None:
        # The shapes in STEP may approximate twisted or helical surfaces.
        # A sheet (zero volume) must always remain a sheet, at any scale.
        for field, value, reference in _measurements(name, entry, geom):
            if not np.isclose(value, reference, rtol=2e-3, atol=0):
                raise ValueError(
                    f"STEP {field} mismatch for {name!r}. CST reported {reference:.9g}, "
                    f"STEP measured {value:.9g}. Check the export and the material map."
                )
    if isinstance(entry, dict):
        entry = entry.get("material")
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError(f"Expected a final CST material name for STEP body {name!r}")
    return entry


def _mapping(materials, bodies):
    if isinstance(materials, (str, Path)):
        materials = json.loads(Path(materials).read_text(encoding="utf-8-sig"))
    if not isinstance(materials, dict) or not all(isinstance(key, str) for key in materials):
        raise ValueError("Provide the final CST name-to-material mapping for the STEP file")
    flags = [isinstance(record, dict) and "active" in record for record in materials.values()]
    if any(flags) and (not all(flags) or any(type(record["active"]) is not bool for record in materials.values())):
        raise ValueError("A final STEP simulation selection needs a boolean active field on every body")
    if materials.keys() != bodies.keys():
        raise ValueError(
            f"STEP material map mismatch. Missing {sorted(bodies.keys() - materials.keys())}, "
            f"unknown {sorted(materials.keys() - bodies.keys())}"
        )
    return materials, all(flags)


def read_step(path, materials):
    """Read CST WriteAll STEP with explicit material names and optional SI measurements."""
    solids, _ = read_step_selection(path, materials)
    return solids


def _frame(record, name):
    """Read a solid coordinate system. STEP only preserves the global geometry."""
    data = record.get("frame") if isinstance(record, dict) else None
    if data is None:
        return None
    message = f"Expected a finite origin in metres and a nonsingular frame basis for {name!r}"
    try:
        origin = np.asarray(data["origin"], float)
        basis = np.asarray(data["basis"], float)
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(message) from exc
    if (
        origin.shape != (3,)
        or basis.shape != (3, 3)
        or not np.isfinite(origin).all()
        or not np.isfinite(basis).all()
        or np.linalg.matrix_rank(basis) != 3
    ):
        raise ValueError(message)
    return SolidFrame(tuple(origin), tuple(map(tuple, basis)))


def read_step_selection(path, materials):
    """Return the solids and whether their simulation flags came from the export."""
    bodies = dict(_shapes(path))
    materials, selected = _mapping(materials, bodies)
    result = {}
    for name, shape in bodies.items():
        geom = CADGeometry.from_shape(shape)
        material = _material(name, materials[name], geom)
        active = materials[name]["active"] if selected else True
        record = materials[name]
        bounds = record.get("use_for_bounds", True) if isinstance(record, dict) else True
        if type(bounds) is not bool:
            raise ValueError(f"Expected a boolean use_for_bounds field for {name!r}")
        result[name] = Solid(
            name,
            material,
            *geom.bounds,
            kind="cad",
            geometry=geom,
            active=active,
            use_for_bounds=bounds,
            frame=_frame(record, name),
        )
    return result, selected


def _write_bodies(path, objects):
    from gprMax.cad.io.step import write_named_entities

    labels = {}
    for name, shape in objects.items():
        component, _, local = name.rpartition(":")
        if not component or not local or "|" in name:
            raise ValueError(f"Cannot export ambiguous CST body name {name!r}")
        labels[component.replace("/", "|") + "|" + local] = shape
    write_named_entities(path, labels)


def write_step(project, path, *, resolved=False):
    """Export named bodies and measured materials, verifying before publication."""
    return write_solids(project.resolved_solids() if resolved else project.solids, path)


def write_solids(solids, path):
    """Export the same set of solids as the inspection report."""
    path = Path(path)
    if path.suffix.casefold() not in (".step", ".stp"):
        raise ValueError("Use a .step or .stp extension for the geometry export")
    mapping = path.with_suffix(".materials.json")
    for target in (path, mapping):
        if target.exists():
            raise FileExistsError(target)
    if not solids:
        raise ValueError("No CST objects to export")
    shapes, records = {}, {}
    for name, solid in solids.items():
        cad = solid.cad()
        shapes[name] = cad.shape()
        records[name] = dict(
            material=solid.material,
            frame=asdict(solid.frame) if solid.frame is not None else None,
            active=solid.active,
            use_for_bounds=solid.use_for_bounds,
            area_m2=cad.area,
            volume_m3=cad.volume,
        )
    with TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / path.name
        sidecar = Path(temp) / mapping.name
        _write_bodies(output, shapes)
        sidecar.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        imported = read_step(output, sidecar)
        for name, solid in imported.items():
            if not np.allclose(solid.geometry.bounds, [solids[name].lo, solids[name].hi], atol=1e-7, rtol=1e-7):
                raise ValueError(f"STEP placement changed for {name}")
        # Only link completed, validated files. Never clobber an existing export.
        os.link(output, path)
        try:
            os.link(sidecar, mapping)
        except OSError:
            path.unlink()
            raise
    return path, mapping


def _check_record(solid, geom, record):
    """Report differences without replacing any settings in the project."""
    material = _material(solid.name, record)
    result = dict(reference_material=material, material_match=material == solid.material)
    for key, value, expected in _measurements(solid.name, record, geom):
        label = "cst_" + key.removeprefix("cst_")
        if key == "area_m2" and "cst_area_m2" in record:
            label = "single_sided_area_m2"
        result[label + "_error"] = abs(value - expected)
    if isinstance(record, dict):
        for flag in ("active", "use_for_bounds"):
            if flag in record:
                if type(record[flag]) is not bool:
                    raise ValueError(f"Expected a boolean {flag} field for {solid.name!r}")
                result[flag + "_match"] = record[flag] == getattr(solid, flag)
        if "frame" in record:
            expected = _frame(record, solid.name)
            actual = solid.frame
            result["frame_present_match"] = (actual is None) == (expected is None)
            if actual is not None and expected is not None:
                result["frame_origin_error_m"] = float(np.linalg.norm(np.subtract(actual.origin, expected.origin)))
                result["frame_basis_max_error"] = float(np.abs(np.subtract(actual.basis, expected.basis)).max())
    return result


def compare_step(project, path, *, materials=None, intersection=False, intersection_tolerance=0):
    """Compare CAD measures in SI units, optionally intersecting each pair.

    The optional extra tolerance in metres applies only to this comparison
    of two separately fitted surfaces. It never changes the imported body.
    A companion material map adds the assigned medium and any measurements
    recorded by CST. Entity counts are diagnostic as STEP may split seams.
    """
    from gprMax.cad import occ

    if not np.isfinite(intersection_tolerance) or intersection_tolerance < 0:
        raise ValueError("Expected a finite, non-negative STEP intersection tolerance in metres")
    if intersection_tolerance and not intersection:
        raise ValueError("STEP intersection tolerance requires intersection=True")
    bodies = dict(_shapes(path))
    if materials is not None:
        materials, _ = _mapping(materials, bodies)

    def counts(item):
        return {
            key: sum(1 for _ in occ.parts(item, kind))
            for key, kind in (("faces", "Face"), ("edges", "Edge"), ("vertices", "Vertex"))
        }

    result = {}
    for name in sorted(project.solids.keys() | bodies.keys()):
        if name not in project.solids:
            result[name] = {"missing": "history"}
            continue
        if name not in bodies:
            result[name] = {"missing": "step"}
            continue
        shape = bodies[name]
        dim = occ.dimension(shape)
        measure, centre = occ.properties(shape, dim)
        actual = project.solids[name].cad()
        rebuilt = actual.shape()
        history_counts, step_counts = counts(rebuilt), counts(shape)
        result[name] = {
            "dimension_match": actual.dimension == dim,
            "entity_counts_match": history_counts == step_counts,
            "history_entities": history_counts,
            "step_entities": step_counts,
            "max_bound_error_m": float(np.abs(occ.bounds(shape) / 1000 - actual.bounds).max()),
            "centroid_error_m": float(np.linalg.norm(centre / 1000 - actual.centroid)),
            "volume_error_m3": abs(actual.volume - (measure * 1e-9 if dim == 3 else 0)),
            "area_error_m2": abs(actual.area - occ.properties(shape, 2)[0] * 1e-6),
        }
        if materials is not None:
            result[name].update(_check_record(project.solids[name], actual, materials[name]))
        if intersection and actual.dimension == dim:
            if intersection_tolerance:
                result[name]["intersection_tolerance_m"] = intersection_tolerance
            first, second = occ.components(rebuilt), occ.components(shape)
            for degree, a, b in zip((3, 2), first, second):
                if a is None and b is None:
                    continue
                key = ("sheet_" if dim == 3 and degree == 2 else "") + "relative_symmetric_difference"
                if a is None or b is None:
                    result[name][key] = 1.0
                    continue
                common = occ.boolean(
                    "intersect", a, [b], simplify=False, tolerance=intersection_tolerance * 1000
                ).Shape()
                shared = occ.properties(common, degree)[0] if occ.dimension(common) == degree else 0.0
                x, y = occ.properties(a, degree)[0], occ.properties(b, degree)[0]
                # With coincident surfaces OCCT can keep either whole
                # operand. The difference must still be at least |x-y|.
                result[name][key] = max(abs(x - y), x + y - 2 * shared) / max(x, y)
    return result
