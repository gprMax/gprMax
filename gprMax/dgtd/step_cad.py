"""Import OCCT boundary representations into the isolated DGTD Gmsh worker."""

import json
from pathlib import Path

import numpy as np


def _sheet(occ, volume, face, bounds):
    """Retain a whole extremal face, including its holes, for a sheet model."""
    axis = "xyz".index(face[0])
    coordinate = bounds[int(face[1] == "+"), axis]
    occ.synchronize()
    import gmsh

    surfaces = gmsh.model.getBoundary([volume], oriented=False)
    selected = []
    for entity in surfaces:
        limits = np.asarray(occ.getBoundingBox(*entity)).reshape(2, 3)[:, axis]
        if np.max(abs(limits - coordinate)) < 1e-5 and gmsh.model.getType(*entity) == "Plane":
            selected.append(entity)
    if len(selected) != 1:
        raise ValueError(f"Expected one planar STEP face at {face}, found {len(selected)}")
    sheet = occ.copy(selected)[0]
    occ.remove([volume], recursive=True)
    return sheet


def _section(occ, entity, axis, cut, plane, rectangle):
    # Intersect against a rectangle wider than the shape, avoiding artificial
    # cuts at the DG box. A wall sheet reduces to a physical curve.
    limits = np.array(occ.getBoundingBox(*entity)).reshape(2, 3)
    lo, hi = limits[:, axis]
    if cut < lo or cut > hi:
        occ.remove([entity], recursive=True)
        return []
    if min(cut - lo, hi - cut) < 1e-6:
        raise ValueError("STEP section coincides with a part boundary. Choose an interior plane")
    uv = [(axis + 1) % 3, (axis + 2) % 3]
    a, b = limits.copy()
    a[axis] = b[axis] = cut
    a[uv] -= 1
    b[uv] += 1
    face = (2, rectangle(occ, a, b))
    if entity[0] == 2:
        # An OCC Boolean common of two surfaces discards curves. Fragment
        # both faces so the cut becomes a shared curve, which can be embedded
        # in the cutting face or on its boundary for a closed contour.
        import gmsh

        fragments, groups = occ.fragment([face], [entity])
        occ.synchronize()

        def curves(surfaces):
            edges = gmsh.model.getBoundary(surfaces, combined=False, oriented=False)
            for surface in surfaces:
                edges.extend(gmsh.model.mesh.getEmbedded(*surface))
            return {edge for edge in edges if edge[0] == 1}

        shared = curves(groups[0]) & curves(groups[1])
        if not shared or set(groups[0]) & set(groups[1]):
            raise ValueError("Ambiguous STEP sheet section. Choose a plane crossing the sheet")
        pieces = occ.copy(sorted(shared))
        occ.remove(fragments, recursive=True)
    else:
        pieces, _ = occ.intersect([face], [entity])
    if any(d != entity[0] - 1 for d, _ in pieces):
        raise ValueError("Ambiguous STEP section. Choose a plane away from a tangent or seam")
    if pieces:
        occ.translate(pieces, *(np.eye(3)[axis] * (plane - cut)))
    return pieces


def import_parts(model, step, bounds, opaque, rectangle, axis=None):
    """Return ordered (entity, material) tools in global millimetres."""
    parts = []
    manifests = []
    for placement in step.get("placements", [step]):
        tools, manifest = _import_one(model, placement, bounds, opaque, rectangle, axis)
        parts.extend(tools)
        manifests.append(manifest)
    if len(manifests) == 1:
        report = manifests[0]
    else:
        report = dict(placements=manifests, mesh_units="mm", section_axis=axis,
                      section_m=step["section"], markers={}, parts=[])
        for index, manifest in enumerate(manifests, start=1):
            report["parts"].extend(dict(part, placement=index) for part in manifest["parts"])
            for name, marker in manifest["markers"].items():
                report["markers"][f"{index}/{name}"] = marker
    (Path(step["directory"]) / "assembly.json").write_text(json.dumps(report))
    return parts


def _import_one(model, step, bounds, opaque, rectangle, axis):
    directory = Path(step["directory"])
    records = json.loads((directory / "parts.json").read_text())
    occ = model.occ
    offset = np.asarray(step["origin"]) * 1000
    axes = [i for i in range(3) if i != axis]
    lo, hi = np.asarray(bounds)[:, axes]
    parts = []
    markers = {}
    for record in sorted(records, key=lambda r: r["priority"]):
        name, material = record["name"], record["material"]
        shapes = occ.importShapes(str(directory / f"{record['uid']}.brep"))
        if not shapes:
            raise ValueError(f"STEP part {name!r} contains no usable geometry")
        if np.any(offset):
            occ.translate(shapes, *offset)
        boxes = np.array([occ.getBoundingBox(*s) for s in shapes]).reshape(-1, 2, 3)
        bb = np.stack((boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)))
        record["bounds_m"] = (bb / 1000).tolist()
        if record["marker"]:
            kind, identifier = record["marker"]
            flat = np.flatnonzero(np.ptp(bb, axis=0) < 1e-5)
            markers[name] = dict(
                kind=kind,
                identifier=identifier,
                bounds_m=record["bounds_m"],
                position_m=(bb.mean(axis=0) / 1000).tolist(),
                normal_axis="xyz"[flat[0]] if len(flat) == 1 else None,
            )
            occ.remove(shapes, recursive=True)
            continue
        if len(shapes) != 1 or shapes[0][0] not in (2, 3):
            raise ValueError(f"STEP part {name!r} must be a solid or a single opaque sheet")
        entity = shapes[0]
        if entity[0] == 2 and material not in opaque:
            raise ValueError(f"Open STEP face {name!r} requires an opaque boundary")
        if name in step["sheet_faces"]:
            if entity[0] != 3:
                raise ValueError(f"STEP sheet_faces requires a solid for {name!r}")
            record["sheet_face"] = step["sheet_faces"][name]
            entity = _sheet(occ, entity, record["sheet_face"], bb)
        pieces = [entity]
        if axis is not None:
            pieces = _section(occ, entity, axis, 1000 * step["section"], bounds[0][axis], rectangle)
        record["pieces"] = len(pieces)
        for piece in pieces:
            box = np.array(occ.getBoundingBox(*piece)).reshape(2, 3)[:, axes]
            if np.any(box[0] < lo - 1e-5) or np.any(box[1] > hi + 1e-5):
                raise ValueError(f"STEP part {name!r} is outside the DGTD bounds")
            parts.append((piece, material))
    if not parts:
        raise ValueError("No included STEP parts intersect the requested DGTD region or section")
    manifest = dict(
        parts=records,
        markers=markers,
        section_m=step["section"],
        section_axis=axis,
        origin_m=step["origin"],
        rotate_deg=step["rotate_deg"],
        rotate_about=step.get("rotate_about", "origin"),
        rotate_order=step.get("rotate_order", "xyz"),
        mesh_units="mm",
        source=step["path"],
    )
    return parts, manifest


def measure(model, step, dim, degree, kind, determinants):
    """Record pre-discretisation OCC measures and the final worst element in SI."""
    path = Path(step["directory"]) / "assembly.json"
    assembly = json.loads(path.read_text())
    tags, _ = model.mesh.getElementsByType(kind)
    if determinants is None:
        determinants = model.mesh.getElementQualities(tags, "minDetJac")
    if not np.all(np.isfinite(determinants) & (determinants > 0)):
        raise ValueError("Invalid geometry Jacobian in linear STEP mesh")
    scale = 1e-3**dim
    measures = {}
    for _, tag in model.getPhysicalGroups(dim):
        entities = model.getEntitiesForPhysicalGroup(dim, tag)
        mass = sum(model.occ.getMass(dim, entity) for entity in entities)
        measures[model.getPhysicalName(dim, tag)] = mass * scale
    worst = determinants.argmin()
    assembly.update(
        dimension=dim,
        geometry_order=degree,
        elements=len(tags),
        measure_units=f"m^{dim}",
        cad_measures=measures,
        min_det_jac=float(determinants[worst]) * scale,
        min_det_jac_element=int(tags[worst]),
    )
    path.write_text(json.dumps(assembly))
