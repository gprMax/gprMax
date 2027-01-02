"""Material ownership for the CST HF frequency-domain tetrahedral mesher.

Boolean operations change a model's bodies. Mesh priorities only resolve the
remaining intersections. Preserve both the final shapes and their mesh order.
"""

from dataclasses import replace

import numpy as np

from .archive import evaluate

# Use OpenCASCADE's linear tolerance in metres, not the mesh spacing.
_TOL = 1e-10


def _priority(project, blocks, solid):
    material = solid.material
    block = blocks.get(material, {})
    hf = {**block.get("all", {}), **block.get("hf", {})}
    kind = hf.get("type", "Normal").casefold()
    if material.casefold() in ("pec", "pmc"):
        kind = material.casefold()
    project.material_types[material] = kind
    # The preview in CST's general mesh dialog describes FIT-TD. A separate
    # order is recorded by the HF tetrahedral mesher in its quasi-model.
    if solid.dimension == 2:
        # Coincident sheets are a separate competition. A lossy/ohmic sheet
        # won over PEC in both input orders in the CST 2024.5 mesh.
        group = 4 if kind in ("lossy metal", "ohmic sheet") else 3
    else:
        group = {"pec": 2, "pmc": 2, "lossy metal": 1}.get(kind, 0)
    conductivity = 0.0
    if project.priority_scheme.casefold() == "electricconductivity":
        # The HF tetrahedral solver sorts bulk conductors by conductivity.
        # Opaque metals use the material table even when their kappas differ.
        if group == 0:
            value = hf.get("sigma", hf.get("kappa", "0"))
            conductivity = evaluate(value, project.parameters)
        tie = tuple(-ord(c) for c in material) + (1,)
    else:
        # DefaultHF breaks equal groups by the fully qualified solid name.
        # The order is lexical ("part2" follows "part10").
        tie = solid.name
    return group, conductivity, tie, solid.name


def candidates(objects):
    """Sweep boxes on the longest axis, including coincident sheets."""
    boxes = [(s, np.asarray(s.lo), np.asarray(s.hi)) for s in objects]
    if len(boxes) < 2:
        return
    axis = np.ptp(np.array([x for _, lo, hi in boxes for x in (lo, hi)]), axis=0).argmax()
    active = []
    for s, lo, hi in sorted(boxes, key=lambda b: b[1][axis]):
        active = [b for b in active if b[2][axis] >= lo[axis] - _TOL]
        for other, a, b in active:
            extent = np.minimum(hi, b) - np.maximum(lo, a)
            dim = min(s.dimension, other.dimension)
            if extent.min() >= -_TOL and np.count_nonzero(extent > _TOL) >= dim:
                yield s, other, extent
        active.append((s, lo, hi))


def _measure(first, second, extent, shape):
    """Compute a true common volume or area, excluding contacts of lower dimension."""
    if first.kind == second.kind == "brick":
        return float(extent.prod())
    from gprMax.cad import occ

    dim = min(first.dimension, second.dimension)
    result = occ.boolean("intersect", shape(first), [shape(second)], simplify=False).Shape()
    if occ.dimension(result) != dim:
        return 0.0
    return float(abs(occ.properties(result, dim)[0]) * 1e-3**dim)


def _wall(project, solid):
    return solid.dimension == 3 and project.material_types.get(solid.material) in ("pec", "pmc", "lossy metal")


def _buried(sheet, wall):
    """Portion of a sheet strictly inside an excluded conductor volume."""
    from gprMax.cad import occ

    common = occ.boolean("intersect", sheet, [wall], simplify=False).Shape()
    if occ.dimension(common) != 2:
        return None
    skin = occ.compound(occ.parts(wall, "Face"))
    covered = occ.boolean("subtract", common, [skin], simplify=False).Shape()
    return covered if occ.dimension(covered) == 2 else None


def resolve(project, blocks, *, for_solver=False):
    """Order solids for conformal fragmentation and report pairwise intersections."""
    if project.priority_scheme.casefold() not in ("defaulthf", "electricconductivity"):
        raise ValueError(f"Unsupported CST mesh priority scheme {project.priority_scheme!r}")
    solids = sorted(
        (part for s in project.solids.values() if s.active for part in s.parts()),
        key=lambda s: _priority(project, blocks, s),
    )
    project.solid_order = [s.name for s in solids]
    project.material_order = list(dict.fromkeys(s.material for s in solids))
    order = {(s.name, s.dimension): i for i, s in enumerate(solids)}
    if for_solver:
        for s in solids:
            kind = project.material_types[s.material]
            props = project.materials.get(s.material, {})
            if (
                s.dimension == 2
                and kind not in ("pec", "pmc", "ohmic sheet", "lossy metal")
                and not ("conductivity" in props or "resistance" in props)
            ):
                raise ValueError(f"Zero-thickness CST sheet {s.name} needs a wall material for DGTD")
    cache = {}

    def shape(s):
        key = s.name, s.dimension
        if key not in cache:
            cache[key] = s.cad().shape()
        return cache[key]

    for a, b, extent in candidates(solids):
        if a.name == b.name:
            continue
        measure = _measure(a, b, extent, shape)
        dimension = min(a.dimension, b.dimension)
        if measure <= _TOL**dimension:
            continue
        if order[a.name, a.dimension] > order[b.name, b.dimension]:
            a, b = b, a
        if _wall(project, a) and b.dimension == 2:
            buried = _buried(shape(b), shape(a))
            if buried is not None:
                from gprMax.cad import occ

                area = occ.properties(buried, 2)[0] * 1e-6
                project.overlaps.append(
                    dict(
                        lower=b.name,
                        higher=a.name,
                        lower_dimension=2,
                        higher_dimension=3,
                        material=a.material,
                        area_m2=area,
                        buried=True,
                    )
                )
                measure -= area
                if measure <= max(_TOL**2, area * 1e-12):
                    continue
        entry = dict(
            lower=a.name, higher=b.name, material=b.material, lower_dimension=a.dimension, higher_dimension=b.dimension
        )
        entry["volume_m3" if dimension == 3 else "area_m2"] = measure
        project.overlaps.append(entry)


def _contains(solid, points):
    """Classify the points in one bounding box with one set of CAD classifiers."""
    lo, hi = np.asarray(solid.lo), np.asarray(solid.hi)
    inside = np.all((points >= lo - _TOL) & (points <= hi + _TOL), axis=1)
    if not inside.any() or solid.kind == "brick":
        return inside
    if solid.kind in ("cylinder", "sphere"):
        delta = points[inside] - solid.centre
        if solid.axis is not None:
            delta[:, solid.axis] = 0.0
        radius = np.linalg.norm(delta, axis=1)
        inside[inside] = (solid.inner_radius - _TOL <= radius) & (radius <= solid.radius + _TOL)
    else:
        inside[inside] = solid.geometry.contains(points[inside])
    return inside


def background_material(project):
    """CST background can have constitutive properties without a shape name."""
    settings = project.settings.get("background", {})
    kind = settings.get("type", "Normal").strip('"').casefold()
    if kind in ("pec", "pmc"):
        return kind.upper()
    defaults = {"epsilon": 1, "mu": 1, "mue": 1, "kappa": 0, "sigma": 0}
    if kind in ("normal", "vacuum") and all(
        key not in settings or evaluate(settings[key].strip('"'), project.parameters) == value
        for key, value in defaults.items()
    ):
        return "Vacuum"
    return "Background"


def _visible(project, sheet, points):
    keep = np.ones(len(points), dtype=bool)
    for pair in project.overlaps:
        if pair.get("buried") and pair["lower"] == sheet.name:
            wall = next(project.solids[pair["higher"]].parts())
            inside = keep & _contains(wall, points)
            if inside.any():
                keep[inside] = wall.cad().contains(points[inside], surface=True)
    return keep


def owners_at(project, points, *, boundaries=None):
    """Assign each point once, starting with the highest priority active region."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected an array of finite xyz points in metres")
    owners = np.full(len(points), None, dtype=object)
    pending = np.arange(len(points))
    for solid in reversed(list(project.ordered_solids())):
        if not len(pending):
            break
        key = (solid.name, solid.dimension)
        if boundaries is not None and key in boundaries:
            # Exact projections onto this solid already have a CAD
            # membership test. Still check every higher-priority solid.
            inside = boundaries[key][pending]
            if not inside.all():
                inside[~inside] = _contains(solid, points[pending[~inside]])
        else:
            inside = _contains(solid, points[pending])
        if not inside.any():
            continue
        if solid.dimension == 2:
            inside[inside] = _visible(project, solid, points[pending[inside]])
        owners[pending[inside]] = solid.name
        pending = pending[~inside]
    return owners


def materials_for(project, owners):
    lookup = {name: solid.material for name, solid in project.solids.items()}
    if None in owners:
        lookup[None] = background_material(project)
    return np.array([lookup[name] for name in owners], dtype=object)


def material_at(project, point):
    point = np.asarray(point, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite xyz point in metres")
    return materials_for(project, owners_at(project, point[None, :]))[0]


def regions(project):
    """Subtract all higher owners at once from each overlapped sheet or volume."""
    from gprMax.cad import CADGeometry, occ

    cutters = {}
    parts = {(s.name, s.dimension): s for s in project.ordered_solids()}
    for pair in project.overlaps:
        a, b = (pair["lower"], pair["lower_dimension"]), (pair["higher"], pair["higher_dimension"])
        if b[1] >= a[1]:
            cutters.setdefault(a, []).append((parts[b], pair.get("buried")))
    result = {}
    for key, solid in parts.items():
        if key in cutters:
            source = solid.cad().shape()
            tools = []
            for other, buried in cutters[key]:
                tool = other.cad().shape()
                tools.append(_buried(source, tool) if buried else tool)
            body = occ.boolean("subtract", source, tools).Shape()
            if occ.dimension(body) != solid.dimension:
                continue
            geometry = CADGeometry.from_shape(body)
            solid = replace(
                solid,
                kind="cad",
                geometry=geometry,
                lo=geometry.bounds[0],
                hi=geometry.bounds[1],
                axis=None,
                radius=0,
                inner_radius=0,
            )
        if solid.name in result:
            # Reassemble surviving pieces under their original name.
            shape = occ.compound([result[solid.name].cad().shape(), solid.cad().shape()])
            geometry = CADGeometry.from_shape(shape)
            solid = replace(solid, geometry=geometry, lo=geometry.bounds[0], hi=geometry.bounds[1])
        result[solid.name] = solid
    return result
