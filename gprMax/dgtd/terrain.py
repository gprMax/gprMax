"""Translate seeded GPR soil declarations into fitted DGTD volumes and local material bins."""

from copy import deepcopy

import numpy as np

from gprMax.materials import create_grass, create_water
from gprMax.user_objects.cmds_geometry.cmds_geometry import fractal_seed


def prepare_materials(spec, medium, children, inherited=()):
    """Build one DG-local material table and share identical bin sets across volumes."""
    from .user_objects import mixing_types

    types = mixing_types()
    if not any(isinstance(obj, types) for obj in children) and not any(
        name == "FractalBox" for name, _ in (spec.solid_cad or {}).get("solids", ())
    ):
        return
    medium.mixingmodels = deepcopy(list(inherited))
    for obj in children:
        if isinstance(obj, types):
            obj.build(medium)
    models = {obj.ID: obj for obj in medium.mixingmodels}
    names = {m.ID for m in medium.materials}
    cached = {}
    for kind, params in (spec.solid_cad or {}).get("solids", ()):
        if kind == "Grass":
            if "grass" not in names:
                create_grass(medium)
                names.add("grass")
        if kind == "Water":
            if "water" not in names:
                create_water(medium)
                names.add("water")
        if kind != "FractalBox":
            continue
        name, count = params["mixing_model_id"], params["n_materials"]
        label = params["material_id"]
        if label in names or (name in models and name in names):
            raise ValueError(f"Ambiguous material or mixing model on FractalBox {params['id']!r}")
        if name in models:
            if count < 2:
                raise ValueError("A DGTD mixing model requires at least two material bins")
            if (name, count) not in cached:
                model = models[name]
                start = len(medium.materials)
                model.calculate_properties(count, medium)
                # Peplinski and CRIM can generate identical rounded labels for
                # distinct dispersive laws. A mesh group must be unambiguous.
                for m in medium.materials[start:]:
                    if m.ID in names:
                        m.ID = f"{m.ID}_dg{m.numID}"
                    names.add(m.ID)
                bins = [medium.materials[i] for i in model.matID]
                if any(m.is_pec or m.is_pmc for m in bins):
                    raise ValueError("FractalBox bins must be bulk media")
                cached[name, count] = [m.ID for m in bins]
            params["bins"] = cached[name, count]
        elif count == 1 and name in names and name not in ("pec", "pmc"):
            params["bins"] = [name]
        else:
            raise ValueError(f"Unknown or incompatible DGTD FractalBox material {name!r}")


def _seed(params):
    if params.get("seed") is None:
        return int(np.random.SeedSequence().entropy)
    seed = int(fractal_seed(params["seed"], "DGTD terrain"))
    if seed < 0:
        raise ValueError("Use a nonnegative seed for DGTD terrain")
    return seed


def _spectrum(params, ndim):
    w = np.asarray(params.get("weighting", np.ones(ndim)), float)
    if w.shape != (ndim,) or not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError(f"DGTD terrain requires {ndim} finite positive weights")
    params["weighting"] = w.tolist()
    if not np.isfinite(params["frac_dim"]) or params["frac_dim"] < 0:
        raise ValueError("Invalid DGTD terrain fractal dimension")
    params["seed"] = _seed(params)


def _face(volume, surface, invariant):
    lower, upper = np.asarray([volume["p1"], volume["p2"]], float)
    a, b = np.asarray([surface["p1"], surface["p2"]], float)
    if invariant is not None:
        a[invariant], b[invariant] = lower[invariant], upper[invariant]
    normal = np.flatnonzero(a == b)
    if len(normal) != 1 or normal[0] == invariant:
        raise ValueError("A terrain modifier needs one flat external face")
    axis = int(normal[0])
    active = np.arange(3) != axis
    if (
        not np.array_equal(a[active], lower[active])
        or not np.array_equal(b[active], upper[active])
        or a[axis] not in (lower[axis], upper[axis])
    ):
        raise ValueError("A DGTD terrain modifier must cover one complete FractalBox face")
    return axis, int(a[axis] == upper[axis])


def prepare_shapes(solids, plane, intervals):
    """Resolve modifiers by box ID and retain the ordering of physical solids."""
    invariant = None if plane is None else plane.invariant_axis
    boxes, modifiers = {}, {}
    for kind, p in solids:
        if kind.startswith("Add"):
            items = modifiers.setdefault(p["fractal_box_id"], {})
            if kind in items:
                raise ValueError(f"Duplicate {kind} on DGTD FractalBox")
            items[kind] = p
        elif kind == "FractalBox":
            if p["id"] in boxes:
                raise ValueError("Duplicate DGTD FractalBox ID")
            boxes[p["id"]] = p
    if modifiers.keys() - boxes.keys():
        raise ValueError("Terrain modifier refers to an unknown FractalBox")
    result = []
    for kind, p in solids:
        if kind.startswith("Add"):
            continue
        if kind != "FractalBox":
            result.append((kind, p))
            continue
        volume = dict(p, material_id=f"__dg_terrain_{p['id']}", intervals=intervals)
        lo, hi = np.asarray([p["p1"], p["p2"]], float)
        active = np.arange(3) != invariant if invariant is not None else np.ones(3, bool)
        if (
            lo.shape != (3,)
            or np.any(lo[active] >= hi[active])
            or not np.isfinite([lo[active], hi[active]]).all()
            or (invariant is not None and not np.isposinf(hi[invariant]))
        ):
            raise ValueError(
                "FractalBox needs ordered bounds and an infinite invariant extent in 2D"
            )
        if type(p["n_materials"]) is not int or p["n_materials"] < 1:
            raise ValueError("FractalBox needs a positive integer n_materials")
        _spectrum(volume, 3)
        items = modifiers.get(p["id"], {})
        face = None
        for item in items.values():
            side = _face(p, item, invariant)
            if face is not None and side != face:
                raise ValueError("DGTD supports one modified face per FractalBox")
            face = side
        if face is None:
            result.append((kind, volume))
            continue
        axis, high = face
        volume.update(axis=axis, high=high)
        if "AddSurfaceRoughness" in items:
            rough = items["AddSurfaceRoughness"].copy()
            _spectrum(rough, 2)
            low, top = rough["limits"]
            if (
                not np.isfinite([low, top]).all()
                or not low < top
                or (low <= lo[axis] if high else top >= hi[axis])
            ):
                raise ValueError("Roughness limits must leave positive soil thickness")
            volume.update(rough=rough, limits=rough["limits"])
        if "AddSurfaceWater" in items:
            depth = items["AddSurfaceWater"]["depth"]
            if "rough" not in volume or not low <= depth <= top:
                raise ValueError("Water level must lie within the surface roughness limits")
            a, b = lo.copy(), hi.copy()
            (b if high else a)[axis] = depth
            # Insert first. The fitted soil then displaces water up to the local relief.
            result.append(("Water", dict(p1=a.tolist(), p2=b.tolist(), material_id="water")))
        result.append((kind, volume))
        if "AddGrass" in items:
            grass = items["AddGrass"].copy()
            _spectrum(grass, 2)
            a, b = grass["limits"]
            if not high or not np.isfinite([a, b]).all() or a > b:
                raise ValueError(
                    "Grass requires a positive face and ordered absolute tip coordinates"
                )
            if type(grass["n_blades"]) is not int or grass["n_blades"] < 1:
                raise ValueError("Grass requires a positive integer n_blades")
            result.append(
                (
                    "Grass",
                    dict(
                        grass,
                        axis=axis,
                        p1=lo.tolist(),
                        p2=hi.tolist(),
                        intervals=intervals,
                        material_id="grass",
                        rough=volume.get("rough"),
                    ),
                )
            )
    return result
