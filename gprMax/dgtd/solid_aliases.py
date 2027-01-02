"""Resolve perfect conductors before partitioning native DGTD solids."""

from math import inf

from gprMax.material_database import load_material_spec
from gprMax.user_objects.cmds_multiuse import Material, MaterialFromDatabase


def resolve_solid_walls(solids, objects):
    """Map scalar infinite conductivities to wall labels on private CAD records.

    The mesher removes PEC and PMC volumes before assigning element sizes.
    The original material ID must remain available on the Yee host and when
    the same input objects are used in other scenes.
    """
    used = {p["material_id"] for _, p in solids if "material_id" in p}
    used.update(name for _, p in solids for name in p.get("material_ids", ()))
    used.update(p["mixing_model_id"] for kind, p in solids if kind == "FractalBox")
    walls = {"pec": "pec", "pmc": "pmc"}
    for obj in objects:
        if not isinstance(obj, (Material, MaterialFromDatabase)):
            continue
        params = obj.kwargs
        name = params.get("id") or params.get("material")
        if name not in used:
            continue
        if isinstance(obj, MaterialFromDatabase):
            spec = load_material_spec(params["database"], params["material"])
            se, sm = spec.electric_conductivity, spec.magnetic_conductivity
        else:
            try:
                se, sm = float(params["se"]), float(params["sm"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"DGTD material {name!r} requires numeric se and sm") from exc
        if se == inf and sm == inf:
            raise ValueError(
                f"DGTD material {name!r} has both se=inf and sm=inf. Choose a PEC or PMC boundary."
            )
        if se == inf or sm == inf:
            walls[name] = "pec" if se == inf else "pmc"

    resolved = []
    for kind, params in solids:
        if kind == "FractalBox" and params["mixing_model_id"] in walls:
            raise ValueError("DGTD FractalBox requires bulk media. Use a solid for a perfect wall.")
        for name in params.get("material_ids", ()):
            if name in walls:
                raise ValueError(
                    f"DGTD {kind} material_ids includes perfect conductor {name!r}. "
                    "Use three finite bulk materials or one scalar material_id for a wall."
                )
        name = params.get("material_id")
        if name in walls:
            params = dict(params, material_id=walls[name])
        resolved.append((kind, params))
    return resolved
