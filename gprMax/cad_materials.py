"""Resolve optional CAD assignment table seeds at the solver boundary."""


def material_objects(assembly, existing):
    """Build scalar definitions only for materials absent from the scene."""
    from gprMax.user_objects.cmds_multiuse import Material

    skip = {"free_space", "pec", "pmc", *existing}
    definitions = {}
    for m in assembly._definitions:
        if m.name in skip:
            continue
        if None in (m.er, m.se, m.mr, m.sm):
            raise ValueError(f"Supply a material definition or complete STEP CSV fields for {m.name!r}")
        if definitions.setdefault(m.name, m) != m:
            raise ValueError(f"Conflicting STEP material definitions for {m.name!r}")
    return [Material(id=m.name, er=m.er, se=m.se, mr=m.mr, sm=m.sm) for m in definitions.values()]


def assembly_materials(assemblies, objects, existing=()):
    """Let explicit model materials override any definitions in assignment tables."""
    declared = set(existing)
    declared.update(
        obj.kwargs.get("id") or obj.kwargs.get("material")
        for obj in objects
        if type(obj).__name__ in ("Material", "MaterialFromDatabase", "SurfaceImpedance")
    )
    seeds = {}
    for assembly in assemblies:
        for seed in material_objects(assembly, declared):
            name = seed.kwargs["id"]
            if seeds.setdefault(name, seed).kwargs != seed.kwargs:
                raise ValueError(f"Conflicting CAD material definitions for {name!r}")
    return list(seeds.values())
