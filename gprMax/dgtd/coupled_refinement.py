"""Advance all DGTD pilot meshes on one isolated copy of the Yee host per pass."""

import logging
from copy import copy, deepcopy
from dataclasses import replace
from functools import partial

import numpy as np

from gprMax.grid.coordinates import domain_origin, world_position

from gprMax import config

from . import refinement
from .hp_cache import evolve_pilot
from .hp_mesh import Proposal
from .hp_selection import needs_pilot
from .patches import owners, region_context
from .refinement2d import Pilot2D

logger = logging.getLogger(__name__)


def pilot_template(scene, study):
    """Save unbound sources and loads from every region, omitting production outputs."""
    template = copy(scene)
    template.output_objects = []
    regions = []
    for region in scene.resolve_dgtd_regions():
        patch = copy(region)
        patch.children = refinement.pilot_objects(
            region.children, fit_ports=needs_pilot(region.solver)
        )
        regions.append(patch)
    template.dgtd_region, *template.additional_dgtd_regions = regions
    # Copy together to preserve a study's references to the original excitations.
    return deepcopy((template, study))


def _candidate(grid, owner, targets, pilot=None):
    with region_context(grid, owner):
        original = grid.dgtd
        try:
            if isinstance(pilot, Proposal):
                grid.dgtd = pilot.spec
            return type(grid.dgtd_geometry)(grid, targets=targets, pilot=pilot)
        finally:
            grid.dgtd = original


def refine_regions(grid, template):
    """Select independent meshes while retaining every sibling's scattered and driven fields."""
    scene, _ = template
    patches = owners(grid)
    plans = {}
    for owner, region in zip(patches, scene.dgtd_regions, strict=True):
        sizing = owner.dgtd.mesh_sizing
        frequency = sizing.max_frequency if sizing else None
        # Reuse the physical feed verbatim. The pilot can replace the mesh
        # frequency (which includes monitors) and omit output objects.
        region._pilot_columns = owner.dgtd.terminal_columns, owner.dgtd.feed_frequency
        if not needs_pilot(region.solver):
            # The original frequency may have come from a now omitted output.
            if frequency is not None and region.mesh.max_frequency is None:
                region.mesh = replace(region.mesh, max_frequency=frequency)
            continue
        policy, region.mesh, region.solver = refinement.pilot_settings(region, frequency)
        # A coupled pilot rebuilds the CAD. Preserve the cross section of
        # linear axial feeds when the pilot uses a coarser mesh preset.
        solids = (owner.dgtd.solid_cad or {}).get("solids", ())
        if any("axial_feed_sides" in params for _, params in solids):
            region.mesh = replace(region.mesh, curvature_points=sizing.curvature_points)
        if owner.dgtd.mode is not None:
            # A lower-degree planar pilot may lack a calibrated matching profile.
            region.interface_matching = "none"
        with region_context(grid, owner):
            plans[region.id] = refinement.Refinement(
                policy, owner.dgtd, owner.dgtd_geometry, partial(_candidate, grid, owner),
                host=copy(grid) if policy.hp_refinement else None,
            )
    repeat = any(plan.policy.max_passes > 1 for plan in plans.values())

    def simulate(active):
        targets = {key: plan.targets for key, plan in plans.items()}
        return _simulate(deepcopy(template) if repeat else template, active, targets)

    selected = refinement.refine_together(plans, simulate)
    for owner in patches:
        if owner.dgtd_region.id in selected:
            owner.dgtd_geometry = selected[owner.dgtd_region.id]
            owner.dgtd = owner.dgtd_geometry.op.spec


def _simulate(template, active, targets):
    """Build fresh material, PML and source histories without disturbing production."""
    from gprMax.model import Model

    scene, study = template
    for child in scene.subgrid_objects:
        child.children_output.clear()
    sim = config.sim_config
    original = config.get_model_config()
    source, original_study = sim.get_scene(), sim.study
    try:
        sim.set_model_config(config.ModelConfig(original.model_num))
        sim.set_scene(scene)
        sim.study = study
        model = Model()
        scene.create_internal_objects(model)
        model.G.dgtd_pilot_targets = targets
        model.build()
        return _advance(model, scene, active)
    finally:
        sim.study = original_study
        sim.set_scene(source)
        sim.set_model_config(original)


def _advance(model, scene, active):
    """Sample each region for its own duration and evolve the host through the longest."""
    from gprMax.solvers import create_solver

    grid = model.G
    objects = [
        *scene.grid_objects,
        *(obj for region in grid.dgtd_regions for obj in region.children),
    ]
    bounds = np.array([domain_origin(grid), world_position(grid, grid.size)])
    pilots = {}
    for owner in owners(grid):
        key = owner.dgtd_region.id
        if key not in active:
            continue
        policy = active[key].policy
        op = owner.dgtd_geometry.op
        steps = refinement.pilot_steps(
            policy, objects, bounds, grid.dt, grid.iterations, op=op, medium=grid
        )
        if owner.dgtd.mode is None:
            pilot = refinement.Pilot(policy, op, steps, grid.dt, objects=objects)
        else:
            pilot = Pilot2D(op, policy, steps=steps, dt=grid.dt, objects=objects)
        owner.dgtd_pilot = pilots[key] = pilot

    duration = max(pilot.steps for pilot in pilots.values())

    def advance():
        create_solver(model).solve(range(duration))

    if len(grid.dgtd_regions) == 1:
        evolve_pilot(
            grid.dgtd_pilot,
            grid,
            [*scene.single_use_objects, *objects],
            duration,
            advance,
            host=True,
        )
    else:
        # A single-region cache key omits the other meshes and their excitations.
        for pilot in pilots.values():
            if pilot.hp is not None and pilot.hp.pilot_cache is not None:
                reason = "shared pilot includes multiple DGTD regions"
                logger.warning("Skipping DGTD hp pilot cache (%s)", reason)
                pilot.cache_report = {"pilot_cache_hit": False, "pilot_cache_bypass": reason}
        advance()
    return pilots
