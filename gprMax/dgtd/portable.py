"""Resolve the cell-based declarations of a shared scene for a DGTD solve."""

import logging
from copy import copy
from dataclasses import replace

import numpy as np

from gprMax.convergence import Convergence
from gprMax.user_objects import cmds_singleuse as single
from gprMax.user_objects.cmds_geometry.cad import PlacedCAD
from gprMax.utilities.utilities import round_int

from . import _default_courant
from .user_objects import (
    DGTDMesh,
    DGTDMeshRefinement,
    DGTDSolver,
    resolve_dg_mode,
)

logger = logging.getLogger(__name__)

_POLICIES = {
    DGTDMeshRefinement: "mesh_refinement",
    Convergence: "convergence",
}


def _apply_settings(region, settings):
    """Combine scene and domain controls without an order-dependent override."""
    policies = {}
    for obj in settings:
        if isinstance(obj, (DGTDMesh, DGTDSolver)):
            region.add(obj)
        else:
            field = _POLICIES[type(obj)]
            if field in policies:
                raise ValueError(f"Duplicate {type(obj).__name__} on the scene")
            policies[field] = obj
    if policies:
        for field in policies:
            if getattr(region.solver, field):
                raise ValueError(f"Duplicate DGTDSolver {field} on the scene and solver")
        region.solver = replace(region.solver, **policies)


def _check_dimensions(region, spacing, mode):
    if region.p2 is None:
        raise ValueError(
            "Discretisation requires an explicit DGTDDomain size. "
            "For a mesh with its own bounds, omit Discretisation and use native DGTD units."
        )
    plane = resolve_dg_mode(mode, (region.p1, region.p2))
    axis = None if plane is None else plane.invariant_axis
    for i, span in enumerate(np.subtract(region.p2, region.p1)):
        if i != axis and round_int(span / spacing[i]) <= 1:
            raise ValueError(
                "Discretisation requires at least two cells per active axis. "
                "For a 2D model use inf on the invariant axis in both domains."
            )
    return axis


def _place_cad(scene, region, placements):
    """Keep exact BReps when a shared scene is run with DGTD."""
    from gprMax.cad_materials import assembly_materials

    # A named assembly has a separate mesh manifest. When ordinary primitives
    # are interleaved, retain their paint order in one native solid list.
    if len(placements) == len(scene.geometry_objects) and all(obj.named for obj in placements):
        region.additional_assemblies = region.additional_assemblies.copy()
        for obj in placements:
            region.add(obj.assembly)
        scene.geometry_objects = []
        return

    scene.grid_objects.extend(assembly_materials(
        (obj.assembly for obj in placements), (*scene.grid_objects, *region.children)
    ))
    solids = []
    for obj in scene.geometry_objects:
        if isinstance(obj, PlacedCAD):
            for _, body in obj.assembly.ordered_parts():
                solids.extend(body.parts())
        else:
            solids.append(obj)
    scene.geometry_objects = solids


def prepare_scene(scene, *, preview=False):
    """Resolve optional common controls without changing reusable declarations.

    Keep source and monitor identity through study binding. Only the lists
    and region settings used to build this shot need private copies.
    """
    if any(isinstance(obj, single.Domain) for obj in scene.single_use_objects):
        raise ValueError("Choose either Domain or DGTDDomain for a standalone scene")
    controls = {}
    for obj in scene.single_use_objects:
        if isinstance(obj, (single.Discretisation, single.TimeStepStabilityFactor)):
            if type(obj) in controls:
                raise ValueError(f"Duplicate standalone DGTD {type(obj).__name__}")
            controls[type(obj)] = obj
    yee_only = (single.DispersiveAveraging, single.MagneticAveraging)
    placements = [obj for obj in scene.geometry_objects if isinstance(obj, PlacedCAD)]
    if not placements and not controls and not scene.domain_settings and not any(
        isinstance(o, yee_only) for o in scene.single_use_objects
    ):
        return scene, getattr(scene, "_dgtd_reference_spacing", None)

    prepared = copy(scene)
    prepared.single_use_objects = [
        o for o in scene.single_use_objects if type(o) not in controls and not isinstance(o, yee_only)
    ]
    prepared.grid_objects = scene.grid_objects.copy()
    prepared.output_objects = scene.output_objects.copy()
    region = prepared.dgtd_domain = copy(scene.dgtd_domain)
    region.children = region.children.copy()
    region._declarations = region._declarations.copy()
    if placements:
        _place_cad(prepared, region, placements)
    _apply_settings(region, scene.domain_settings)
    prepared.domain_settings = []

    factor = controls.get(single.TimeStepStabilityFactor)
    if factor is not None:
        factor.validate()
        if region.solver.courant is not None:
            raise ValueError("Choose either TimeStepStabilityFactor or an explicit DGTDSolver courant")
        default = _default_courant(region._time_integrator())
        region.solver = replace(region.solver, courant=default * factor.stability_factor)

    spacing = None
    if single.Discretisation in controls:
        from .portable_mesh import prepare_mesh

        spacing = controls[single.Discretisation].validated_spacing()
        objects = (*prepared.single_use_objects, *region.children)
        mode = next((o.requested_mode for o in objects if isinstance(o, single.DomainMode)), None)
        axis = _check_dimensions(region, spacing, mode)
        prepare_mesh(prepared, region, spacing, axis, preview=preview)
        if not preview:
            logger.info(
                "DGTD using reference Yee spacing %s m for dipole strengths and PML counts. "
                "Geometry, scan positions and time steps follow the DG mesh.",
                spacing,
            )
    return prepared, spacing
