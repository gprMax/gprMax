"""Translate Yee spacing and absorber declarations on a private standalone DGTD scene."""

import logging
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.constants import c

from gprMax.user_objects.cmds_multiuse import PMLCFS, SymmetryBoundary
from gprMax.user_objects.cmds_singleuse import PMLFormulation, PMLProps, PMLThickness

from .pml_profiles import Profiles
from .user_objects import DGTDMesh, GmshGeometry, _frequency

logger = logging.getLogger(__name__)


def _physical_thickness(declaration, spacing):
    """Return lengths in metres ordered x0, y0, z0, xmax, ymax, zmax."""
    if declaration.thickness_m is not None:
        return np.array(declaration.thickness_m)

    # Keep mixed inputs such as (True, 2, ...) distinct until validation.
    counts = np.atleast_1d(np.asarray(declaration.thickness, dtype=object))
    if counts.shape not in ((1,), (6,)) or any(
        isinstance(value, bool) or not isinstance(value, Integral) or value < 0
        for value in counts
    ):
        raise ValueError("PMLThickness requires one or six nonnegative integer cell counts")
    return counts.astype(float) * np.tile(spacing, 2)


def _prepare_pml(scene, region, spacing, invariant_axis):
    """Preserve the absorber depths inside the original domain, including disabled faces."""
    declarations = []
    for objects in (scene.single_use_objects, region.children):
        for obj in objects:
            if isinstance(obj, PMLProps):
                if obj.pml_formulation is not None:
                    scene.add(obj.pml_formulation)
                obj = obj.pml_thickness
            if isinstance(obj, PMLThickness):
                declarations.append(obj)
        objects[:] = [o for o in objects if not isinstance(o, (PMLThickness, PMLProps))]
    if len(declarations) > 1:
        raise ValueError("Specify only one PML thickness across the scene and DGTDDomain")

    # Check explicit profiles before meshing. The implicit Yee HORIPML becomes
    # Cartesian UPML, but an explicit formulation or CFS term must be honoured.
    objects = (*scene.grid_objects, *region.children)
    Profiles([o for o in objects if isinstance(o, (PMLFormulation, PMLCFS))])
    declaration = declarations[0] if declarations else PMLThickness(thickness=10)
    widths = _physical_thickness(declaration, spacing)
    symmetry = (o.kwargs.get("face") for o in objects if isinstance(o, SymmetryBoundary))
    widths[declaration.disabled_indices(invariant_axis, symmetry)] = 0

    extent = np.subtract(region.p2, region.p1)
    if np.any(widths[:3] + widths[3:] >= extent):
        raise ValueError(
            "Opposing DGTD PMLs must leave a positive interior. Reduce PMLThickness "
            "or use PMLThickness(thickness=0) for a closed domain."
        )
    scene.add(PMLThickness(thickness_m=widths))
    return widths


def prepare_mesh(scene, region, spacing, invariant_axis, *, preview=False):
    """Apply Yee spacing in metres to a copied scene with a bounded DGTDDomain.

    Explicit DG mesh controls take precedence. A supplied Gmsh mesh keeps its
    original elements. Either way, PML counts still refer to the Yee spacing.
    """
    widths = _prepare_pml(scene, region, spacing, invariant_axis)
    if not preview:
        logger.info("DGTD Cartesian UPML depths inside the domain (m) %s", widths)
    if "mesh" in region._declarations:
        return
    geometry = region.geometry
    if isinstance(geometry, GmshGeometry) and Path(geometry.path).suffix.lower() == ".msh":
        return

    # The normal P2 preset targets five elements per material wavelength.
    # A cap of two Yee spacings corresponds to ten Yee cells per wavelength.
    max_size = 2 * min(step for axis, step in enumerate(spacing) if axis != invariant_axis)
    objects = (*scene.grid_objects, *scene.output_objects, *region.children)
    frequency = _frequency(objects, region.solver.convergence)
    if frequency is None:
        frequency = c / (5 * max_size)
        if not preview:
            logger.warning(
                "No source or analysis band declared. DGTD uses a nominal free-space mesh "
                "frequency of %g Hz from Discretisation. Specify DGTDMesh(max_frequency=...) "
                "to set the design band explicitly.",
                frequency,
            )
    # This inferred mesh frequency can include monitors or depend on Yee
    # spacing. Only an explicit band or the drive should size a terminal.
    region._feed_max_frequency = None
    region.add(DGTDMesh(max_frequency=frequency, max_size=max_size))
