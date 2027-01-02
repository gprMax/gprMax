# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

import logging
from copy import copy
from numbers import Integral
from typing import List, Tuple, Union

import numpy as np

from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.model import Model
from gprMax.subgrids.grid import SubGridBaseGrid
from gprMax.subgrids.mpi_preflight import validate_subgrid_against_mpi
from gprMax.subgrids.shsg_loss import FINE_LOSS, MAIN_LOSS, loss_pair
from gprMax.subgrids.subgrid_hsg import SubGridHSG as SubGridHSGUser
from gprMax.user_inputs import MainGridUserInput
from gprMax.user_objects.user_objects import (
    GeometryUserObject,
    GridUserObject,
    ModelUserObject,
    OutputUserObject,
    UserObject,
)

logger = logging.getLogger(__name__)


def validate_subgrid_id(identifier):
    """Require a stable, nonempty name for one HDF5 path component."""
    if (
        not isinstance(identifier, str)
        or not identifier.strip()
        or identifier in (".", "..")
        or any(char in identifier for char in ("/", "\\", "\x00"))
    ):
        raise ValueError(
            f"Subgrid ID {identifier!r} must be a nonempty string without path separators "
            "or NUL, and cannot be '.' or '..'."
        )


def _check_transfer_options(method, ratio, interpolation, filter):
    if ratio != 1 and (
        isinstance(interpolation, bool)
        or not isinstance(interpolation, Integral)
        or not 1 <= interpolation <= 5
    ):
        raise ValueError(f"{method} interpolation must be a spline degree from 1 to 5.")
    if not isinstance(filter, bool):
        raise ValueError(f"{method} filter must be True or False.")


class SubGridBase(ModelUserObject):
    """Allows UserObjectMulti and UserObjectGeometry to be nested in SubGrid
    type user objects.
    """

    @property
    def is_single_use(self) -> bool:
        return False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.children_grid: List[GridUserObject] = []
        self.children_geometry: List[GeometryUserObject] = []
        self.children_output: List[OutputUserObject] = []
        # A temporary construction reference, released by Scene once children
        # and geometry tags are built. The Model owns the runtime grid.
        self.subgrid: SubGridBaseGrid | None = None

    def add(self, node: UserObject):
        """Adds other user objects. Geometry and multi only."""
        if isinstance(node, GeometryUserObject):
            self.children_geometry.append(node)
        elif isinstance(node, GridUserObject):
            self.children_grid.append(node)
        elif isinstance(node, OutputUserObject):
            self.children_output.append(node)
        else:
            message = f"{str(node)} this Object can not be added to a sub grid"
            logger.error(message)
            raise ValueError(message)

    def set_discretisation(self, sg: SubGridBaseGrid, grid: FDTDGrid):
        sg.dx = grid.dx / sg.ratio
        sg.dy = grid.dy / sg.ratio
        sg.dz = grid.dz / sg.ratio
        sg.dl = np.array([sg.dx, sg.dy, sg.dz])

    def set_main_grid_indices(
        self, sg: SubGridBaseGrid, uip: MainGridUserInput, p1: Tuple[int], p2: Tuple[int]
    ):
        """Sets subgrid indices related to main grid placement."""
        # Location of the IS
        sg.i0, sg.j0, sg.k0 = p1
        sg.i1, sg.j1, sg.k1 = p2

        sg.x1, sg.y1, sg.z1 = uip.round_to_grid(p1)
        sg.x2, sg.y2, sg.z2 = uip.round_to_grid(p2)

    def set_name(self, sg: SubGridBaseGrid):
        sg.name = self.kwargs["id"]

    def set_working_region_cells(self, sg: SubGridBaseGrid):
        """Number of cells in each dimension for the working region."""
        sg.nwx = (sg.i1 - sg.i0) * sg.ratio
        sg.nwy = (sg.j1 - sg.j0) * sg.ratio
        sg.nwz = (sg.k1 - sg.k0) * sg.ratio

    def set_total_cells(self, sg: SubGridBaseGrid):
        """Number of cells in each dimension for the whole region."""
        sg.nx = 2 * sg.n_boundary_cells_x + sg.nwx
        sg.ny = 2 * sg.n_boundary_cells_y + sg.nwy
        sg.nz = 2 * sg.n_boundary_cells_z + sg.nwz

    def set_iterations(self, sg: SubGridBaseGrid, model: Model):
        """Sets number of iterations that will take place in the subgrid."""
        sg.iterations = model.iterations * sg.ratio

    def check_outer_surface(self, uip: MainGridUserInput, grid: FDTDGrid, p1, p2):
        """The Outer Surface, ``is_os_sep`` main grid cells outside the Inner Surface, must lie
        at least one cell inside the main grid on every side: the coupling there reads the main
        grid's fields on both sides of it. Without this check a subgrid near the domain's edge
        failed only once time stepping started, with a segmentation fault, an OverflowError or
        an IndexError."""
        sep = self.kwargs["is_os_sep"]
        if hasattr(grid, "global_size"):
            size = np.asarray(grid.global_size)
        else:
            size = np.array([grid.nx, grid.ny, grid.nz])
        lower = uip.discretise_static_point(p1) - sep
        upper = uip.discretise_static_point(p2) + sep
        axes = [a for a, lo, hi, n in zip("xyz", lower, upper, size) if lo < 1 or hi > n - 1]
        if axes:
            raise ValueError(
                f"{self.__str__()} the Outer Surface ({sep} main grid cells outside the subgrid) "
                "must lie at least one cell inside the domain; "
                f"it does not along {', '.join(axes)} "
                f"(Outer Surface from cell {list(map(int, lower))} to {list(map(int, upper))}, "
                f"domain {list(map(int, size))} cells). Move the subgrid further in or make the "
                "domain larger."
            )

    def setup(self, sg: SubGridBaseGrid, model: Model):
        """Set up a subgrid and validate its placement before registering it."""
        validate_subgrid_id(self.kwargs["id"])
        if any(existing.name == self.kwargs["id"] for existing in model.subgrids):
            raise ValueError(f"Duplicate subgrid ID {self.kwargs['id']!r} in model")
        p1 = self.kwargs["p1"]
        p2 = self.kwargs["p2"]

        uip = self._create_uip(model.G)
        # Pre-flight: on a domain-decomposed grid, validate the subgrid's
        # coupling region against the rank boundaries using *global*
        # indices, before rank-local clipping and before any allocation.
        if getattr(model.G, "is_distributed", False) is True:
            import gprMax.config as config

            validate_subgrid_against_mpi(
                name=self.kwargs["id"],
                i0=uip.discretise_static_point(p1),
                i1=uip.discretise_static_point(p2),
                is_os_sep=self.kwargs["is_os_sep"],
                interpolation=self.kwargs["interpolation"],
                dispersive_averaging=config.get_model_config().dispersive_averaging,
                global_size=model.G.global_size,
                mpi_tasks=model.G.mpi_tasks,
            )
        _, p1, p2 = uip.check_box_points(p1, p2, self.__str__())
        self.check_outer_surface(uip, model.G, self.kwargs["p1"], self.kwargs["p2"])

        self.set_discretisation(sg, model.G)

        # Set temporal discretisation including any inherited time step
        # stability factor from the main grid
        sg.calculate_dt()
        if model.dt_mod:
            sg.dt = sg.dt * model.dt_mod

        # Set the indices related to the subgrids main grid placement
        self.set_main_grid_indices(sg, uip, p1, p2)

        self.set_working_region_cells(sg)
        self.set_total_cells(sg)
        self.set_iterations(sg, model)
        self.set_name(sg)

        # Copy a reference for the main grid to the sub grid
        sg.parent_grid = model.G

        # The default source stop is inclusive. For N main samples we save
        # N*r fine samples, including r-1 after the last coincident E sample.
        # Use the same sample*dt arithmetic as the source gates. Independently
        # rounded clocks can otherwise drop even the coincident sample.
        sg.timewindow = model.G.timewindow
        if sg.ratio > 1:
            sg.timewindow = max(sg.timewindow, (sg.iterations - 1) * sg.dt)

        # Copy over built in materials
        sg.materials = [copy(m) for m in model.G.materials if m.type == "builtin"]

        # Don't mix and match different subgrid types
        for sg_made in model.subgrids:
            if type(sg) != type(sg_made):
                message = f"{self.__str__()} please only use one type of subgrid"
                logger.error(message)
                raise ValueError(message)

        # Check against previously accepted grids before publishing this one.
        # Scene releases the temporary reference after building the children.
        sg.check_placement(model)
        self.subgrid = sg
        model.subgrids.append(sg)


class SubGridHSG(SubGridBase):
    """Huygens Surface subgridding (HSG) user object.

    Args:
        p1 (tuple of three floats): Position (x, y, z) of the lower left corner of
            the Inner Surface in the main grid, in metres. Required.
        p2 (tuple of three floats): Position (x, y, z) of the upper right corner of
            the Inner Surface in the main grid, in metres. Required.
        ratio (int): Ratio of the main grid spatial step to the sub-grid spatial
            step. Must be an odd integer. Defaults to 3. ``ratio=1`` selects an
            equal-resolution embedded region: field values are transferred
            directly, without temporal or spatial interpolation, filtering, or a
            subgrid-boundary PML. It inherits the precision of the main CPU or
            CUDA grid.
        id (str): Required nonempty string identifier, unique within the Scene.
            Path separators, NUL, '.' and '..' are not allowed.
        is_os_sep (int): Number of main grid cells between the Inner Surface and
            the Outer Surface. Defaults to 3. The Outer Surface must lie at least
            one main grid cell inside the domain on every side.
        pml_separation (int): Retained for API compatibility, but the HSG
            formulation fixes the number of sub-grid cells between the Outer
            Surface and the PML at ``ratio // 2 + 2``. Any supplied value is
            therefore ignored. Using a different value is experimental and
            requires changing the formulation.
        subgrid_pml_thickness (int): Thickness of the PML on each of the 6 sides
            of the sub-grid. Defaults to 6. Ignored when ``ratio=1``.
        interpolation (int): Degree of the interpolation scheme used for spatial
            interpolation of the fields at the Inner Surface on CPU and CUDA.
            FITPACK spline degrees 1–5 are supported when each coarse precursor
            axis has more samples than the degree. Defaults to linear (1), the
            standard HSG choice. Higher degrees are experimental; matching the CPU
            does not guarantee stability. Ignored when ``ratio=1``, where transfer
            is direct.
        filter (bool): Turn on the 3-pole filter. Increases numerical stability.
            Defaults to True. Ignored when ``ratio=1``.
    """

    @property
    def order(self):
        return 18

    @property
    def hash(self):
        return "#subgrid_hsg"

    def __init__(
        self,
        p1=None,
        p2=None,
        ratio=3,
        id="",
        is_os_sep=3,
        pml_separation=4,
        subgrid_pml_thickness=6,
        interpolation=1,
        filter=True,
    ):
        if isinstance(is_os_sep, bool) or not isinstance(is_os_sep, Integral) or is_os_sep < 1:
            raise ValueError("HSG requires a positive integer is_os_sep in main-grid cells.")
        if ratio != 1:
            _check_transfer_options("HSG", ratio, interpolation, filter)
        if ratio != 1 and (
            isinstance(subgrid_pml_thickness, bool)
            or not isinstance(subgrid_pml_thickness, Integral)
            or subgrid_pml_thickness < 0
        ):
            raise ValueError("HSG subgrid_pml_thickness must be a non-negative integer.")
        # The HSG formulation fixes this separation. Keep the public argument
        # for API compatibility, but deliberately do not use a supplied value.
        pml_separation = ratio // 2 + 2

        # A unity ratio is a distinct equal-resolution coupling mode. Normalise
        # the inactive refinement/stabilisation controls here so introspection
        # of the user object agrees with the grid that will be built.
        if ratio == 1:
            subgrid_pml_thickness = 0
            interpolation = 0
            filter = False

        # Copy over the optional parameters
        kwargs = {}
        kwargs["p1"] = p1
        kwargs["p2"] = p2
        kwargs["ratio"] = ratio
        kwargs["id"] = id
        kwargs["is_os_sep"] = int(is_os_sep)
        kwargs["pml_separation"] = pml_separation
        kwargs["subgrid_pml_thickness"] = subgrid_pml_thickness
        kwargs["interpolation"] = interpolation
        kwargs["filter"] = filter

        super().__init__(**kwargs)

    def build(self, model: Model) -> SubGridHSGUser:
        import gprMax.config as config

        if config.sim_config.general["solver"] == "cuda":
            # Imported here so the CPU path never pulls in PyCUDA
            from gprMax.subgrids.cuda_subgrid_hsg import CUDASubGridHSG

            sg = CUDASubGridHSG(**self.kwargs)
        else:
            sg = SubGridHSGUser(**self.kwargs)
        self.setup(sg, model)
        return sg


class SubGridSHSG(SubGridBase):
    """Switched Huygens subgrid (3D CPU or CUDA).

    Args:
        p1 (tuple): Lower corner of the inner surface in main-grid metres.
        p2 (tuple): Upper corner of the inner surface in main-grid metres.
        ratio (int): Odd refinement ratio, or 1 for direct transfer.
        id (str): Required unique subgrid name.
        is_os_sep (int): Separation in main-grid cells (at least three).
        interpolation (int): Spatial spline degree 1–5, as for HSG. Defaults to 1.
        filter (bool): Apply the incoming three-point filter (default True).
            Both interpolation and filtering are disabled for direct 1:1 transfer.
        main_loss (tuple): Dimensionless (electric, magnetic) numerical losses
            in the main inner box. Default (0, 0.0375).
        fine_loss (tuple): Corresponding losses outside the fine outer surface.
            Default (0.1, 0.1). Each factor must be finite and non-negative.
    """

    @property
    def order(self):
        return 18

    @property
    def hash(self):
        return "#subgrid_shsg"

    def __init__(
        self, p1=None, p2=None, ratio=3, id="", is_os_sep=3, interpolation=1, filter=True,
        *, main_loss=MAIN_LOSS, fine_loss=FINE_LOSS,
    ):
        if not isinstance(is_os_sep, Integral) or is_os_sep < 3:
            raise ValueError("SHSG requires an integer is_os_sep of at least 3 main-grid cells.")
        _check_transfer_options("SHSG", ratio, interpolation, filter)
        # No auxiliary PML. One fine cell outside the outer surface carries
        # the staggered magnetic correction. The main-domain PML is unchanged.
        super().__init__(
            p1=p1,
            p2=p2,
            ratio=ratio,
            id=id,
            is_os_sep=int(is_os_sep),
            pml_separation=1,
            subgrid_pml_thickness=0,
            interpolation=0 if ratio == 1 else int(interpolation),
            filter=ratio != 1 and filter,
            main_loss=loss_pair("main_loss", main_loss),
            fine_loss=loss_pair("fine_loss", fine_loss),
        )

    def build(self, model: Model):
        from gprMax import config
        from .subgrid_shsg import SubGridSHSG as SHSGGrid

        solver = config.sim_config.general["solver"]
        if solver not in ("cpu", "cuda") or model.G.is_distributed:
            raise ValueError("SubGridSHSG requires CPU or CUDA without domain decomposition.")
        if solver == "cuda":
            from .cuda_subgrid_hsg import CUDASubGridSHSG as SHSGGrid
        sg = SHSGGrid(**self.kwargs)
        self.setup(sg, model)
        return sg
