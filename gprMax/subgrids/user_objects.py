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
from typing import List, Tuple, Union

import numpy as np

from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.model import Model
from gprMax.subgrids.grid import SubGridBaseGrid
from gprMax.subgrids.mpi_preflight import validate_subgrid_against_mpi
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
            logger.exception(f"{str(node)} this Object can not be added to a sub grid")
            raise ValueError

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
        """ "Common setup to both all subgrid types."""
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

        """
        try:
            uip.check_box_points([sg.i0, sg.j0, sg.k0],
                                 [sg.i1, sg.j1, sg.k1], cmd_str)
        except CmdInputError:
            es_f = 'The subgrid should extend at least {} cells'
            es = es_f.format(sg.is_os_sep * 2)
            logger.exception(cmd_str, es)
            raise ValueError
        """

        self.set_working_region_cells(sg)
        self.set_total_cells(sg)
        self.set_iterations(sg, model)
        self.set_name(sg)

        # Copy a reference for the main grid to the sub grid
        sg.parent_grid = model.G

        # Inherit the time window from the main grid. Without this, sg.timewindow
        # stays at the FDTDGrid default of 0.0, so any source built in the subgrid
        # without an explicit start/stop (stop defaults to grid.timewindow) would
        # only be active for iteration 0.
        sg.timewindow = model.G.timewindow

        # Copy a subgrid reference to self so that children.build(grid, uip)
        # can access the correct grid. Scene releases this reference even if
        # construction fails; retaining it would also retain sg.parent_grid.
        self.subgrid = sg

        # Copy over built in materials
        sg.materials = [copy(m) for m in model.G.materials if m.type == "builtin"]

        # Don't mix and match different subgrid types
        for sg_made in model.subgrids:
            if type(sg) != type(sg_made):
                logger.exception(f"{self.__str__()} please only use one type of subgrid")
                raise ValueError

        # Reference the subgrid under the main grid to which it belongs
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
        dgtd (DGTDRegionSpec): Optional Gmsh DGTD subgrid inside the working region.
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
        dgtd=None,
    ):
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
        kwargs["is_os_sep"] = is_os_sep
        kwargs["pml_separation"] = pml_separation
        kwargs["subgrid_pml_thickness"] = subgrid_pml_thickness
        kwargs["interpolation"] = interpolation
        kwargs["filter"] = filter

        super().__init__(**kwargs)
        self.dgtd_region = None
        self.dgtd = None
        if dgtd is not None:
            from gprMax.dgtd import DGTDRegionSpec
            from gprMax.dgtd.user_objects import SubGridDGTD

            if isinstance(dgtd, SubGridDGTD):
                self.add(dgtd)
            elif isinstance(dgtd, DGTDRegionSpec):
                self.dgtd = dgtd
            else:
                raise TypeError("dgtd must be a SubGridDGTD or DGTDRegionSpec")

    def add(self, node):
        from gprMax.dgtd.user_objects import SubGridDGTD

        if isinstance(node, SubGridDGTD):
            if self.dgtd is not None or self.dgtd_region is not None:
                raise ValueError("A Huygens grid supports one DGTD subgrid")
            self.dgtd_region = node
        else:
            super().add(node)

    def build(self, model: Model) -> SubGridHSGUser:
        import gprMax.config as config

        if config.sim_config.general["solver"] == "cuda":
            # Imported here so the CPU path never pulls in PyCUDA
            from gprMax.subgrids.cuda_subgrid_hsg import CUDASubGridHSG

            sg = CUDASubGridHSG(**self.kwargs)
        else:
            sg = SubGridHSGUser(**self.kwargs)
        if self.dgtd_region is not None:
            scene = config.sim_config.get_scene()
            self.dgtd_region.attach(
                sg, config.sim_config.general["solver"],
                (*scene.grid_objects, *scene.output_objects, *self.children_grid, *self.children_output),
            )
        else:
            sg.dgtd = self.dgtd
        self.setup(sg, model)
        return sg
