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

"""Sub-cell thin-wire geometry for the Cartesian Yee grid.

A thin wire is represented by PEC electric edges and the improved projected-H
correction of Mäkinen, Juntunen, and Kivikoski. The electric geometry is
registered while scene geometry is parsed;
the component IDs are applied later by :meth:`FDTDGrid._build_thin_wires`,
after ordinary electric/magnetic material averaging has resolved the actual
background at every Yee component.
"""

import logging
import math

import numpy as np

import gprMax.config as config
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.user_objects.user_objects import GeometryUserObject

from .cmds_geometry import validate_geometry_rasterisation

logger = logging.getLogger(__name__)


class ThinWire(GeometryUserObject):
    """Introduces an axis-aligned PEC thin wire with physical radius ``a``.

    The logarithmic radius factor follows Umashankar, Taflove, and Beker
    (IEEE TAP, 1987, doi:10.1109/TAP.1987.1144000). The surrounding magnetic
    updates use the improved projected-field factors of Mäkinen, Juntunen,
    and Kivikoski (IEEE T-MTT, 2002). The charge-based open-end correction
    from the latter paper is not implemented.

    Args:
        p1: Coordinates of the start of the wire.
        p2: Coordinates of the end of the wire.
        radius: Physical wire radius in metres.
    """

    @property
    def hash(self):
        return "#thin_wire"

    _allowed_kwargs = frozenset(
        {
            "p1",
            "p2",
            "radius",
        }
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.wire_axis = None
        self.start = None
        self.stop = None
        self.radius = None

    def build(self, grid: FDTDGrid):
        """Validate and register the wire for post-component construction."""
        try:
            p1 = self.kwargs["p1"]
            p2 = self.kwargs["p2"]
            radius = float(self.kwargs["radius"])
        except KeyError:
            logger.error(f"{self.__str__()} requires exactly 3 parameters")
            raise

        if config.get_model_config().mode.startswith("2D"):
            message = f"{self.__str__()} is not yet supported in 2D mode."
            logger.error(message)
            raise ValueError(message)
        if not math.isfinite(radius) or radius <= 0:
            message = f"{self.__str__()} requires a finite radius greater than zero."
            logger.error(message)
            raise ValueError(message)

        uip = self._create_uip(grid)
        if hasattr(grid, "comm"):
            self._build_mpi(grid, uip, p1, p2, radius)
            return
        p1 = uip.resolve_inf_point(p1, role="lower")
        p2 = uip.resolve_inf_point(p2, role="upper")
        within_grid, start, stop = uip.check_box_points(p1, p2, self.__str__())
        if not within_grid:
            if getattr(grid, "is_distributed", False) is True:
                validate_geometry_rasterisation(grid, 0, geometry=self.params_str())
            return

        changed = np.flatnonzero(start != stop)
        if changed.size != 1:
            message = f"{self.__str__()} must define one non-zero, axis-aligned line."
            logger.error(message)
            raise ValueError(message)

        axis_index = int(changed[0])
        transverse = [index for index in range(3) if index != axis_index]
        limiting_step = min(float(grid.dl[index]) for index in transverse)
        if radius >= 0.5 * limiting_step:
            message = (
                f"{self.__str__()} radius {radius:g}m must be smaller than half "
                f"the minimum transverse cell size ({0.5 * limiting_step:g}m)."
            )
            logger.error(message)
            raise ValueError(message)

        self.wire_axis = "xyz"[axis_index]
        self.start = np.asarray(start, dtype=np.int32)
        self.stop = np.asarray(stop, dtype=np.int32)
        self.radius = radius
        grid.thinwires.append(self)

        occupied = int(self.stop[axis_index] - self.start[axis_index])
        validate_geometry_rasterisation(grid, occupied, geometry=self.params_str())

        rounded_start = uip.round_to_grid_static_point(p1)
        rounded_stop = uip.round_to_grid_static_point(p2)
        logger.info(
            f"{self.grid_name(grid)}Thin wire from {rounded_start[0]:g}m, "
            f"{rounded_start[1]:g}m, {rounded_start[2]:g}m, to "
            f"{rounded_stop[0]:g}m, {rounded_stop[1]:g}m, "
            f"{rounded_stop[2]:g}m, radius {radius:g}m, created."
        )

    def _build_mpi(self, grid, uip, p1, p2, radius):
        """Register one global wire definition on every MPI rank.

        Component construction later assigns each electric and magnetic edge
        to exactly one owning rank. Keeping the uncut global endpoints here is
        essential because the surrounding four-H-edge stencil can straddle a
        decomposition boundary even though the wire E edge has one owner.
        """

        domain = np.asarray(grid.global_size, dtype=np.int32)
        p1 = uip.resolve_inf_point(p1, role="lower")
        p2 = uip.resolve_inf_point(p2, role="upper")
        start = np.asarray(uip.discretise_static_point(p1), dtype=np.int32)
        stop = np.asarray(uip.discretise_static_point(p2), dtype=np.int32)
        if np.any(start < 0) or np.any(stop > domain):
            message = f"{self.__str__()} endpoints must lie inside the global MPI domain."
            logger.error(message)
            raise ValueError(message)
        changed = np.flatnonzero(start != stop)
        if changed.size != 1 or np.any(start > stop):
            message = f"{self.__str__()} must define one non-zero, axis-aligned line."
            logger.error(message)
            raise ValueError(message)

        axis_index = int(changed[0])
        transverse = [index for index in range(3) if index != axis_index]
        limiting_step = min(float(grid.dl[index]) for index in transverse)
        if radius >= 0.5 * limiting_step:
            message = (
                f"{self.__str__()} radius {radius:g}m must be smaller than half "
                f"the minimum transverse cell size ({0.5 * limiting_step:g}m)."
            )
            logger.error(message)
            raise ValueError(message)

        self.wire_axis = "xyz"[axis_index]
        self.global_start = start
        self.global_stop = stop
        # Retain local aliases for diagnostics; MPI construction uses the
        # global endpoints above.
        self.start = grid.global_to_local_coordinate(start)
        self.stop = grid.global_to_local_coordinate(stop)
        self.radius = radius
        grid.thinwires.append(self)

        owned_lower = np.asarray(grid.lower_extent, dtype=np.int32) + np.asarray(
            grid.negative_halo_offset, dtype=np.int32
        )
        owned_upper = np.asarray(grid.upper_extent, dtype=np.int32) + np.asarray(
            grid.neighbours[:, 1] < 0, dtype=np.int32
        )
        local_occupied = 0
        if all(
            owned_lower[index] <= int(start[index]) < owned_upper[index]
            for index in transverse
        ):
            wire_start = int(start[axis_index])
            wire_stop = int(stop[axis_index])
            rank_start = int(owned_lower[axis_index])
            rank_stop = int(owned_upper[axis_index])
            overlap_start = max(wire_start, rank_start)
            overlap_stop = min(wire_stop, rank_stop)
            local_occupied = max(0, overlap_stop - overlap_start)
        validate_geometry_rasterisation(grid, local_occupied, geometry=self.params_str())

        if grid.is_coordinator():
            rounded_start = start * grid.dl
            rounded_stop = stop * grid.dl
            logger.info(
                f"Thin wire from {rounded_start[0]:g}m, {rounded_start[1]:g}m, "
                f"{rounded_start[2]:g}m, to {rounded_stop[0]:g}m, "
                f"{rounded_stop[1]:g}m, {rounded_stop[2]:g}m, radius "
                f"{radius:g}m, created."
            )

    def cells(self):
        """Yield the electric Yee-edge coordinates occupied by the wire."""
        axis_index = "xyz".index(self.wire_axis)
        for position in range(int(self.start[axis_index]), int(self.stop[axis_index])):
            cell = self.start.copy()
            cell[axis_index] = position
            yield tuple(int(value) for value in cell)
