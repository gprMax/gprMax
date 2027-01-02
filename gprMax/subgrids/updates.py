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

from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.model import Model
from gprMax.subgrids.grid import SubGridBaseGrid

from ..updates.cpu_updates import CPUUpdates
from .precursor_nodes import PrecursorNodes, PrecursorNodesEqualResolution, PrecursorNodesFiltered
from .subcycling import SubgridPhases
from .subgrid_hsg import SubGridHSG
from .subgrid_shsg import SubGridSHSG

logger = logging.getLogger(__name__)


def create_updates(model: Model):
    """Return the solver for the given subgrids."""
    import gprMax.config as config

    # Everything CUDA-specific lives in cuda_subgrid_updates; the CPU
    # classes below are untouched by the GPU port.
    if config.sim_config.general["solver"] == "cuda":
        from .cuda_subgrid_updates import create_cuda_updates

        if model.subgrids and isinstance(model.subgrids[0], SubGridSHSG):
            from .shsg_loss import switched_materials

            # Device arrays own their copies once the constructor returns.
            with switched_materials(model.G, model.subgrids):
                return create_cuda_updates(model, SubGridSHSG)
        return create_cuda_updates(model, SubGridHSG)

    updaters = []

    for sg in model.subgrids:
        if type(sg) not in (SubGridHSG, SubGridSHSG):
            message = f"{str(sg)} is not a subgrid type"
            logger.error(message)
            raise ValueError(message)

        incoming = sg.outer if isinstance(sg, SubGridSHSG) else sg
        if sg.equal_resolution:
            precursors = PrecursorNodesEqualResolution(model.G, incoming)
        elif sg.filter:
            precursors = PrecursorNodesFiltered(model.G, incoming)
        else:
            precursors = PrecursorNodes(model.G, incoming)

        # The main grid may now have a nonzero hard-source E(0). Seed the
        # current electric precursor level before hsg_2 first reads it;
        # the previous (pre-start) level remains zero. The next ordinary
        # update_electric() then moves this E(0) into its history slot.
        precursors.update_electric()
        sgu = SubgridUpdater(sg, precursors, model.G)
        updaters.append(sgu)

    if updaters and isinstance(updaters[0].grid, SubGridSHSG):
        return SwitchedSubgridUpdates(model.G, updaters)
    return SubgridUpdates(model.G, updaters)


class SubgridUpdates(CPUUpdates):
    """Updates for subgrids."""

    def __init__(self, G, updaters):
        super().__init__(G)
        self.updaters = updaters

    def hsg_1(self):
        """Updates the subgrids over the first phase."""
        for sg_updater in self.updaters:
            sg_updater.hsg_1()

    def hsg_2(self):
        """Updates the subgrids over the second phase."""
        for sg_updater in self.updaters:
            sg_updater.hsg_2()

    def finalise(self):
        for updater in self.updaters:
            updater.finish_subcycling()
        super().finalise()


class SwitchedSubgridUpdates(SubgridUpdates):
    """Scope auxiliary coefficients to solving, never geometry I/O or reuse."""

    def time_start(self):
        from contextlib import ExitStack

        from .shsg_loss import switched_materials

        # Solver.solve owns cleanup even if a later surface or update fails.
        self.losses = ExitStack()
        subgrids = [updater.grid for updater in self.updaters]
        self.losses.enter_context(switched_materials(self.grid, subgrids))
        for sg in subgrids:
            self.losses.enter_context(sg.outer.bind(sg))
            self.losses.enter_context(sg.inner.bind(sg))
        super().time_start()

    def cleanup(self):
        self.losses.close()
        super().cleanup()


class SubgridUpdater(CPUUpdates[SubGridBaseGrid], SubgridPhases):
    """Handles updating the electric and magnetic fields of an HSG subgrid.
    The IS, OS, subgrid region and the electric/magnetic sources are updated
    using the precursor regions.
    """

    def __init__(self, subgrid: SubGridBaseGrid, precursors: PrecursorNodes, G: FDTDGrid):
        """
        Args:
            subgrid: SubGrid3d instance to be updated.
            precursors (PrecursorNodes): PrecursorNodes instance nodes associated
                                            with the subgrid - contain interpolated
                                            fields.
            G: FDTDGrid class describing a grid in a model.
        """
        super().__init__(subgrid)
        self.precursors = precursors
        self.G = G
        self.iteration = 0

    def store_outputs(self):
        """Store one complete fine-grid Yee time level.

        The HSG choreography reaches this method with electric fields at
        ``iteration * dt`` and magnetic fields at
        ``(iteration - 1/2) * dt``.  This is the same convention used by the
        main-grid solver and by the receiver/snapshot output metadata.

        The final electric update advances the subgrid to ``iterations``
        solely to complete the main-grid coupling step.  That time level is
        outside the requested output range, so do not write it.
        """

        if self.iteration >= self.grid.iterations:
            return
        super().store_outputs(self.iteration)
        super().store_snapshots(self.iteration)
        super().observe_sar_electric(self.iteration)

    def update_electric_sources(self):
        iteration = self.iteration
        super().update_electric_sources(iteration)
        super().update_eigenmode_sources_electric(iteration)
        self.iteration += 1

    def update_magnetic_sources(self):
        super().update_magnetic_sources(self.iteration)
        super().update_eigenmode_sources_magnetic(self.iteration)
        # Sample the completed fine-grid H level once, after every H writer.
        super().update_magnetic_edge_devices(self.iteration)
        super().observe_eigenmode_ports(self.iteration)

    def update_network_terminals(self):
        """Update sparse terminals at the fine-grid electric time step."""

        # update_electric_sources() has just advanced the shared fine-grid
        # iteration counter, so the terminal history index is one behind it.
        return super().update_network_terminals(self.iteration - 1)
