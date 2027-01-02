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

"""Shared CPU and CUDA time ordering for HSG and SHSG."""


class SubgridPhases:
    """Synchronise the fine Yee lattice with the two coarse coupling events.

    For r = 2h + 1, the main H update comes first. At coarse iteration n,
    hsg_2 returns the correction from fine E[n*r], then hsg_1 returns the
    correction from fine H[n*r+h+½]. Neither event requires a time shift.
    """

    def hsg_2(self):
        """Advance to E(n), then apply its exact magnetic correction."""
        self.precursors.update_magnetic()
        if self.iteration == 0:
            # Both grids already hold E(0). Advancing h pairs here would
            # leave the fine grid h steps ahead throughout the simulation.
            self.store_outputs()
        else:
            self._advance_to_coarse_time()

        self.update_magnetic()
        self.update_magnetic_pml()
        self.precursors.calc_exact_electric_in_time()
        self.grid.update_magnetic_is(self.precursors)
        self.update_magnetic_sources()
        self.grid.update_magnetic_os(self.G)

    def hsg_1(self):
        """Use main H(n+½) to return the electric correction to E(n+1)."""

        G = self.G
        subgrid = self.grid
        precursors = self.precursors

        # Copy the main grid electric fields at the IS position
        precursors.update_electric()

        half = subgrid.ratio // 2

        for m in range(1, half + 1):
            self.update_electric_a()
            self.update_electric_pml()
            precursors.interpolate_magnetic_in_time(m + half)
            subgrid.update_electric_is(precursors)
            self.update_electric_sources()
            self.update_electric_b()
            self.update_network_terminals()
            self.store_outputs()
            self.update_magnetic()
            self.update_magnetic_pml()
            precursors.interpolate_electric_in_time(m)
            subgrid.update_magnetic_is(precursors)
            self.update_magnetic_sources()

        self.update_electric_a()
        # Ratio-one construction omits auxiliary boundary slabs, but explicit
        # internal absorbers still need the ordinary PML corrections.
        self.update_electric_pml()
        precursors.calc_exact_magnetic_in_time()
        subgrid.update_electric_is(precursors)
        self.update_electric_sources()
        self.update_electric_b()
        self.update_network_terminals()
        self.store_outputs()
        subgrid.update_electric_os(G)

    def _advance_to_coarse_time(self, magnetic_offset=0):
        """Complete the h pairs between the last electric return and E(n)."""
        subgrid = self.grid
        precursors = self.precursors
        half = subgrid.ratio // 2
        for m in range(1, half + 1):
            self.update_magnetic()
            self.update_magnetic_pml()
            precursors.interpolate_electric_in_time(m + half)
            subgrid.update_magnetic_is(precursors)
            self.update_magnetic_sources()
            self.update_electric_a()
            self.update_electric_pml()
            precursors.interpolate_magnetic_in_time(m + magnetic_offset)
            subgrid.update_electric_is(precursors)
            self.update_electric_sources()
            self.update_electric_b()
            self.update_network_terminals()
            self.store_outputs()

    def finish_subcycling(self):
        """Finish the fine record without advancing or correcting the main grid."""
        if self.grid.ratio == 1 or self.iteration == 0:
            return

        # E(N) is available. Interpolating H over the last half step
        # also needs H(N+½), which the main simulation never computes.
        if self.precursors.predict_magnetic():
            self._advance_to_coarse_time()
        else:
            # On a non-bulk stencil use the last two corrected H samples
            # instead. The extrapolation spans strictly less than half a dt.
            self._advance_to_coarse_time(magnetic_offset=self.grid.ratio)
