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

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.user_inputs import MainGridUserInput, MPIUserInput, SubgridUserInput


class _BoundsGrid(SimpleNamespace):
    """Small grid stand-in implementing the normal three-axis bounds check."""

    def within_bounds(self, point):
        for index, dimension in enumerate("xyz"):
            if point[index] < 0 or point[index] > self.size[index]:
                raise ValueError(dimension)
        return True


def _subgrid_input(origin=(5, 7, 11)):
    grid = _BoundsGrid(
        dl=np.full(3, 1e-3),
        size=np.full(3, 20, dtype=np.int32),
        nx=20,
        ny=20,
        nz=20,
        ratio=3,
        i0=origin[0],
        j0=origin[1],
        k0=origin[2],
        n_boundary_cells_x=4,
        n_boundary_cells_y=4,
        n_boundary_cells_z=4,
    )
    return SubgridUserInput(grid)


def _global_extent(user_input, axis, local_index):
    grid = user_input.grid
    origin = (grid.i0, grid.j0, grid.k0)[axis] * grid.ratio
    boundary = (
        grid.n_boundary_cells_x,
        grid.n_boundary_cells_y,
        grid.n_boundary_cells_z,
    )[axis]
    return (origin + local_index - boundary) * grid.dl[axis]


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_subgrid_thickness_ignores_transverse_carrier_coordinates(dimension, axis):
    user_input = _subgrid_input()
    lower_extent = _global_extent(user_input, axis, local_index=8)

    # Reproduce the old failure condition: the zeros used to carry a scalar
    # extent translate outside an off-origin subgrid in the other two axes.
    carrier = np.zeros(3)
    carrier[axis] = lower_extent
    translated_carrier = user_input.discretise_point(tuple(carrier))
    assert np.delete(translated_carrier, axis).max() < 0

    within_grid, local_lower, local_thickness = user_input.check_thickness(
        dimension,
        lower_extent,
        3e-3,
        "#test_object",
    )

    assert within_grid
    assert local_lower == pytest.approx(8e-3)
    assert local_thickness == pytest.approx(3e-3)


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_subgrid_thickness_still_rejects_requested_axis_overflow(dimension, axis):
    user_input = _subgrid_input()
    lower_extent = _global_extent(user_input, axis, local_index=18)

    with pytest.raises(
        ValueError,
        match=rf"extends beyond the size of the model in the {dimension} dimension",
    ):
        user_input.check_thickness(
            dimension,
            lower_extent,
            3e-3,
            "#test_object",
        )


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_subgrid_thickness_is_stable_at_large_absolute_offset(dimension, axis):
    """Carrier-coordinate cancellation must not depend on proximity to zero."""

    user_input = _subgrid_input(origin=(500_003, 700_007, 1_100_009))
    lower_extent = _global_extent(user_input, axis, local_index=8)

    within_grid, local_lower, local_thickness = user_input.check_thickness(
        dimension,
        lower_extent,
        3e-3,
        "#test_object",
    )

    assert within_grid
    assert local_lower == pytest.approx(8e-3)
    assert local_thickness == pytest.approx(3e-3)


class _MPIGrid(SimpleNamespace):
    def global_to_local_coordinate(self, point):
        return point - self.lower_extent

    def local_to_global_coordinate(self, point):
        return point + self.lower_extent

    def within_bounds(self, local_point):
        global_point = self.local_to_global_coordinate(local_point)
        for index, dimension in enumerate("xyz"):
            if global_point[index] < 0 or global_point[index] > self.global_size[index]:
                raise ValueError(dimension)
        return True


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_mpi_thickness_crossing_lower_rank_face_remains_clipped(dimension, axis):
    lower_extent = np.zeros(3, dtype=np.int32)
    lower_extent[axis] = 9
    grid = _MPIGrid(
        dl=np.ones(3),
        size=np.full(3, 11, dtype=np.int32),
        global_size=np.full(3, 30, dtype=np.int32),
        lower_extent=lower_extent,
    )
    user_input = MPIUserInput(grid)

    within_grid, local_lower, local_thickness = user_input.check_thickness(
        dimension,
        lower_extent=5,
        thickness=10,
        cmd_str="#test_object",
    )

    assert within_grid
    assert local_lower == pytest.approx(0)
    assert local_thickness == pytest.approx(6)


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_mpi_empty_negative_clipped_intersection_stays_outside_grid(dimension, axis):
    """The reported 8.49 mm lower coordinate and 0.49 mm thickness on a
    1 mm grid round to local level -1 and thickness 0 on the rank starting
    at 9 mm. Clipping that empty intersection to level 0 used to create a
    zero-thickness sheet on the rank's lower halo plane."""
    lower_extent = np.zeros(3, dtype=np.int32)
    lower_extent[axis] = 9
    grid = _MPIGrid(
        dl=np.full(3, 1e-3),
        size=np.full(3, 20, dtype=np.int32),
        global_size=np.full(3, 30, dtype=np.int32),
        lower_extent=lower_extent,
    )
    user_input = MPIUserInput(grid)

    within_grid, local_lower, local_thickness = user_input.check_thickness(
        dimension,
        lower_extent=8.49e-3,
        thickness=0.49e-3,
        cmd_str="#test_object",
    )

    assert not within_grid
    assert local_lower == pytest.approx(0)
    assert local_thickness == pytest.approx(0)


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_mpi_zero_thickness_sheet_on_lower_rank_face_is_kept(dimension, axis):
    lower_extent = np.zeros(3, dtype=np.int32)
    lower_extent[axis] = 9
    grid = _MPIGrid(
        dl=np.full(3, 1e-3),
        size=np.full(3, 20, dtype=np.int32),
        global_size=np.full(3, 30, dtype=np.int32),
        lower_extent=lower_extent,
    )
    user_input = MPIUserInput(grid)

    within_grid, local_lower, local_thickness = user_input.check_thickness(
        dimension,
        lower_extent=9e-3,
        thickness=0.0,
        cmd_str="#test_object",
    )

    assert within_grid
    assert local_lower == pytest.approx(0)
    assert local_thickness == pytest.approx(0)


def _main_grid_input(size=10):
    grid = SimpleNamespace(
        dl=np.full(3, 1e-3),
        size=np.full(3, size, dtype=np.int32),
        nx=size,
        ny=size,
        nz=size,
    )

    def within_bounds(point):
        for index, dimension in enumerate("xyz"):
            if point[index] < 0 or point[index] > grid.size[index]:
                raise ValueError(dimension)
        return True

    grid.within_bounds = within_bounds
    return MainGridUserInput(grid)


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
@pytest.mark.parametrize(
    ("lower_cells", "thickness_cells", "expected_lower", "expected_thickness"),
    [
        (9.6, 0.6, 10, 0),
        (8.6, 1.6, 9, 1),
        (9.8, 0.1, 10, 0),
        (4.0, 1.0, 4, 1),
    ],
    ids=["overhang_rounds_up", "overhang_rounds_up_wide", "face_at_end", "fully_inside"],
)
def test_main_grid_thickness_never_overshoots_axis_end(
    dimension, axis, lower_cells, thickness_cells, expected_lower, expected_thickness
):
    """Rounding the lower face and the thickness independently can push
    the discretised slab past the axis end (level + thickness == size + 1)
    when the upper face lands exactly on it; the returned pair must always
    satisfy lower + thickness <= size, the contract the Cython volume
    loops rely on. A slab whose in-domain remainder is empty becomes a
    face on the end plane (thickness 0)."""
    user_input = _main_grid_input(size=10)
    dl = 1e-3

    within_grid, lower, thickness = user_input.check_thickness(
        dimension,
        lower_cells * dl,
        thickness_cells * dl,
        "#test_object",
    )

    assert within_grid
    assert lower == pytest.approx(expected_lower * dl)
    assert thickness == pytest.approx(expected_thickness * dl)
    assert round(lower / dl) + round(thickness / dl) <= 10


def test_main_grid_thickness_upper_past_end_rejected():
    """A slab whose discretised upper face passes the axis end is rejected
    outright on the main grid, as before."""
    user_input = _main_grid_input(size=10)

    with pytest.raises(ValueError, match="extends beyond the size of the model"):
        user_input.check_thickness("x", 8.4e-3, 2.2e-3, "#test_object")


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_main_grid_thickness_lower_overhang_is_clipped(dimension, axis):
    user_input = _main_grid_input(size=10)
    dl = 1e-3

    within_grid, lower, thickness = user_input.check_thickness(
        dimension,
        -2e-3,
        5e-3,
        "#test_object",
    )

    assert within_grid
    assert lower == pytest.approx(0.0)
    assert thickness == pytest.approx(3e-3)


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_main_grid_thickness_fully_below_domain_is_ignored(dimension, axis):
    user_input = _main_grid_input(size=10)

    within_grid, lower, thickness = user_input.check_thickness(
        dimension,
        -5e-3,
        2e-3,
        "#test_object",
    )

    assert not within_grid
    assert lower == pytest.approx(0.0)
    assert thickness == pytest.approx(0.0)


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_main_grid_thickness_lower_overhang_rounds_to_boundary_face(dimension, axis):
    user_input = _main_grid_input(size=10)

    within_grid, lower, thickness = user_input.check_thickness(
        dimension,
        -0.2e-3,
        0.6e-3,
        "#test_object",
    )

    assert within_grid
    assert lower == pytest.approx(0.0)
    assert thickness == pytest.approx(1e-3)


def test_main_grid_thickness_lower_overhang_with_upper_overshoot_is_clipped():
    user_input = _main_grid_input(size=10)

    with pytest.raises(ValueError, match="extends beyond the size of the model"):
        user_input.check_thickness(
            "x",
            -1.6e-3,
            12.2e-3,
            "#test_object",
        )


@pytest.mark.parametrize(("dimension", "axis"), tuple(zip("xyz", range(3))))
def test_mpi_thickness_overhanging_axis_end_stays_within_local_size(dimension, axis):
    """On a rank whose local axis ends inside the slab, the upper face
    rounds past the local end and the (silent) ownership gate lets it
    through; the returned local pair must still satisfy
    lower + thickness <= size even when lower and thickness round up
    independently."""
    lower_extent = np.zeros(3, dtype=np.int32)
    lower_extent[axis] = 9
    grid = _MPIGrid(
        dl=np.ones(3),
        size=np.full(3, 11, dtype=np.int32),
        global_size=np.full(3, 30, dtype=np.int32),
        lower_extent=lower_extent,
    )
    user_input = MPIUserInput(grid)

    within_grid, local_lower, local_thickness = user_input.check_thickness(
        dimension,
        11.6,
        9.6,
        "#test_object",
    )

    assert within_grid
    assert local_lower == pytest.approx(3)
    assert local_thickness == pytest.approx(8)
    assert round(local_lower) + round(local_thickness) <= 11
