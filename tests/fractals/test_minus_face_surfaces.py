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

"""Rough surfaces and surface water on the minus faces of a fractal box.

A model and its mirror image must rasterise to mirrored geometry, so a minus
face is checked against the plus face opposite. The box spans cells 3..13 of a
16-cell grid and is its own mirror image on every axis.
"""

import numpy as np
import pytest

from gprMax.user_objects.cmds_geometry.add_surface_roughness import AddSurfaceRoughness
from gprMax.user_objects.cmds_geometry.add_surface_water import AddSurfaceWater
from gprMax.user_objects.cmds_geometry.fractal_box import FractalBox

pytestmark = pytest.mark.unit

N = 16
DL = 0.001
LOW, HIGH = 3, 13


def _face_points(axis, level):
    p1, p2 = [LOW * DL] * 3, [HIGH * DL] * 3
    p1[axis] = p2[axis] = level * DL
    return tuple(p1), tuple(p2)


def _build(grid, axis, level, limits, water=None, heights=None):
    """Build a one-material box with one rough face; return grid and heights."""
    box = FractalBox(
        p1=(LOW * DL,) * 3,
        p2=(HIGH * DL,) * 3,
        frac_dim=1.5,
        weighting=(1.0, 1.0, 1.0),
        n_materials=1,
        mixing_model_id="sand",
        id="my_box",
        seed=42,
    )
    box.build(grid)
    p1, p2 = _face_points(axis, level)
    AddSurfaceRoughness(
        p1=p1,
        p2=p2,
        frac_dim=1.5,
        weighting=(1.0, 1.0),
        limits=(limits[0] * DL, limits[1] * DL),
        fractal_box_id="my_box",
        seed=7,
    ).build(grid)
    surface = grid.fractalvolumes[0].fractalsurfaces[0]
    if heights is not None:
        surface.fractalsurface = heights
    if water is not None:
        AddSurfaceWater(p1=p1, p2=p2, fractal_box_id="my_box", depth=water * DL).build(grid)
    heights = surface.fractalsurface
    box.build(grid)
    return grid, heights


@pytest.mark.parametrize("water", [None, 13], ids=["dry", "water"])
@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
def test_minus_face_mirrors_the_plus_face(fractal_grid, axis, water):
    plus, heights = _build(fractal_grid(), axis, HIGH, (10, 15), water)
    minus, _ = _build(
        fractal_grid(),
        axis,
        LOW,
        (N - 15, N - 10),
        None if water is None else N - water,
        N - heights,
    )

    np.testing.assert_array_equal(minus.solid, np.flip(plus.solid, axis))
    if water is not None:
        water_id = next(m.numID for m in plus.materials if m.ID == "water")
        assert np.any(plus.solid == water_id)


@pytest.mark.parametrize(
    "level, limits, side",
    [(LOW, (1, 6), "minus"), (HIGH, (10, 15), "plus")],
    ids=["minus", "plus"],
)
@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
def test_highest_peak_reaches_the_requested_limit(fractal_grid, axis, level, limits, side):
    grid, _ = _build(fractal_grid(), axis, level, limits)
    occupied = np.flatnonzero(np.moveaxis(grid.solid, axis, 0).any(axis=(1, 2)))

    if side == "minus":
        assert occupied[0] == limits[0]
    else:
        assert occupied[-1] + 1 == limits[1]
