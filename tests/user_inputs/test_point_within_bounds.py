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

from gprMax.user_inputs import MainGridUserInput


class _BoundsGrid(SimpleNamespace):
    """Small grid stand-in with the normal three-axis bounds check."""

    def within_bounds(self, point):
        for index, dimension in enumerate("xyz"):
            if point[index] < 0 or point[index] > self.size[index]:
                raise ValueError(dimension)
        return True


def _user_input():
    grid = _BoundsGrid(size=(20, 20, 1), dx=0.005, dy=0.005, dz=0.005)
    return MainGridUserInput(grid)


def test_named_point_error_carries_reason():
    uip = _user_input()
    with pytest.raises(ValueError, match="x upper-coordinate 0.2 is not within the model domain"):
        uip.point_within_bounds(np.array([40, 10, 0]), "#box: 0 0 0 0.2 0.05 inf pec", "upper")


def test_unnamed_point_error_carries_reason():
    uip = _user_input()
    with pytest.raises(ValueError, match="x-coordinate 0.2 is not within the model domain"):
        uip.point_within_bounds(np.array([40, 10, 0]), "#rx: 0.2 0.05 inf")


def test_y_axis_error_carries_reason():
    uip = _user_input()
    with pytest.raises(ValueError, match="y upper-coordinate 0.3 is not within the model domain"):
        uip.point_within_bounds(np.array([10, 60, 0]), "#box: test", "upper")


def test_point_on_far_edge_is_still_valid():
    uip = _user_input()
    assert uip.point_within_bounds(np.array([20, 20, 1]), "#box: test", "upper") is True
