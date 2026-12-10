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

"""Validation failures must carry their reason in the exception.

A bare ``raise ValueError`` after ``logger.exception`` leaves ``str(exc)``
empty for API callers and tests, and ``logger.exception`` outside an
``except`` block appends ``NoneType: None`` to the log. These tests pin the
message on the exception for the subgrid validation checks.
"""

from types import SimpleNamespace

import pytest

from gprMax.subgrids.updates import create_updates
from gprMax.subgrids.user_objects import SubGridHSG
from gprMax.user_objects.user_objects import UserObject

pytestmark = pytest.mark.unit


class UnsupportedUserObject(UserObject):
    """A user object that is not a child of a subgrid."""

    order = 0
    hash = "#unsupported"

    def __str__(self):
        return "unsupported object"


def test_add_rejects_unsupported_user_object():
    subgrid = SubGridHSG(p1=(0.010,) * 3, p2=(0.016,) * 3, ratio=3, id="sg1")

    with pytest.raises(ValueError, match="can not be added to a sub grid"):
        subgrid.add(UnsupportedUserObject())


def test_setup_rejects_mixed_subgrid_types(make_main_grid, make_subgrid, subgrid_config):
    main = make_main_grid()
    sub = make_subgrid(arrays=True)
    sub.parent_grid = main
    sub.dt = main.dt / sub.ratio

    model = SimpleNamespace(G=main, dt_mod=None, iterations=100,
                            subgrids=[SimpleNamespace(name="other")])
    subgrid = SubGridHSG(p1=(0.010,) * 3, p2=(0.016,) * 3, ratio=3, id="sg2")

    with pytest.raises(ValueError, match="please only use one type of subgrid"):
        subgrid.setup(sub, model)


def test_create_updates_rejects_unknown_subgrid_type(make_main_grid, subgrid_config):
    main = make_main_grid()
    model = SimpleNamespace(G=main, subgrids=[SimpleNamespace(name="bogus")])

    with pytest.raises(ValueError, match="is not a subgrid type"):
        create_updates(model)
