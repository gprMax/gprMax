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

"""Rough surfaces on several faces of one fractal box.

A cell near a shared edge belongs to the box only if it is inside every rough
surface that covers it. The expected geometry is therefore built from boxes
with one rough face each. The box spans cells 3..13 of a 16-cell grid.
"""

import itertools

import numpy as np
import pytest

from gprMax.user_objects.cmds_geometry.add_grass import AddGrass
from gprMax.user_objects.cmds_geometry.add_surface_roughness import AddSurfaceRoughness
from gprMax.user_objects.cmds_geometry.add_surface_water import AddSurfaceWater
from gprMax.user_objects.cmds_geometry.fractal_box import FractalBox

pytestmark = pytest.mark.unit

DL = 0.001
LOW, HIGH = 3, 13
FACES = [f"{axis}{side}" for axis in "xyz" for side in ("minus", "plus")]
ADJACENT = [(a, b) for a, b in itertools.combinations(FACES, 2) if a[0] != b[0]]


def _face_points(face):
    axis = "xyz".index(face[0])
    p1, p2 = [LOW * DL] * 3, [HIGH * DL] * 3
    p1[axis] = p2[axis] = (LOW if face.endswith("minus") else HIGH) * DL
    return tuple(p1), tuple(p2)


def _roughness(face, limits=None):
    """Return a rough surface with its own seed, the same in every build."""
    p1, p2 = _face_points(face)
    if limits is None:
        limits = (1, 9) if face.endswith("minus") else (7, 15)
    return AddSurfaceRoughness(
        p1=p1,
        p2=p2,
        frac_dim=1.5,
        weighting=(1.0, 1.0),
        limits=(limits[0] * DL, limits[1] * DL),
        fractal_box_id="my_box",
        seed=10 + FACES.index(face),
    )


def _water(face):
    p1, p2 = _face_points(face)
    depth = 4 if face.endswith("minus") else 12
    return AddSurfaceWater(p1=p1, p2=p2, fractal_box_id="my_box", depth=depth * DL)


def _build(grid, *modifiers):
    """Build a one-material box with the modifiers; return cell material names."""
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
    for modifier in modifiers:
        modifier.build(grid)
    box.build(grid)
    names = {material.numID: material.ID for material in grid.materials}
    return np.vectorize(lambda number: names.get(number, ""))(np.asarray(grid.solid))


def _original_box(cells):
    return cells[LOW:HIGH, LOW:HIGH, LOW:HIGH]


@pytest.mark.parametrize("faces", ADJACENT, ids="-".join)
def test_box_is_inside_both_rough_faces(fractal_grid, faces):
    first, second = (_build(fractal_grid(), _roughness(face)) == "sand" for face in faces)
    both = _build(fractal_grid(), *(_roughness(face) for face in faces)) == "sand"

    # The case is only meaningful if both faces remove cells at the edge.
    assert np.any(_original_box(~first & ~second))
    np.testing.assert_array_equal(_original_box(both), _original_box(first & second))
    # Peaks outside the original box belong to one face only.
    outside = np.ones(both.shape, dtype=bool)
    outside[LOW:HIGH, LOW:HIGH, LOW:HIGH] = False
    np.testing.assert_array_equal(both[outside], (first | second)[outside])


def test_opposite_faces_with_overlapping_ranges(fractal_grid):
    top, bottom = _roughness("zplus", (4, 13)), _roughness("zminus", (3, 12))
    first = _build(fractal_grid(), top) == "sand"
    second = _build(fractal_grid(), bottom) == "sand"
    both = _build(fractal_grid(), top, bottom) == "sand"

    np.testing.assert_array_equal(both, first & second)


@pytest.mark.parametrize("faces", ADJACENT, ids="-".join)
def test_order_of_faces_does_not_matter(fractal_grid, faces):
    a, b = faces
    one = _build(fractal_grid(), _roughness(a), _water(a), _roughness(b), _water(b))
    other = _build(fractal_grid(), _roughness(b), _water(b), _roughness(a), _water(a))

    assert np.any(one == "water")
    np.testing.assert_array_equal(one, other)


def test_second_face_keeps_the_water_of_the_first(fractal_grid):
    top = _build(fractal_grid(), _roughness("zplus"), _water("zplus"))
    side = _build(fractal_grid(), _roughness("xplus"))
    both = _build(fractal_grid(), _roughness("zplus"), _water("zplus"), _roughness("xplus"))

    expected = _original_box((top == "water") & (side == "sand"))
    assert expected.any()
    np.testing.assert_array_equal(_original_box(both == "water"), expected)


def test_rough_side_keeps_the_grass_roots_inside_it(fractal_grid):
    p1, p2 = _face_points("zplus")
    grass = AddGrass(
        p1=p1,
        p2=p2,
        frac_dim=1.5,
        limits=(14 * DL, 16 * DL),
        n_blades=60,
        fractal_box_id="my_box",
        seed=5,
    )
    top = _build(fractal_grid(), grass)
    side = _build(fractal_grid(), _roughness("xplus"))
    both = _build(fractal_grid(), grass, _roughness("xplus"))

    expected = _original_box((top == "grass") & (side == "sand"))
    assert expected[9 - LOW :].any()
    np.testing.assert_array_equal(_original_box(both == "grass"), expected)
