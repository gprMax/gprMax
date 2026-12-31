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

"""Unit tests for the three fractal-box surface modifiers:

- ``AddSurfaceRoughness`` (``#add_surface_roughness``) — replaces one flat
  face of a fractal box with a fractal height-map.
- ``AddSurfaceWater`` (``#add_surface_water``) — fills the dips in that
  rough face up to a given level.
- ``AddGrass`` (``#add_grass``) — plants blades of grass on it.

All three run in pass 1 of the fractal build, *after* ``FractalBox``
has registered its ``FractalVolume`` and *before* the box stamps itself
into the grid. They find their box by string ID in ``grid.fractalvolumes``
and attach a ``FractalSurface`` to it; none of them touch the grid arrays.

Tests drive ``build()`` end-to-end through the real ``MainGridUserInput``:
continuous coordinates in, discretisation and validation in the
production code, an attached surface out.
"""

import numpy as np
import pytest

from gprMax.user_objects.cmds_geometry.add_grass import AddGrass
from gprMax.user_objects.cmds_geometry.add_surface_roughness import AddSurfaceRoughness
from gprMax.user_objects.cmds_geometry.add_surface_water import AddSurfaceWater
from gprMax.user_objects.cmds_geometry.fractal_box import FractalBox

from .conftest import add_mixing_model

# The box spans cells 2..10 in every axis on a 16-cell grid.
LOW, HIGH = 0.002, 0.010

ROUGHNESS_KWARGS = {
    "p1": (LOW, LOW, HIGH),
    "p2": (HIGH, HIGH, HIGH),
    "frac_dim": 1.5,
    "weighting": (1.0, 1.0),
    "limits": (0.009, 0.013),
    "fractal_box_id": "my_box",
    "seed": 7,
}

WATER_KWARGS = {
    "p1": (LOW, LOW, HIGH),
    "p2": (HIGH, HIGH, HIGH),
    "fractal_box_id": "my_box",
    "depth": 0.011,
}

GRASS_KWARGS = {
    "p1": (LOW, LOW, HIGH),
    "p2": (HIGH, HIGH, HIGH),
    "fractal_box_id": "my_box",
    "frac_dim": 1.5,
    "limits": (0.011, 0.014),
    "n_blades": 10,
    "seed": 7,
}


def make_boxed(grid):
    """Run pass 1 of a fractal box, registering its volume on the grid."""
    FractalBox(
        p1=(LOW, LOW, LOW),
        p2=(HIGH, HIGH, HIGH),
        frac_dim=1.5,
        weighting=(1.0, 1.0, 1.0),
        n_materials=4,
        mixing_model_id="soil",
        id="my_box",
        seed=42,
    ).build(grid)
    return grid


@pytest.fixture
def boxed_grid(fractal_grid):
    """A grid with a fractal box already registered (pass 1 only)."""
    g = fractal_grid()
    add_mixing_model(g)
    return make_boxed(g)


def volume_of(grid):
    return grid.fractalvolumes[0]


def roughen(grid, **overrides):
    kwargs = {**ROUGHNESS_KWARGS, **overrides}
    AddSurfaceRoughness(**kwargs).build(grid)
    return volume_of(grid).fractalsurfaces[-1]


class TestAddSurfaceRoughnessFaces:
    # Each face identifies itself by matching the requested plane against
    # the volume's own bounds; the fractal range runs from the roughness
    # limits out into the domain.
    FACES = {
        "xminus": ((LOW, LOW, LOW), (LOW, HIGH, HIGH), (0.000, 0.004), (0, 4)),
        "xplus": ((HIGH, LOW, LOW), (HIGH, HIGH, HIGH), (0.009, 0.013), (9, 13)),
        "yminus": ((LOW, LOW, LOW), (HIGH, LOW, HIGH), (0.000, 0.004), (0, 4)),
        "yplus": ((LOW, HIGH, LOW), (HIGH, HIGH, HIGH), (0.009, 0.013), (9, 13)),
        "zminus": ((LOW, LOW, LOW), (HIGH, HIGH, LOW), (0.000, 0.004), (0, 4)),
        "zplus": ((LOW, LOW, HIGH), (HIGH, HIGH, HIGH), (0.009, 0.013), (9, 13)),
    }

    @pytest.mark.parametrize("face", list(FACES))
    def test_the_requested_face_is_identified(self, boxed_grid, face):
        p1, p2, limits, _ = self.FACES[face]
        surface = roughen(boxed_grid, p1=p1, p2=p2, limits=limits)
        assert surface.surfaceID == face

    @pytest.mark.parametrize("face", list(FACES))
    def test_the_fractal_range_spans_the_limits(self, boxed_grid, face):
        p1, p2, limits, expected_range = self.FACES[face]
        surface = roughen(boxed_grid, p1=p1, p2=p2, limits=limits)
        assert surface.fractalrange == expected_range

    @pytest.mark.parametrize("face", list(FACES))
    def test_the_height_map_spans_the_other_two_axes(self, boxed_grid, face):
        p1, p2, limits, _ = self.FACES[face]
        surface = roughen(boxed_grid, p1=p1, p2=p2, limits=limits)
        assert surface.fractalsurface.shape == (8, 8)

    @pytest.mark.parametrize("face", list(FACES))
    def test_the_height_map_stays_inside_the_fractal_range(self, boxed_grid, face):
        p1, p2, limits, expected_range = self.FACES[face]
        surface = roughen(boxed_grid, p1=p1, p2=p2, limits=limits)
        assert np.amin(surface.fractalsurface) == pytest.approx(float(expected_range[0]))
        assert np.amax(surface.fractalsurface) == pytest.approx(float(expected_range[1]))


class TestAddSurfaceRoughnessAttachment:
    def test_the_surface_is_attached_to_the_volume(self, boxed_grid):
        surface = roughen(boxed_grid)
        assert volume_of(boxed_grid).fractalsurfaces == [surface]

    def test_surface_attributes_are_populated(self, boxed_grid):
        surface = roughen(boxed_grid)
        assert surface.dimension == 1.5
        assert surface.seed == 7
        assert surface.operatingonID == "my_box"
        assert np.array_equal(surface.weighting, [1.0, 1.0])

    def test_surface_bounds_are_the_discretised_plane(self, boxed_grid):
        surface = roughen(boxed_grid)
        assert np.array_equal(surface.start, [2, 2, 10])
        assert np.array_equal(surface.stop, [10, 10, 10])

    def test_no_grid_arrays_are_touched(self, boxed_grid):
        roughen(boxed_grid)
        assert not boxed_grid.solid.any()
        assert not boxed_grid.rigidE.any()
        assert not boxed_grid.ID.any()

    def test_two_different_faces_can_be_roughened(self, boxed_grid):
        roughen(boxed_grid)
        roughen(
            boxed_grid,
            p1=(LOW, LOW, LOW),
            p2=(HIGH, HIGH, LOW),
            limits=(0.000, 0.004),
        )
        assert [s.surfaceID for s in volume_of(boxed_grid).fractalsurfaces] == [
            "zplus",
            "zminus",
        ]

    def test_missing_seed_leaves_the_surface_unseeded(self, boxed_grid):
        kwargs = {k: v for k, v in ROUGHNESS_KWARGS.items() if k != "seed"}
        AddSurfaceRoughness(**kwargs).build(boxed_grid)
        assert volume_of(boxed_grid).fractalsurfaces[0].seed is None

    def test_the_height_map_is_reproducible(self, fractal_grid):
        maps = []
        for _ in range(2):
            g = fractal_grid()
            add_mixing_model(g)
            make_boxed(g)
            maps.append(roughen(g).fractalsurface.copy())
        assert np.array_equal(*maps)


class TestAddSurfaceRoughnessValidation:
    @pytest.mark.parametrize(
        "missing", ["p1", "p2", "frac_dim", "weighting", "limits", "fractal_box_id"]
    )
    def test_missing_parameters_raise(self, boxed_grid, missing):
        kwargs = {k: v for k, v in ROUGHNESS_KWARGS.items() if k != missing}
        with pytest.raises(KeyError):
            AddSurfaceRoughness(**kwargs).build(boxed_grid)

    def test_unknown_fractal_box_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            roughen(boxed_grid, fractal_box_id="nonexistent")

    def test_negative_fractal_dimension_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            roughen(boxed_grid, frac_dim=-1.0)

    @pytest.mark.parametrize("weighting", [(-1.0, 1.0), (1.0, -1.0)])
    def test_negative_weighting_raises(self, boxed_grid, weighting):
        with pytest.raises(ValueError):
            roughen(boxed_grid, weighting=weighting)

    def test_a_volume_rather_than_a_plane_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            roughen(boxed_grid, p1=(LOW, LOW, LOW), p2=(HIGH, HIGH, HIGH))

    def test_a_line_rather_than_a_plane_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            roughen(boxed_grid, p1=(LOW, LOW, HIGH), p2=(HIGH, LOW, HIGH))

    def test_an_internal_plane_raises(self, boxed_grid):
        # A plane through the middle of the box is not one of its faces.
        with pytest.raises(ValueError):
            roughen(
                boxed_grid,
                p1=(LOW, LOW, 0.006),
                p2=(HIGH, HIGH, 0.006),
                limits=(0.005, 0.007),
            )

    def test_roughness_below_the_box_raises(self, boxed_grid):
        # On the z+ face the lower limit must not dip below the box.
        with pytest.raises(ValueError):
            roughen(boxed_grid, limits=(0.001, 0.013))

    def test_roughness_above_the_box_raises(self, boxed_grid):
        # On the z- face the upper limit must not rise above the box.
        with pytest.raises(ValueError):
            roughen(
                boxed_grid,
                p1=(LOW, LOW, LOW),
                p2=(HIGH, HIGH, LOW),
                limits=(0.000, 0.012),
            )

    def test_roughness_outside_the_model_domain_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            roughen(boxed_grid, limits=(0.009, 0.020))

    def test_roughening_the_same_face_twice_raises(self, boxed_grid):
        roughen(boxed_grid)
        with pytest.raises(ValueError):
            roughen(boxed_grid)


class TestAddSurfaceWater:
    def test_the_fill_depth_is_recorded_on_the_surface(self, boxed_grid):
        surface = roughen(boxed_grid)
        AddSurfaceWater(**WATER_KWARGS).build(boxed_grid)
        assert surface.filldepth == 11

    def test_water_is_created_as_a_material(self, boxed_grid):
        roughen(boxed_grid)
        AddSurfaceWater(**WATER_KWARGS).build(boxed_grid)
        assert any(m.ID == "water" for m in boxed_grid.materials)

    def test_water_is_only_created_once(self, boxed_grid):
        roughen(boxed_grid)
        roughen(boxed_grid, p1=(LOW, LOW, LOW), p2=(HIGH, HIGH, LOW), limits=(0.000, 0.004))
        AddSurfaceWater(**WATER_KWARGS).build(boxed_grid)
        AddSurfaceWater(
            p1=(LOW, LOW, LOW),
            p2=(HIGH, HIGH, LOW),
            fractal_box_id="my_box",
            depth=0.002,
        ).build(boxed_grid)
        assert sum(m.ID == "water" for m in boxed_grid.materials) == 1

    def test_a_debye_pole_is_registered_for_water(self, boxed_grid, fractal_config):
        roughen(boxed_grid)
        AddSurfaceWater(**WATER_KWARGS).build(boxed_grid)
        assert fractal_config.model_config.materials["maxpoles"] == 1

    def test_no_grid_arrays_are_touched(self, boxed_grid):
        roughen(boxed_grid)
        AddSurfaceWater(**WATER_KWARGS).build(boxed_grid)
        assert not boxed_grid.solid.any()

    @pytest.mark.parametrize("missing", ["p1", "p2", "fractal_box_id", "depth"])
    def test_missing_parameters_raise(self, boxed_grid, missing):
        roughen(boxed_grid)
        kwargs = {k: v for k, v in WATER_KWARGS.items() if k != missing}
        with pytest.raises(KeyError):
            AddSurfaceWater(**kwargs).build(boxed_grid)

    def test_unknown_fractal_box_raises(self, boxed_grid):
        roughen(boxed_grid)
        with pytest.raises(ValueError):
            AddSurfaceWater(**{**WATER_KWARGS, "fractal_box_id": "nonexistent"}).build(boxed_grid)

    @pytest.mark.parametrize("depth", [0.0, -0.001])
    def test_non_positive_depth_raises(self, boxed_grid, depth):
        roughen(boxed_grid)
        with pytest.raises(ValueError):
            AddSurfaceWater(**{**WATER_KWARGS, "depth": depth}).build(boxed_grid)

    def test_water_on_a_face_with_no_roughness_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            AddSurfaceWater(**WATER_KWARGS).build(boxed_grid)

    def test_a_fill_depth_outside_the_roughness_range_raises(self, boxed_grid):
        # The roughness runs from cell 9 to cell 13; water at cell 5 has
        # no rough surface to sit in.
        roughen(boxed_grid)
        with pytest.raises(ValueError):
            AddSurfaceWater(**{**WATER_KWARGS, "depth": 0.005}).build(boxed_grid)

    def test_a_volume_rather_than_a_plane_raises(self, boxed_grid):
        roughen(boxed_grid)
        with pytest.raises(ValueError):
            AddSurfaceWater(
                **{**WATER_KWARGS, "p1": (LOW, LOW, LOW), "p2": (HIGH, HIGH, HIGH)}
            ).build(boxed_grid)

    def test_an_internal_plane_raises(self, boxed_grid):
        roughen(boxed_grid)
        with pytest.raises(ValueError):
            AddSurfaceWater(
                **{**WATER_KWARGS, "p1": (LOW, LOW, 0.006), "p2": (HIGH, HIGH, 0.006)}
            ).build(boxed_grid)

    def test_too_large_a_time_step_for_water_raises(self, boxed_grid):
        # Water's Debye relaxation time must be resolvable by the model.
        roughen(boxed_grid)
        boxed_grid.dt = 1e-10
        with pytest.raises(ValueError):
            AddSurfaceWater(**WATER_KWARGS).build(boxed_grid)


class TestAddGrassBuild:
    def test_the_surface_is_marked_as_grass(self, boxed_grid):
        AddGrass(**GRASS_KWARGS).build(boxed_grid)
        surface = volume_of(boxed_grid).fractalsurfaces[0]
        assert surface.ID == "grass"
        assert surface.surfaceID == "zplus"

    def test_a_grass_object_carries_the_blade_count(self, boxed_grid):
        AddGrass(**GRASS_KWARGS).build(boxed_grid)
        surface = volume_of(boxed_grid).fractalsurfaces[0]
        assert len(surface.grass) == 1
        assert surface.grass[0].numblades == 10

    def test_the_fractal_range_spans_the_blade_heights(self, boxed_grid):
        AddGrass(**GRASS_KWARGS).build(boxed_grid)
        assert volume_of(boxed_grid).fractalsurfaces[0].fractalrange == (11, 14)

    def test_blade_heights_are_sparse_and_within_range(self, boxed_grid):
        # The height-map becomes a probability distribution, then discrete
        # blade heights: zero where there is no blade, a height in the
        # requested range (both limits inclusive) where there is one.
        AddGrass(**GRASS_KWARGS).build(boxed_grid)
        heights = volume_of(boxed_grid).fractalsurfaces[0].fractalsurface
        assert heights.shape == (8, 8)
        planted = heights[heights > 0]
        assert planted.size > 0
        assert np.all(planted >= 11)
        assert np.all(planted <= 14)
        # The upper limit itself is drawable. With the previous half-open
        # randint no blade could ever reach it.
        assert 14 in planted

    def test_grass_is_created_as_a_material(self, boxed_grid):
        AddGrass(**GRASS_KWARGS).build(boxed_grid)
        assert any(m.ID == "grass" for m in boxed_grid.materials)

    def test_a_debye_pole_is_registered_for_grass(self, boxed_grid, fractal_config):
        AddGrass(**GRASS_KWARGS).build(boxed_grid)
        assert fractal_config.model_config.materials["maxpoles"] == 1

    def test_the_surface_is_attached_to_the_volume(self, boxed_grid):
        AddGrass(**GRASS_KWARGS).build(boxed_grid)
        assert len(volume_of(boxed_grid).fractalsurfaces) == 1

    def test_no_grid_arrays_are_touched(self, boxed_grid):
        AddGrass(**GRASS_KWARGS).build(boxed_grid)
        assert not boxed_grid.solid.any()

    def test_the_result_is_reproducible(self, fractal_grid):
        heights = []
        for _ in range(2):
            g = fractal_grid()
            add_mixing_model(g)
            make_boxed(g)
            AddGrass(**GRASS_KWARGS).build(g)
            heights.append(g.fractalvolumes[0].fractalsurfaces[0].fractalsurface.copy())
        assert np.array_equal(*heights)


class TestAddGrassBladeLocations:
    """Blades are placed by drawing from the cumulative probabilities of the
    surface cells. In single precision the last cumulative probability is not
    exactly one, so a draw can lie above it.
    """

    SIDE = 0.1

    def plant(self, grid, seed, n_blades=5000):
        """Plant blades on the full 100 x 100 cell top face of a box."""
        add_mixing_model(grid)
        FractalBox(
            p1=(0, 0, 0),
            p2=(self.SIDE, self.SIDE, HIGH),
            frac_dim=1.5,
            weighting=(1.0, 1.0, 1.0),
            n_materials=4,
            mixing_model_id="soil",
            id="my_box",
            seed=42,
        ).build(grid)
        kwargs = {
            **GRASS_KWARGS,
            "p1": (0, 0, HIGH),
            "p2": (self.SIDE, self.SIDE, HIGH),
            "n_blades": n_blades,
            "seed": seed,
        }
        AddGrass(**kwargs).build(grid)
        return volume_of(grid).fractalsurfaces[0].fractalsurface

    # With these seeds, at least one of the 5000 draws is above the last single
    # precision cumulative probability.
    @pytest.mark.parametrize("seed", [73, 186])
    def test_single_precision_rounding_does_not_overrun_the_surface(
        self, fractal_grid, fractal_config, seed
    ):
        fractal_config.sim_config.dtypes["float_or_double"] = np.float32
        heights = self.plant(fractal_grid(nx=100, ny=100, nz=16), seed)
        assert heights.shape == (100, 100)
        assert 0 < np.count_nonzero(heights) <= 5000

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_the_largest_draw_stays_on_the_surface(
        self, fractal_grid, fractal_config, monkeypatch, dtype
    ):
        class LargestDraws(np.random.RandomState):
            def random_sample(self, size=None):
                return np.full(size, np.nextafter(1.0, 0.0))

        monkeypatch.setattr(np.random, "RandomState", LargestDraws)
        fractal_config.sim_config.dtypes["float_or_double"] = dtype
        for seed in range(5):
            heights = self.plant(fractal_grid(nx=100, ny=100, nz=16), seed, n_blades=1)
            assert np.count_nonzero(heights) == 1


class TestAddGrassValidation:
    @pytest.mark.parametrize(
        "missing", ["p1", "p2", "fractal_box_id", "frac_dim", "limits", "n_blades"]
    )
    def test_missing_parameters_raise(self, boxed_grid, missing):
        kwargs = {k: v for k, v in GRASS_KWARGS.items() if k != missing}
        with pytest.raises(KeyError):
            AddGrass(**kwargs).build(boxed_grid)

    def test_unknown_fractal_box_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            AddGrass(**{**GRASS_KWARGS, "fractal_box_id": "nonexistent"}).build(boxed_grid)

    def test_negative_fractal_dimension_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            AddGrass(**{**GRASS_KWARGS, "frac_dim": -1.0}).build(boxed_grid)

    @pytest.mark.parametrize("limits", [(-0.001, 0.014), (0.011, -0.014)])
    def test_negative_blade_heights_raise(self, boxed_grid, limits):
        with pytest.raises(ValueError):
            AddGrass(**{**GRASS_KWARGS, "limits": limits}).build(boxed_grid)

    # The box face sits at cell 10 (HIGH = 0.010), so any upper limit that
    # discretises to 10 or below leaves no room for a blade.
    @pytest.mark.parametrize("limits", [(0.005, 0.010), (0.005, 0.009)])
    def test_an_upper_limit_at_or_below_the_box_face_raises(self, boxed_grid, limits):
        # Every drawn top would land inside the box and fill no cells.
        with pytest.raises(ValueError, match="contains no blade height"):
            AddGrass(**{**GRASS_KWARGS, "limits": limits}).build(boxed_grid)

    def test_a_sub_cell_height_range_builds_at_one_height(self, boxed_grid):
        # Both limits discretise to cell 13. This used to crash inside
        # randint with "low >= high"; now every blade takes that single
        # height.
        AddGrass(**{**GRASS_KWARGS, "limits": (0.0126, 0.0134)}).build(boxed_grid)
        heights = volume_of(boxed_grid).fractalsurfaces[0].fractalsurface
        planted = heights[heights > 0]
        assert planted.size > 0
        assert np.all(planted == 13)

    @pytest.mark.parametrize(
        "p1, p2",
        [
            ((LOW, LOW, LOW), (HIGH, HIGH, LOW)),  # z-
            ((LOW, LOW, LOW), (LOW, HIGH, HIGH)),  # x-
            ((LOW, LOW, LOW), (HIGH, LOW, HIGH)),  # y-
        ],
    )
    def test_grass_on_a_negative_facing_surface_raises(self, boxed_grid, p1, p2):
        with pytest.raises(ValueError):
            AddGrass(**{**GRASS_KWARGS, "p1": p1, "p2": p2}).build(boxed_grid)

    def test_an_internal_plane_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            AddGrass(**{**GRASS_KWARGS, "p1": (LOW, LOW, 0.006), "p2": (HIGH, HIGH, 0.006)}).build(
                boxed_grid
            )

    def test_a_volume_rather_than_a_plane_raises(self, boxed_grid):
        with pytest.raises(ValueError):
            AddGrass(**{**GRASS_KWARGS, "p1": (LOW, LOW, LOW), "p2": (HIGH, HIGH, HIGH)}).build(
                boxed_grid
            )

    def test_more_blades_than_surface_cells_raises(self, boxed_grid):
        # The 8 x 8 face has room for 64 blades.
        with pytest.raises(ValueError):
            AddGrass(**{**GRASS_KWARGS, "n_blades": 100}).build(boxed_grid)

    # AddGrass also guards the model time step against grass's Debye
    # relaxation time (add_grass.py:236-242), but that check sits *after*
    # the blade-height assignment that NumPy 2 rejects, so it cannot be
    # reached from a test today. See TestAddGrassBuild. The equivalent
    # water guard is covered in TestAddSurfaceWater.


pytestmark = pytest.mark.unit
