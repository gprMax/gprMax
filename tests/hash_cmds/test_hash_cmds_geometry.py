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

"""Tests for ``gprMax.hash_cmds_geometry.process_geometrycmds``.

The geometry dispatcher walks a list of raw command strings (preserved in
their original input order) and ``split()``-tokenises each one. A trailing
colon is part of ``tmp[0]`` (``"#box:"``, not ``"#box"``). Per shape it
validates arity and constructs the matching ``GeometryUserObject``.

Tests drive the dispatcher with hand-built lists — no file I/O, no globals.
"""

import numpy as np
import pytest

from gprMax.hash_cmds_geometry import process_geometrycmds
from gprMax.user_objects.cmds_geometry.add_grass import AddGrass
from gprMax.user_objects.cmds_geometry.add_surface_roughness import AddSurfaceRoughness
from gprMax.user_objects.cmds_geometry.add_surface_water import AddSurfaceWater
from gprMax.user_objects.cmds_geometry.box import Box
from gprMax.user_objects.cmds_geometry.cone import Cone
from gprMax.user_objects.cmds_geometry.cylinder import Cylinder
from gprMax.user_objects.cmds_geometry.cylindrical_sector import CylindricalSector
from gprMax.user_objects.cmds_geometry.edge import Edge
from gprMax.user_objects.cmds_geometry.ellipsoid import Ellipsoid
from gprMax.user_objects.cmds_geometry.fractal_box import FractalBox
from gprMax.user_objects.cmds_geometry.helix import Helix
from gprMax.user_objects.cmds_geometry.plate import Plate
from gprMax.user_objects.cmds_geometry.sphere import Sphere
from gprMax.user_objects.cmds_geometry.triangle import Triangle

# ---------------------------------------------------------------------------
# Sanity: empty input
# ---------------------------------------------------------------------------


class TestEmptyDispatch:
    def test_empty_list_yields_empty_list(self):
        assert process_geometrycmds([]) == []


# ---------------------------------------------------------------------------
# Geometry objects read
# ---------------------------------------------------------------------------


class TestGeometryObjectsRead:
    def test_six_token_form(self):
        from gprMax.user_objects.cmds_geometry.geometry_objects_read import GeometryObjectsRead

        objs = process_geometrycmds(["#geometry_objects_read: 0 0 0 geo.h5 materials"])
        gor = objs[0]
        assert isinstance(gor, GeometryObjectsRead)
        assert gor.kwargs["p1"] == (0.0, 0.0, 0.0)
        assert gor.kwargs["geofile"] == "geo.h5"
        assert gor.kwargs["material_database"] == "materials"
        assert gor.kwargs["averaging"] == "n"

    @pytest.mark.parametrize("suffix", ("txt", "TXT"))
    def test_text_materials_require_explicit_conversion(self, suffix):
        with pytest.raises(ValueError, match="convert-geometry geo.h5"):
            process_geometrycmds([f"#geometry_objects_read: 0 0 0 geo.h5 mat.{suffix}"])

    def test_optional_averaging_flag(self):
        from gprMax.user_objects.cmds_geometry.geometry_objects_read import GeometryObjectsRead

        objs = process_geometrycmds(["#geometry_objects_read: 0 0 0 geo.h5 tissues y"])
        gor = objs[0]
        assert isinstance(gor, GeometryObjectsRead)
        assert gor.kwargs["material_database"] == "tissues"
        assert gor.kwargs["averaging"] == "y"

    def test_invalid_averaging_flag_rejected(self):
        with pytest.raises(ValueError, match="averaging flag"):
            process_geometrycmds(["#geometry_objects_read: 0 0 0 geo.h5 tissues maybe"])

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError):
            process_geometrycmds(["#geometry_objects_read: 0 0 0 geo.bin"])


# ---------------------------------------------------------------------------
# Edge
# ---------------------------------------------------------------------------


class TestEdge:
    def test_eight_token_form(self):
        objs = process_geometrycmds(["#edge: 0 0 0 0.1 0.2 0.3 wire"])
        edge = objs[0]
        assert isinstance(edge, Edge)
        assert edge.kwargs["p1"] == (0.0, 0.0, 0.0)
        assert edge.kwargs["p2"] == (0.1, 0.2, 0.3)
        assert edge.kwargs["material_id"] == "wire"

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError, match="requires exactly seven parameters"):
            process_geometrycmds(["#edge: 0 0 0 0.1 0.2 0.3"])


# ---------------------------------------------------------------------------
# Plate (isotropic / anisotropic)
# ---------------------------------------------------------------------------


class TestPlate:
    def test_eight_token_isotropic(self):
        objs = process_geometrycmds(["#plate: 0 0 0 0.1 0.1 0 m1"])
        plate = objs[0]
        assert isinstance(plate, Plate)
        assert plate.kwargs["material_id"] == "m1"

    def test_nine_token_anisotropic(self):
        objs = process_geometrycmds(["#plate: 0 0 0 0.1 0.1 0 m1 m2"])
        plate = objs[0]
        assert plate.kwargs["material_ids"] == ["m1", "m2"]

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError, match="requires at least seven parameters"):
            process_geometrycmds(["#plate: 0 0 0 0.1 0.1"])


# ---------------------------------------------------------------------------
# Triangle (3 isotropic widths + anisotropic)
# ---------------------------------------------------------------------------


class TestTriangle:
    def test_twelve_token_isotropic_no_averaging(self):
        objs = process_geometrycmds(["#triangle: 0 0 0 1 0 0 0 1 0 0.01 m1"])
        tri = objs[0]
        assert isinstance(tri, Triangle)
        assert tri.kwargs["thickness"] == 0.01
        assert tri.kwargs["material_id"] == "m1"

    def test_thirteen_token_isotropic_with_averaging(self):
        objs = process_geometrycmds(["#triangle: 0 0 0 1 0 0 0 1 0 0.01 m1 y"])
        assert objs[0].kwargs["averaging"] == "y"

    def test_fourteen_token_anisotropic(self):
        objs = process_geometrycmds(["#triangle: 0 0 0 1 0 0 0 1 0 0.01 mx my mz"])
        assert objs[0].kwargs["material_ids"] == ["mx", "my", "mz"]

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError, match="requires at least eleven parameters"):
            process_geometrycmds(["#triangle: 0 0 0 1 0 0 0 1 0 0.01"])


# ---------------------------------------------------------------------------
# Box (8 / 9 / 10)
# ---------------------------------------------------------------------------


class TestBox:
    def test_eight_token_isotropic(self):
        objs = process_geometrycmds(["#box: 0 0 0 0.1 0.1 0.1 m1"])
        box = objs[0]
        assert isinstance(box, Box)
        assert box.kwargs["p1"] == (0.0, 0.0, 0.0)
        assert box.kwargs["p2"] == (0.1, 0.1, 0.1)
        assert box.kwargs["material_id"] == "m1"

    def test_nine_token_isotropic_with_averaging(self):
        objs = process_geometrycmds(["#box: 0 0 0 0.1 0.1 0.1 m1 n"])
        assert objs[0].kwargs["averaging"] == "n"

    def test_ten_token_anisotropic(self):
        objs = process_geometrycmds(["#box: 0 0 0 0.1 0.1 0.1 mx my mz"])
        assert objs[0].kwargs["material_ids"] == ["mx", "my", "mz"]

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError, match="requires at least seven parameters"):
            process_geometrycmds(["#box: 0 0 0 0.1 0.1 0.1"])

    def test_too_many_tokens_rejected(self):
        with pytest.raises(ValueError, match="too many parameters have been given"):
            process_geometrycmds(["#box: 0 0 0 0.1 0.1 0.1 mx my mz extra"])

    def test_trailing_positional_tag_is_unambiguous_and_preserves_averaging(self):
        box = process_geometrycmds(["#box: 0 0 0 0.1 0.1 0.1 m1 n housing"])[0]
        assert box.kwargs["averaging"] == "n"
        assert box.kwargs["tag"] == "housing"

    def test_extra_string_without_explicit_smoothing_retains_legacy_interpretation(self):
        box = process_geometrycmds(["#box: 0 0 0 0.1 0.1 0.1 m1 housing"])[0]
        assert box.kwargs["averaging"] == "housing"
        assert box.kwargs.get("tag") is None


# ---------------------------------------------------------------------------
# Cylinder (9 / 10 / 11)
# ---------------------------------------------------------------------------


class TestCylinder:
    def test_nine_token_isotropic(self):
        objs = process_geometrycmds(["#cylinder: 0 0 0 0.1 0.1 0.1 0.05 m1"])
        cyl = objs[0]
        assert isinstance(cyl, Cylinder)
        assert cyl.kwargs["r"] == 0.05
        assert cyl.kwargs["material_id"] == "m1"

    def test_ten_token_isotropic_with_averaging(self):
        objs = process_geometrycmds(["#cylinder: 0 0 0 0.1 0.1 0.1 0.05 m1 y"])
        assert objs[0].kwargs["averaging"] == "y"

    def test_eleven_token_anisotropic(self):
        objs = process_geometrycmds(["#cylinder: 0 0 0 0.1 0.1 0.1 0.05 mx my mz"])
        assert objs[0].kwargs["material_ids"] == ["mx", "my", "mz"]

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError, match="requires at least eight parameters"):
            process_geometrycmds(["#cylinder: 0 0 0 0.1 0.1 0.1 0.05"])


# ---------------------------------------------------------------------------
# Cone (10 / 11 / 12)
# ---------------------------------------------------------------------------


class TestCone:
    def test_ten_token_isotropic(self):
        objs = process_geometrycmds(["#cone: 0 0 0 0.1 0.1 0.1 0.05 0.02 m1"])
        cone = objs[0]
        assert isinstance(cone, Cone)
        assert cone.kwargs["r1"] == 0.05
        assert cone.kwargs["r2"] == 0.02
        assert cone.kwargs["material_id"] == "m1"

    def test_eleven_token_isotropic_with_averaging(self):
        objs = process_geometrycmds(["#cone: 0 0 0 0.1 0.1 0.1 0.05 0.02 m1 n"])
        assert objs[0].kwargs["averaging"] == "n"

    def test_twelve_token_anisotropic(self):
        objs = process_geometrycmds(["#cone: 0 0 0 0.1 0.1 0.1 0.05 0.02 mx my mz"])
        assert objs[0].kwargs["material_ids"] == ["mx", "my", "mz"]

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError, match="requires at least nine parameters"):
            process_geometrycmds(["#cone: 0 0 0 0.1 0.1 0.1 0.05 0.02"])


# ---------------------------------------------------------------------------
# Cylindrical sector (10 / 11 / 12)
# ---------------------------------------------------------------------------


class TestCylindricalSector:
    def test_ten_token_isotropic(self):
        objs = process_geometrycmds(["#cylindrical_sector: X 0.1 0.1 0 0.1 0.05 0 90 m1"])
        sec = objs[0]
        assert isinstance(sec, CylindricalSector)
        # axis is lowercased
        assert sec.kwargs["normal"] == "x"
        assert sec.kwargs["material_id"] == "m1"

    def test_eleven_token_isotropic_with_averaging(self):
        objs = process_geometrycmds(["#cylindrical_sector: x 0.1 0.1 0 0.1 0.05 0 90 m1 y"])
        assert objs[0].kwargs["averaging"] == "y"

    def test_twelve_token_anisotropic(self):
        objs = process_geometrycmds(["#cylindrical_sector: x 0.1 0.1 0 0.1 0.05 0 90 mx my mz"])
        assert objs[0].kwargs["material_ids"] == ["mx", "my", "mz"]

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError, match="requires at least nine parameters"):
            process_geometrycmds(["#cylindrical_sector: x 0.1 0.1 0 0.1 0.05 0 90"])


# ---------------------------------------------------------------------------
# Sphere (6 / 7 / 8) — anisotropic branch is buggy (see tripwire below)
# ---------------------------------------------------------------------------


class TestSphere:
    def test_six_token_isotropic(self):
        objs = process_geometrycmds(["#sphere: 0.05 0.05 0.05 0.02 m1"])
        sphere = objs[0]
        assert isinstance(sphere, Sphere)
        assert sphere.kwargs["material_id"] == "m1"

    def test_seven_token_isotropic_with_averaging(self):
        objs = process_geometrycmds(["#sphere: 0.05 0.05 0.05 0.02 m1 y"])
        assert objs[0].kwargs["averaging"] == "y"

    def test_too_few_tokens_rejected(self):
        with pytest.raises(ValueError, match="requires at least five parameters"):
            process_geometrycmds(["#sphere: 0.05 0.05 0.05 0.02"])

    def test_too_many_tokens_rejected(self):
        # 9 tokens: longer than any valid form
        with pytest.raises(ValueError, match="too many parameters have been given"):
            process_geometrycmds(["#sphere: 0.05 0.05 0.05 0.02 mx my mz extra"])


class TestSphereAnisotropicMaterials:
    def test_anisotropic_branch_uses_plural_material_ids(self):
        objs = process_geometrycmds(["#sphere: 0 0 0 0.02 mx my mz"])
        sphere = objs[0]
        assert sphere.kwargs["material_ids"] == ["mx", "my", "mz"]
        assert "material_id" not in sphere.kwargs


# ---------------------------------------------------------------------------
# Ellipsoid — duplicate elif clauses make the anisotropic branch dead code
# ---------------------------------------------------------------------------


class TestEllipsoid:
    def test_eight_token_treated_as_isotropic(self):
        objs = process_geometrycmds(["#ellipsoid: 0 0 0 0.1 0.1 0.1 m1"])
        ell = objs[0]
        assert isinstance(ell, Ellipsoid)
        assert ell.kwargs["material_id"] == "m1"

    def test_nine_token_with_averaging(self):
        objs = process_geometrycmds(["#ellipsoid: 0 0 0 0.1 0.1 0.1 m1 y"])
        assert objs[0].kwargs["averaging"] == "y"

    def test_too_few_tokens_rejected(self):
        with pytest.raises(ValueError, match="requires at least seven parameters"):
            process_geometrycmds(["#ellipsoid: 0 0 0 0.1 0.1 0.1"])


class TestEllipsoidAnisotropicDeadCodeBug:
    """Bug tripwire: ``hash_cmds_geometry.py:349``.

    ``#ellipsoid`` lists branches in the order:

    * ``len == 8`` → isotropic (no averaging)
    * ``len == 9`` → isotropic with averaging
    * ``len == 8`` → *anisotropic* — duplicate condition, never reached
    * ``else``    → ``ValueError``

    So passing an 8-token line always lands on the first branch (a single
    ``material_id`` string) regardless of whether the user intended three
    anisotropic materials. There is no way to invoke the anisotropic
    branch through this dispatcher.

    Pin the current behaviour: 8 tokens → ``material_id`` is a string
    (the last token); ``material_ids`` is never populated.
    """

    def test_8_tokens_route_to_isotropic_not_anisotropic(self):
        # An 8-token input where the user *wanted* anisotropy: the
        # last three tokens read like material names, but only the
        # final one is taken as ``material_id`` (a string).
        objs = process_geometrycmds(["#ellipsoid: 0 0 0 0.1 0.1 0.1 mz"])
        ell = objs[0]
        assert ell.kwargs["material_id"] == "mz"
        assert isinstance(ell.kwargs["material_id"], str)
        assert "material_ids" not in ell.kwargs


# ---------------------------------------------------------------------------
# Fractal box and modifiers
# ---------------------------------------------------------------------------


class TestFractalBox:
    def test_fourteen_token_minimal(self):
        objs = process_geometrycmds(["#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1"])
        fb = objs[0]
        assert isinstance(fb, FractalBox)
        assert fb.kwargs["frac_dim"] == 1.5
        assert fb.kwargs["mixing_model_id"] == "mix"
        assert fb.kwargs["id"] == "fb1"
        np.testing.assert_array_equal(fb.kwargs["weighting"], np.array([1.0, 1.0, 1.0]))

    def test_fifteen_token_with_seed(self):
        objs = process_geometrycmds(["#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1 42"])
        # Seed is included
        assert "seed" in objs[0].kwargs

    def test_sixteen_token_with_seed_and_averaging(self):
        objs = process_geometrycmds(["#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1 42 y"])
        assert objs[0].kwargs["averaging"] == "y"

    def test_positional_tag_after_seed_and_averaging(self):
        objs = process_geometrycmds(
            ["#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1 42 y soil_layer"]
        )
        assert objs[0].kwargs["averaging"] == "y"
        assert objs[0].kwargs["tag"] == "soil_layer"

    def test_too_few_tokens_rejected(self):
        with pytest.raises(ValueError, match="requires 13 to 16 parameters"):
            process_geometrycmds(["#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix"])


class TestFractalBoxSeedType:
    def test_fractal_box_seed_stored_as_integer(self):
        objs = process_geometrycmds(["#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1 42"])
        assert isinstance(objs[0].kwargs["seed"], int)
        assert objs[0].kwargs["seed"] == 42


class TestFractalBoxModifiers:
    """Modifier commands (#add_surface_roughness, #add_surface_water,
    #add_grass) are only processed *inside* a matching #fractal_box branch.
    The inner loop iterates all geometry commands and accepts only those
    whose fractal_box_id matches the current ID.
    """

    def test_surface_roughness_attached_to_fractal_box(self):
        geometry = [
            "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
            "#add_surface_roughness: 0 0.1 0 0.1 0.1 0.1 1.5 1 1 0 0.01 fb1 7",
        ]
        objs = process_geometrycmds(geometry)
        types = [type(o) for o in objs]
        # FractalBox parsed first, modifier scanned and appended afterwards
        assert types == [FractalBox, AddSurfaceRoughness]

    def test_surface_water_attached_to_fractal_box(self):
        geometry = [
            "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
            "#add_surface_water: 0 0.1 0 0.1 0.1 0.1 0.005 fb1",
        ]
        objs = process_geometrycmds(geometry)
        assert any(isinstance(o, AddSurfaceWater) for o in objs)

    def test_grass_attached_to_fractal_box(self):
        geometry = [
            "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
            "#add_grass: 0 0.1 0 0.1 0.1 0.1 1.5 0.001 0.01 50 fb1",
        ]
        objs = process_geometrycmds(geometry)
        assert any(isinstance(o, AddGrass) for o in objs)

    def test_modifier_with_mismatched_id_rejected(self):
        geometry = [
            "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
            "#add_surface_roughness: 0 0.1 0 0.1 0.1 0.1 1.5 1 1 0 0.01 fb_other 7",
        ]
        with pytest.raises(ValueError, match="cannot find #fractal_box"):
            process_geometrycmds(geometry)

    def test_modifier_without_parent_fractal_box_rejected(self):
        geometry = [
            "#add_surface_roughness: 0 0.1 0 0.1 0.1 0.1 1.5 1 1 0 0.01 fb1 7",
        ]
        with pytest.raises(ValueError, match="cannot find #fractal_box"):
            process_geometrycmds(geometry)


class TestFractalBoxModifierArity:
    def test_surface_roughness_wrong_arity_rejected(self):
        geometry = [
            "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
            "#add_surface_roughness: 0 0.1 0 0.1 0.1 0.1 1.5 1 1 0 0.01",
        ]
        with pytest.raises(ValueError, match=r"requires exactly 12 or 13 parameter\(s\)"):
            process_geometrycmds(geometry)

    def test_surface_water_wrong_arity_rejected(self):
        geometry = [
            "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
            "#add_surface_water: 0 0.1 0 0.1 0.1 0.1 0.005",
        ]
        with pytest.raises(ValueError, match=r"requires exactly 8 parameter\(s\)"):
            process_geometrycmds(geometry)

    def test_grass_wrong_arity_rejected(self):
        geometry = [
            "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
            "#add_grass: 0 0.1 0 0.1 0.1 0.1 1.5 0.001 0.01 50",
        ]
        with pytest.raises(ValueError, match=r"requires exactly 11 or 12 parameter\(s\)"):
            process_geometrycmds(geometry)


# ---------------------------------------------------------------------------
# Helix
# ---------------------------------------------------------------------------


class TestHelix:
    BASE = "0.01 0.01 0.002 0.01 0.01 0.03 0.006 0.004 1.5 0.002"

    def test_thirteen_token_isotropic(self):
        objs = process_geometrycmds([f"#helix: {self.BASE} r pec"])
        helix = objs[0]
        assert isinstance(helix, Helix)
        assert helix.kwargs["p1"] == (0.01, 0.01, 0.002)
        assert helix.kwargs["p2"] == (0.01, 0.01, 0.03)
        assert helix.kwargs["coil_radius"] == 0.006
        assert helix.kwargs["pitch"] == 0.004
        assert helix.kwargs["turns"] == 1.5
        assert helix.kwargs["wire_radius"] == 0.002
        assert helix.kwargs["handedness"] == "r"
        assert helix.kwargs["material_id"] == "pec"
        assert "averaging" not in helix.kwargs
        assert helix.kwargs["tag"] is None

    def test_fourteen_token_averaging(self):
        objs = process_geometrycmds([f"#helix: {self.BASE} l metal n"])
        helix = objs[0]
        assert isinstance(helix, Helix)
        assert helix.kwargs["handedness"] == "l"
        assert helix.kwargs["material_id"] == "metal"
        assert helix.kwargs["averaging"] == "n"

    def test_fifteen_token_anisotropic(self):
        objs = process_geometrycmds([f"#helix: {self.BASE} r m1 m2 m3"])
        helix = objs[0]
        assert isinstance(helix, Helix)
        assert helix.kwargs["material_ids"] == ["m1", "m2", "m3"]

    def test_fifteen_token_isotropic_tag(self):
        objs = process_geometrycmds([f"#helix: {self.BASE} r metal y wire_tag"])
        helix = objs[0]
        assert isinstance(helix, Helix)
        assert helix.kwargs["material_id"] == "metal"
        assert helix.kwargs["averaging"] == "y"
        assert helix.kwargs["tag"] == "wire_tag"

    def test_seventeen_token_anisotropic_tag(self):
        objs = process_geometrycmds([f"#helix: {self.BASE} r m1 m2 m3 y wire_tag"])
        helix = objs[0]
        assert isinstance(helix, Helix)
        assert helix.kwargs["material_ids"] == ["m1", "m2", "m3"]
        assert helix.kwargs["tag"] == "wire_tag"

    def test_too_few_tokens_rejected(self):
        with pytest.raises(ValueError, match="requires at least twelve parameters"):
            process_geometrycmds([f"#helix: {self.BASE} r"])

    def test_too_many_tokens_rejected(self):
        with pytest.raises(ValueError, match="too many parameters have been given"):
            process_geometrycmds([f"#helix: {self.BASE} r m1 m2 m3 x"])


# ---------------------------------------------------------------------------
# Unknown commands — outer chain has no else, so they're silently ignored
# ---------------------------------------------------------------------------


class TestUnknownCommandSilentlyDropped:
    """The outer ``for object in geometry`` loop has no final ``else``
    clause. An unrecognised hash command produces no scene object and no
    error — pin this so it's intentional, not a regression.
    """

    def test_unknown_command_yields_nothing(self):
        objs = process_geometrycmds(["#not_a_real_command: 1 2 3"])
        assert objs == []


class TestGeometryHashErrorLogging:
    def test_rejections_logged_at_error_level_without_traceback(self, caplog):
        with caplog.at_level("ERROR", logger="gprMax.hash_cmds_geometry"):
            with pytest.raises(ValueError, match="requires at least seven parameters"):
                process_geometrycmds(["#box: 1 2 3"])

        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.levelname == "ERROR"
        assert record.exc_info is None
        assert "requires at least seven parameters" in record.message


class TestGeometryNumericValidation:
    @pytest.mark.parametrize(
        ("commands", "match"),
        [
            (["#geometry_objects_read: bad 0 0 geo.h5 mat.json"], r"parameter x1 \('bad'\)"),
            (["#edge: 0 bad 0 1 1 1 pec"], r"parameter y1 \('bad'\)"),
            (["#magnetic_edge: 0 0 bad 1 1 1 pmc"], r"parameter z1 \('bad'\)"),
            (["#thin_wire: 0 0 0 1 1 1 bad"], r"parameter radius \('bad'\)"),
            (["#plate: 0 0 0 1 bad 1 pec"], r"parameter y2 \('bad'\)"),
            (["#triangle: 0 0 0 1 0 0 0 1 0 bad pec"], r"parameter thickness \('bad'\)"),
            (["#box: abc 0 0 1 1 1 free_space"], r"parameter x1 \('abc'\)"),
            (["#cylinder: 0 0 0 1 1 1 nope free_space"], r"parameter radius \('nope'\)"),
            (
                ["#helix: 0 0 0 0 0 1 0.01 0.01 bad 0.002 r pec"],
                r"parameter turns \('bad'\)",
            ),
            (["#cone: 0 0 0 1 1 1 bad 0.1 pec"], r"parameter radius1 \('bad'\)"),
            (
                ["#cylindrical_sector: z bad 0.05 0 0.1 0.05 0 90 pec"],
                r"parameter ctr1 \('bad'\)",
            ),
            (["#sphere: 0 0 0 nope free_space"], r"parameter radius \('nope'\)"),
            (["#ellipsoid: 0 0 0 0.1 bad 0.1 free_space"], r"parameter y_radius \('bad'\)"),
            (
                ["#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 bad mix fb1"],
                r"parameter n_materials \('bad'\)",
            ),
            (
                [
                    "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
                    "#add_surface_roughness: 0 0.1 0 0.1 0.1 0.1 bad 1 1 0 0.01 fb1",
                ],
                r"parameter frac_dim \('bad'\)",
            ),
            (
                [
                    "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
                    "#add_surface_water: 0 0.1 0 0.1 0.1 0.1 bad fb1",
                ],
                r"parameter depth \('bad'\)",
            ),
            (
                [
                    "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
                    "#add_grass: 0 0.1 0 0.1 0.1 0.1 1.5 0.001 0.01 fifty fb1",
                ],
                r"parameter n_blades \('fifty'\)",
            ),
            (
                [
                    "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
                    "#add_grass: 0 0.1 0 0.1 0.1 0.1 1.5 0.001 0.01 10.5 fb1",
                ],
                r"parameter n_blades \('10\.5'\)",
            ),
        ],
    )
    def test_non_numeric_parameters_rejected_and_logged(self, commands, match, caplog):
        with caplog.at_level("ERROR", logger="gprMax.hash_cmds_geometry"):
            with pytest.raises(ValueError, match=match):
                process_geometrycmds(commands)

        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == "ERROR"
        assert caplog.records[0].exc_info is None

    @pytest.mark.parametrize(
        ("commands", "match"),
        [
            (["#box: nan 0 0 1 1 1 free_space"], r"parameter x1 must be a non-NaN number"),
            (["#sphere: 0 0 0 nan free_space"], r"parameter radius must be a finite number"),
            (["#sphere: 0 0 0 inf free_space"], r"parameter radius must be a finite number"),
            (
                ["#cylinder: 0 0 0 1 1 1 -inf free_space"],
                r"parameter radius must be a finite number",
            ),
            (["#thin_wire: 0 0 0 1 1 1 inf"], r"parameter radius must be a finite number"),
            (
                ["#cylindrical_sector: z inf 0.05 0 0.1 0.05 0 90 pec"],
                r"parameter ctr1 must be a finite number",
            ),
            (
                ["#cylindrical_sector: z 0.05 0.05 0 nan 0.05 0 90 pec"],
                r"parameter extent2 must be a non-NaN number",
            ),
            (
                ["#fractal_box: 0 0 0 0.1 0.1 0.1 inf 1 1 1 4 mix fb1"],
                r"parameter frac_dim must be a finite number",
            ),
            (
                ["#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 nan mix fb1"],
                r"parameter n_materials",
            ),
            (
                [
                    "#fractal_box: 0 0 0 0.1 0.1 0.1 1.5 1 1 1 4 mix fb1",
                    "#add_surface_water: 0 0.1 0 0.1 0.1 0.1 inf fb1",
                ],
                r"parameter depth must be a finite number",
            ),
        ],
    )
    def test_nan_and_disallowed_inf_rejected(self, commands, match, caplog):
        with caplog.at_level("ERROR", logger="gprMax.hash_cmds_geometry"):
            with pytest.raises(ValueError, match=match):
                process_geometrycmds(commands)

        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == "ERROR"
        assert caplog.records[0].exc_info is None

    def test_2d_inf_extents_remain_allowed(self):
        objs = process_geometrycmds(
            [
                "#box: 0 0 -inf 0.1 0.1 inf free_space",
                "#cylindrical_sector: z 0.05 0.05 0 inf 0.05 0 90 pec",
                "#triangle: 0 0 inf 0.1 0 inf 0 0.1 inf inf pec",
            ]
        )
        assert len(objs) == 3
        assert objs[0].kwargs["p1"] == (0.0, 0.0, float("-inf"))
        assert objs[0].kwargs["p2"] == (0.1, 0.1, float("inf"))
        assert objs[1].kwargs["extent2"] == float("inf")
        assert objs[2].kwargs["thickness"] == float("inf")


pytestmark = pytest.mark.unit
