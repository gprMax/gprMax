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
import math

import numpy as np

from .user_objects.cmds_geometry.add_grass import AddGrass
from .user_objects.cmds_geometry.add_surface_roughness import AddSurfaceRoughness
from .user_objects.cmds_geometry.add_surface_water import AddSurfaceWater
from .user_objects.cmds_geometry.box import Box
from .user_objects.cmds_geometry.cmds_geometry import fractal_seed
from .user_objects.cmds_geometry.cone import Cone
from .user_objects.cmds_geometry.cylinder import Cylinder
from .user_objects.cmds_geometry.cylindrical_sector import CylindricalSector
from .user_objects.cmds_geometry.edge import Edge
from .user_objects.cmds_geometry.ellipsoid import Ellipsoid
from .user_objects.cmds_geometry.fractal_box import FractalBox
from .user_objects.cmds_geometry.helix import Helix
from .user_objects.cmds_geometry.magnetic_edge import MagneticEdge
from .user_objects.cmds_geometry.plate import Plate
from .user_objects.cmds_geometry.sphere import Sphere
from .user_objects.cmds_geometry.thin_wire import ThinWire
from .user_objects.cmds_geometry.triangle import Triangle
from .utilities.utilities import round_value

logger = logging.getLogger(__name__)


def _raise_geometry_error(message):
    logger.error(message)
    raise ValueError(message)


def _parse_float(token, name, command, *, allow_inf=False):
    """Parse a float parameter, rejecting NaN, non-numeric tokens, and disallowed inf."""
    try:
        value = float(token)
    except ValueError:
        _raise_geometry_error(
            f"'{command}' parameter {name} ('{token}') must be a valid floating-point number"
        )
    if math.isnan(value) or (not allow_inf and not math.isfinite(value)):
        kind = "finite" if not allow_inf else "non-NaN"
        _raise_geometry_error(
            f"'{command}' parameter {name} must be a {kind} number, got '{token}'"
        )
    return value


def _parse_point(tokens, start, names, command):
    """Parse a 3D point tuple, allowing +/-inf coordinates used in 2D models."""
    return (
        _parse_float(tokens[start], names[0], command, allow_inf=True),
        _parse_float(tokens[start + 1], names[1], command, allow_inf=True),
        _parse_float(tokens[start + 2], names[2], command, allow_inf=True),
    )


def _parse_int(token, name, command):
    """Parse an integer parameter token with contextual ERROR logging."""
    try:
        return int(token)
    except ValueError:
        _raise_geometry_error(f"'{command}' parameter {name} ('{token}') must be an integer")


def _parse_material_count(token, command):
    """Parse a fractal-box material count via round_value with contextual ERROR logging."""
    try:
        return round_value(token)
    except ValueError:
        _raise_geometry_error(
            f"'{command}' parameter n_materials ('{token}') must be a finite numeric value"
        )


def _validate_fractal_modifier_targets(geometry):
    """Reject malformed or orphaned fractal-surface hash commands.

    Fractal modifiers are constructed while processing their associated
    ``#fractal_box``. Without this preliminary check, a modifier whose box ID
    does not exist (or a malformed modifier when there are no fractal boxes)
    is never visited and is silently discarded.
    """

    tokenised = [command.split() for command in geometry]
    fractal_box_commands = [
        tokens for tokens in tokenised if tokens and tokens[0] == "#fractal_box:"
    ]
    for tokens in fractal_box_commands:
        if len(tokens) not in (14, 15, 16, 17):
            raise ValueError(f"'{' '.join(tokens)}' requires 13 to 16 parameters")
    fractal_box_ids = {tokens[13] for tokens in fractal_box_commands}
    if len(fractal_box_ids) != len(fractal_box_commands):
        raise ValueError("#fractal_box identifiers must be unique")

    modifier_specs = {
        "#add_surface_roughness:": ((13, 14), 12),
        "#add_surface_water:": ((9,), 8),
        "#add_grass:": ((12, 13), 11),
    }

    for tokens in tokenised:
        if not tokens or tokens[0] not in modifier_specs:
            continue
        valid_lengths, target_index = modifier_specs[tokens[0]]
        if len(tokens) not in valid_lengths:
            expected = " or ".join(str(length - 1) for length in valid_lengths)
            raise ValueError(f"'{' '.join(tokens)}' requires exactly {expected} parameter(s)")
        target = tokens[target_index]
        if target not in fractal_box_ids:
            raise ValueError(f"'{tokens[0][:-1]}' cannot find #fractal_box with ID '{target}'")


def process_geometrycmds(geometry):
    """Checks the validity of command parameters, creates instances of classes
        of parameters, and calls functions to directly set arrays solid, rigid
        and ID.

    Args:
        geometry: list of geometry commands in the model.

    Returns:
        scene_objects: list that holds objects in scene.
    """

    _validate_fractal_modifier_targets(geometry)
    scene_objects = []

    for object in geometry:
        tmp = object.split()
        tag = None
        material_tag_ambiguity = None

        # Geometry hash commands use positional arguments only. A tag is
        # accepted only after an explicit y/n smoothing argument. Requiring
        # that marker preserves existing forms, except where a directional
        # material itself is named y/n. Defer that ambiguity check until the
        # material table exists. An explicit tag=name suffix avoids it.
        base_lengths = {
            "#triangle:": 12,
            "#box:": 8,
            "#cylinder:": 9,
            "#cone:": 10,
            "#cylindrical_sector:": 10,
            "#helix:": 13,
            "#sphere:": 6,
            "#ellipsoid:": 8,
        }
        base_length = base_lengths.get(tmp[0])
        if base_length is not None:
            if len(tmp) == base_length + 2 and tmp[-2].lower() in {"y", "n"}:
                tag, tmp = tmp[-1], tmp[:-1]
                if not tag.startswith("tag="):
                    material_tag_ambiguity = (object, tmp[-1])
            elif len(tmp) == base_length + 4 and tmp[-2].lower() in {"y", "n"}:
                # Three directional materials followed by the same explicit
                # smoothing marker and tag. Directional primitives already
                # disable smoothing, so only their three material IDs remain.
                tag, tmp = tmp[-1], tmp[:-2]

        # A fractal tag follows the existing seed and y/n smoothing values.
        elif tmp[0] == "#fractal_box:":
            if len(tmp) == 17 and tmp[-2].lower() in {"y", "n"}:
                tag, tmp = tmp[-1], tmp[:-1]

        if tag is not None and tag.startswith("tag="):
            tag = tag[4:]

        if tmp[0] == "#geometry_objects_read:":
            from .user_objects.cmds_geometry.geometry_objects_read import GeometryObjectsRead

            if len(tmp) not in {6, 7}:
                message = (
                    "'"
                    + " ".join(tmp)
                    + "' requires five parameters and an optional y/n averaging flag"
                )
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)

            # The fifth parameter is a database name, without .json.
            # GeometryObjectsRead gives migration instructions for old .txt inputs.
            averaging = tmp[6].lower() if len(tmp) == 7 else "n"
            if averaging not in {"y", "n"}:
                raise ValueError(
                    "#geometry_objects_read optional averaging flag must be either y or n"
                )
            gor = GeometryObjectsRead(
                p1=p1,
                geofile=tmp[4],
                material_database=tmp[5],
                averaging=averaging,
            )
            scene_objects.append(gor)

        elif tmp[0] == "#edge:":
            if len(tmp) != 8:
                message = "'" + " ".join(tmp) + "'" + " requires exactly seven parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            edge = Edge(
                p1=_parse_point(tmp, 1, ("x1", "y1", "z1"), command),
                p2=_parse_point(tmp, 4, ("x2", "y2", "z2"), command),
                material_id=tmp[7],
            )

            scene_objects.append(edge)

        elif tmp[0] == "#magnetic_edge:":
            if len(tmp) != 8:
                message = "'" + " ".join(tmp) + "'" + " requires exactly seven parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            magnetic_edge = MagneticEdge(
                p1=_parse_point(tmp, 1, ("x1", "y1", "z1"), command),
                p2=_parse_point(tmp, 4, ("x2", "y2", "z2"), command),
                material_id=tmp[7],
            )
            scene_objects.append(magnetic_edge)

        elif tmp[0] == "#thin_wire:":
            if len(tmp) != 8:
                message = "'" + " ".join(tmp) + "'" + " requires exactly seven parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            thin_wire = ThinWire(
                p1=_parse_point(tmp, 1, ("x1", "y1", "z1"), command),
                p2=_parse_point(tmp, 4, ("x2", "y2", "z2"), command),
                radius=_parse_float(tmp[7], "radius", command),
            )
            scene_objects.append(thin_wire)

        elif tmp[0] == "#plate:":
            if len(tmp) < 8:
                message = "'" + " ".join(tmp) + "'" + " requires at least seven parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            # Isotropic case
            if len(tmp) == 8:
                plate = Plate(
                    p1=_parse_point(tmp, 1, ("x1", "y1", "z1"), command),
                    p2=_parse_point(tmp, 4, ("x2", "y2", "z2"), command),
                    material_id=tmp[7],
                )

            # Anisotropic case
            elif len(tmp) == 9:
                plate = Plate(
                    p1=_parse_point(tmp, 1, ("x1", "y1", "z1"), command),
                    p2=_parse_point(tmp, 4, ("x2", "y2", "z2"), command),
                    material_ids=tmp[7:],
                )

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(plate)

        elif tmp[0] == "#triangle:":
            if len(tmp) < 12:
                message = "'" + " ".join(tmp) + "'" + " requires at least eleven parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
            p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)
            p3 = _parse_point(tmp, 7, ("x3", "y3", "z3"), command)
            thickness = _parse_float(tmp[10], "thickness", command, allow_inf=True)

            # Isotropic case with no user specified averaging
            if len(tmp) == 12:
                triangle = Triangle(
                    p1=p1, p2=p2, p3=p3, thickness=thickness, material_id=tmp[11], tag=tag
                )

            # Isotropic case with user specified averaging
            elif len(tmp) == 13:
                triangle = Triangle(
                    p1=p1,
                    p2=p2,
                    p3=p3,
                    thickness=thickness,
                    material_id=tmp[11],
                    averaging=tmp[12],
                    tag=tag,
                )

            # Uniaxial anisotropic case
            elif len(tmp) == 14:
                triangle = Triangle(
                    p1=p1, p2=p2, p3=p3, thickness=thickness, material_ids=tmp[11:], tag=tag
                )

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(triangle)

        elif tmp[0] == "#box:":
            if len(tmp) < 8:
                message = "'" + " ".join(tmp) + "'" + " requires at least seven parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
            p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)

            # Isotropic case with no user specified averaging
            if len(tmp) == 8:
                box = Box(p1=p1, p2=p2, material_id=tmp[7], tag=tag)

            # Isotropic case with user specified averaging
            elif len(tmp) == 9:
                box = Box(p1=p1, p2=p2, material_id=tmp[7], averaging=tmp[8], tag=tag)

            # Uniaxial anisotropic case
            elif len(tmp) == 10:
                box = Box(p1=p1, p2=p2, material_ids=tmp[7:], tag=tag)

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(box)

        elif tmp[0] == "#cylinder:":
            if len(tmp) < 9:
                message = "'" + " ".join(tmp) + "'" + " requires at least eight parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
            p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)
            r = _parse_float(tmp[7], "radius", command)

            # Isotropic case with no user specified averaging
            if len(tmp) == 9:
                cylinder = Cylinder(p1=p1, p2=p2, r=r, material_id=tmp[8], tag=tag)

            # Isotropic case with user specified averaging
            elif len(tmp) == 10:
                cylinder = Cylinder(
                    p1=p1, p2=p2, r=r, material_id=tmp[8], averaging=tmp[9], tag=tag
                )

            # Uniaxial anisotropic case
            elif len(tmp) == 11:
                cylinder = Cylinder(p1=p1, p2=p2, r=r, material_ids=tmp[8:], tag=tag)

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(cylinder)

        elif tmp[0] == "#helix:":
            if len(tmp) < 13:
                message = "'" + " ".join(tmp) + "' requires at least twelve parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
            p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)
            coil_radius = _parse_float(tmp[7], "coil_radius", command)
            pitch = _parse_float(tmp[8], "pitch", command)
            turns = _parse_float(tmp[9], "turns", command)
            wire_radius = _parse_float(tmp[10], "wire_radius", command)
            handedness = tmp[11]

            if len(tmp) == 13:
                helix = Helix(
                    p1=p1,
                    p2=p2,
                    coil_radius=coil_radius,
                    pitch=pitch,
                    turns=turns,
                    wire_radius=wire_radius,
                    handedness=handedness,
                    material_id=tmp[12],
                    tag=tag,
                )

            elif len(tmp) == 14:
                helix = Helix(
                    p1=p1,
                    p2=p2,
                    coil_radius=coil_radius,
                    pitch=pitch,
                    turns=turns,
                    wire_radius=wire_radius,
                    handedness=handedness,
                    material_id=tmp[12],
                    averaging=tmp[13],
                    tag=tag,
                )

            elif len(tmp) == 15:
                helix = Helix(
                    p1=p1,
                    p2=p2,
                    coil_radius=coil_radius,
                    pitch=pitch,
                    turns=turns,
                    wire_radius=wire_radius,
                    handedness=handedness,
                    material_ids=tmp[12:],
                    tag=tag,
                )

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(helix)

        elif tmp[0] == "#cone:":
            if len(tmp) < 10:
                message = "'" + " ".join(tmp) + "'" + " requires at least nine parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
            p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)
            r1 = _parse_float(tmp[7], "radius1", command)
            r2 = _parse_float(tmp[8], "radius2", command)

            # Isotropic case with no user specified averaging
            if len(tmp) == 10:
                cone = Cone(p1=p1, p2=p2, r1=r1, r2=r2, material_id=tmp[9], tag=tag)

            # Isotropic case with user specified averaging
            elif len(tmp) == 11:
                cone = Cone(
                    p1=p1,
                    p2=p2,
                    r1=r1,
                    r2=r2,
                    material_id=tmp[9],
                    averaging=tmp[10],
                    tag=tag,
                )

            # Uniaxial anisotropic case
            elif len(tmp) == 12:
                cone = Cone(p1=p1, p2=p2, r1=r1, r2=r2, material_ids=tmp[9:], tag=tag)

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(cone)

        elif tmp[0] == "#cylindrical_sector:":
            if len(tmp) < 10:
                message = "'" + " ".join(tmp) + "'" + " requires at least nine parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            normal = tmp[1].lower()
            ctr1 = _parse_float(tmp[2], "ctr1", command)
            ctr2 = _parse_float(tmp[3], "ctr2", command)
            extent1 = _parse_float(tmp[4], "extent1", command, allow_inf=True)
            extent2 = _parse_float(tmp[5], "extent2", command, allow_inf=True)
            r = _parse_float(tmp[6], "radius", command)
            start = _parse_float(tmp[7], "start_angle", command)
            end = _parse_float(tmp[8], "sector_angle", command)

            # Isotropic case with no user specified averaging
            if len(tmp) == 10:
                cylindrical_sector = CylindricalSector(
                    normal=normal,
                    ctr1=ctr1,
                    ctr2=ctr2,
                    extent1=extent1,
                    extent2=extent2,
                    r=r,
                    start=start,
                    end=end,
                    material_id=tmp[9],
                    tag=tag,
                )

            # Isotropic case with user specified averaging
            elif len(tmp) == 11:
                cylindrical_sector = CylindricalSector(
                    normal=normal,
                    ctr1=ctr1,
                    ctr2=ctr2,
                    extent1=extent1,
                    extent2=extent2,
                    r=r,
                    start=start,
                    end=end,
                    averaging=tmp[10],
                    material_id=tmp[9],
                    tag=tag,
                )

            # Uniaxial anisotropic case
            elif len(tmp) == 12:
                cylindrical_sector = CylindricalSector(
                    normal=normal,
                    ctr1=ctr1,
                    ctr2=ctr2,
                    extent1=extent1,
                    extent2=extent2,
                    r=r,
                    start=start,
                    end=end,
                    material_ids=tmp[9:],
                    tag=tag,
                )

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(cylindrical_sector)

        elif tmp[0] == "#sphere:":
            if len(tmp) < 6:
                message = "'" + " ".join(tmp) + "'" + " requires at least five parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x", "y", "z"), command)
            r = _parse_float(tmp[4], "radius", command)

            # Isotropic case with no user specified averaging
            if len(tmp) == 6:
                sphere = Sphere(p1=p1, r=r, material_id=tmp[5], tag=tag)

            # Isotropic case with user specified averaging
            elif len(tmp) == 7:
                sphere = Sphere(p1=p1, r=r, material_id=tmp[5], averaging=tmp[6], tag=tag)

            # Uniaxial anisotropic case
            elif len(tmp) == 8:
                sphere = Sphere(p1=p1, r=r, material_ids=tmp[5:], tag=tag)

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(sphere)

        elif tmp[0] == "#ellipsoid:":
            if len(tmp) < 8:
                message = "'" + " ".join(tmp) + "'" + " requires at least seven parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x", "y", "z"), command)
            xr = _parse_float(tmp[4], "x_radius", command)
            yr = _parse_float(tmp[5], "y_radius", command)
            zr = _parse_float(tmp[6], "z_radius", command)

            # Isotropic case with no user specified averaging
            if len(tmp) == 8:
                ellipsoid = Ellipsoid(p1=p1, xr=xr, yr=yr, zr=zr, material_id=tmp[7], tag=tag)

            # Isotropic case with user specified averaging
            elif len(tmp) == 9:
                ellipsoid = Ellipsoid(
                    p1=p1,
                    xr=xr,
                    yr=yr,
                    zr=zr,
                    material_id=tmp[7],
                    averaging=tmp[8],
                    tag=tag,
                )

            # Uniaxial anisotropic case
            elif len(tmp) == 10:
                ellipsoid = Ellipsoid(p1=p1, xr=xr, yr=yr, zr=zr, material_ids=tmp[7:], tag=tag)

            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(ellipsoid)

        elif tmp[0] == "#fractal_box:":
            # Default is no dielectric smoothing for a fractal box

            if len(tmp) < 14:
                message = "'" + " ".join(tmp) + "'" + " requires at least thirteen parameters"
                logger.error(message)
                raise ValueError(message)

            command = " ".join(tmp)
            p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
            p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)
            frac_dim = _parse_float(tmp[7], "frac_dim", command)
            weighting = np.array(
                [
                    _parse_float(tmp[8], "x_weighting", command),
                    _parse_float(tmp[9], "y_weighting", command),
                    _parse_float(tmp[10], "z_weighting", command),
                ]
            )
            n_materials = _parse_material_count(tmp[11], command)
            mixing_model_id = tmp[12]
            ID = tmp[13]

            if len(tmp) == 14:
                fb = FractalBox(
                    p1=p1,
                    p2=p2,
                    frac_dim=frac_dim,
                    weighting=weighting,
                    n_materials=n_materials,
                    mixing_model_id=mixing_model_id,
                    id=ID,
                    tag=tag,
                )
            elif len(tmp) == 15:
                fb = FractalBox(
                    p1=p1,
                    p2=p2,
                    frac_dim=frac_dim,
                    weighting=weighting,
                    n_materials=n_materials,
                    mixing_model_id=mixing_model_id,
                    id=ID,
                    seed=fractal_seed(tmp[14], "'" + " ".join(tmp) + "'"),
                    tag=tag,
                )
            elif len(tmp) == 16:
                fb = FractalBox(
                    p1=p1,
                    p2=p2,
                    frac_dim=frac_dim,
                    weighting=weighting,
                    n_materials=n_materials,
                    mixing_model_id=mixing_model_id,
                    id=ID,
                    seed=fractal_seed(tmp[14], "'" + " ".join(tmp) + "'"),
                    averaging=tmp[15],
                    tag=tag,
                )
            else:
                message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                logger.error(message)
                raise ValueError(message)

            scene_objects.append(fb)

            # Search and process any modifiers for the fractal box
            for object in geometry:
                tmp = object.split()

                if tmp[0] == "#add_surface_roughness:":
                    if len(tmp) < 13:
                        message = "'" + " ".join(tmp) + "'" + " requires at least twelve parameters"
                        logger.error(message)
                        raise ValueError(message)

                    # Only build objects attached to the current fractal box
                    if tmp[12] != ID:
                        continue

                    command = " ".join(tmp)
                    p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
                    p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)
                    frac_dim = _parse_float(tmp[7], "frac_dim", command)
                    weighting = np.array(
                        [
                            _parse_float(tmp[8], "weighting1", command),
                            _parse_float(tmp[9], "weighting2", command),
                        ]
                    )
                    limits = [
                        _parse_float(tmp[10], "lower_limit", command),
                        _parse_float(tmp[11], "upper_limit", command),
                    ]
                    fractal_box_id = tmp[12]

                    if len(tmp) == 13:
                        asr = AddSurfaceRoughness(
                            p1=p1,
                            p2=p2,
                            frac_dim=frac_dim,
                            weighting=weighting,
                            limits=limits,
                            fractal_box_id=fractal_box_id,
                        )
                    elif len(tmp) == 14:
                        asr = AddSurfaceRoughness(
                            p1=p1,
                            p2=p2,
                            frac_dim=frac_dim,
                            weighting=weighting,
                            limits=limits,
                            fractal_box_id=fractal_box_id,
                            seed=fractal_seed(tmp[13], "'" + " ".join(tmp) + "'"),
                        )
                    else:
                        message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                        logger.error(message)
                        raise ValueError(message)

                    scene_objects.append(asr)

                if tmp[0] == "#add_surface_water:":
                    if len(tmp) != 9:
                        message = "'" + " ".join(tmp) + "'" + " requires exactly eight parameters"
                        logger.error(message)
                        raise ValueError(message)

                    # Only build objects attached to the current fractal box
                    if tmp[8] != ID:
                        continue

                    command = " ".join(tmp)
                    p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
                    p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)
                    depth = _parse_float(tmp[7], "depth", command)
                    fractal_box_id = tmp[8]

                    asf = AddSurfaceWater(p1=p1, p2=p2, depth=depth, fractal_box_id=fractal_box_id)
                    scene_objects.append(asf)

                if tmp[0] == "#add_grass:":
                    if len(tmp) < 12:
                        message = "'" + " ".join(tmp) + "'" + " requires at least eleven parameters"
                        logger.error(message)
                        raise ValueError(message)

                    # Only build objects attached to the current fractal box
                    if tmp[11] != ID:
                        continue

                    command = " ".join(tmp)
                    p1 = _parse_point(tmp, 1, ("x1", "y1", "z1"), command)
                    p2 = _parse_point(tmp, 4, ("x2", "y2", "z2"), command)
                    frac_dim = _parse_float(tmp[7], "frac_dim", command)
                    limits = [
                        _parse_float(tmp[8], "lower_limit", command),
                        _parse_float(tmp[9], "upper_limit", command),
                    ]
                    n_blades = _parse_int(tmp[10], "n_blades", command)
                    fractal_box_id = tmp[11]

                    if len(tmp) == 12:
                        grass = AddGrass(
                            p1=p1,
                            p2=p2,
                            frac_dim=frac_dim,
                            limits=limits,
                            n_blades=n_blades,
                            fractal_box_id=fractal_box_id,
                        )
                    elif len(tmp) == 13:
                        grass = AddGrass(
                            p1=p1,
                            p2=p2,
                            frac_dim=frac_dim,
                            limits=limits,
                            n_blades=n_blades,
                            fractal_box_id=fractal_box_id,
                            seed=fractal_seed(tmp[12], "'" + " ".join(tmp) + "'"),
                        )
                    else:
                        message = "'" + " ".join(tmp) + "'" + " too many parameters have been given"
                        logger.error(message)
                        raise ValueError(message)

                    scene_objects.append(grass)

        if material_tag_ambiguity is not None:
            scene_objects[-1]._hash_material_tag_ambiguity = material_tag_ambiguity

    return scene_objects
