# Copyright (C) 2026: The University of Edinburgh, United Kingdom
#
# This file is part of gprMax and is distributed under the GNU General Public
# License, version 3 or (at your option) any later version.

"""Command-line interface for the CAD voxelization toolbox."""

from __future__ import annotations

import argparse
from pathlib import Path

from .converter import (
    ConversionConfig,
    convert_step,
    inspect_step,
    write_material_template,
)


def _config(args: argparse.Namespace) -> ConversionConfig:
    return ConversionConfig(
        voxel_size=(args.resolution,) * 3 if args.resolution is not None else tuple(args.voxel_size),
        pad_cells=args.pad_cells,
        supersample=args.supersample,
        sweep_axis=args.sweep_axis,
        material_grouping=getattr(args, "group_mode", "exact"),
        grouping_relative_tolerance=getattr(args, "group_tolerance", 0.01),
        rotate_deg=tuple(args.rotate),
        rotate_about=args.rotate_about,
        rotate_order=args.rotate_order,
        translation=tuple(args.translate),
    )


def _common(parser: argparse.ArgumentParser) -> None:
    spacing = parser.add_mutually_exclusive_group()
    spacing.add_argument("--resolution", type=float, help="isotropic voxel size in metres")
    spacing.add_argument(
        "--voxel-size",
        nargs=3,
        type=float,
        metavar=("DX", "DY", "DZ"),
        default=(1e-3, 1e-3, 1e-3),
        help="voxel size in metres (default: 0.001 0.001 0.001)",
    )
    parser.add_argument(
        "--translate",
        nargs=3,
        type=float,
        default=(0, 0, 0),
        metavar=("X", "Y", "Z"),
        help="global displacement in metres after rotation",
    )
    parser.add_argument("--pad-cells", type=int, default=2)
    parser.add_argument(
        "--supersample",
        type=int,
        default=1,
        help="symmetric samples per cell axis (default: one cell-centre sample)",
    )
    parser.add_argument(
        "--sweep-axis",
        choices=("auto", "x", "y", "z"),
        default="auto",
        help="internal slice direction; auto uses the shortest grid dimension",
    )
    parser.add_argument(
        "--rotate",
        nargs=3,
        type=float,
        metavar=("RX", "RY", "RZ"),
        default=(0.0, 0.0, 0.0),
        help="rotate the model by these angles in degrees about the x, y and z axes",
    )
    parser.add_argument(
        "--rotate-about",
        choices=("bbox", "origin"),
        default="origin",
        help="rotation pivot: the centre of the model's bounding box or the CAD origin (default)",
    )
    parser.add_argument(
        "--rotate-order",
        default="xyz",
        help="order in which the rotations are applied (default: xyz, x first)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m gprMax.cad",
        description="Convert STEP CAD assemblies into gprMax voxel geometry.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="list STEP components and dimensions")
    inspect.add_argument("step_file", type=Path)
    _common(inspect)

    prepare = commands.add_parser("prepare", help="create an editable material-assignment CSV")
    prepare.add_argument("step_file", type=Path)
    prepare.add_argument("materials_csv", type=Path)
    prepare.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="overwrite existing material assignment template",
    )
    prepare.add_argument(
        "--group-mode",
        choices=("none", "exact", "similar"),
        default="exact",
        help="group repeated STEP instances, approximate geometry, or neither",
    )
    prepare.add_argument(
        "--group-tolerance",
        type=float,
        default=0.01,
        help="relative tolerance for similar-geometry suggestions (default: 0.01)",
    )
    _common(prepare)

    convert = commands.add_parser("voxelize", help="voxelise and export gprMax/VTK files")
    convert.add_argument("step_file", type=Path)
    convert.add_argument("materials_csv", nargs="?", type=Path, help="optional material assignment table")
    convert.add_argument("output_dir", nargs="?", type=Path, help="default: <stem>_voxels beside the STEP file")
    convert.add_argument("--vtk", action="store_true", help="also write VTK previews (requires PyVista)")
    _common(convert)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _config(args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.command == "inspect":
        try:
            parts = inspect_step(args.step_file, config)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        for part in parts:
            cad = part.cad
            counts = cad["topology_counts"]
            kind = next(name for key, name in (
                ("solids", "solid"), ("faces", "surface"), ("edges", "curve"), ("vertices", "point")
            ) if counts[key])
            lower = ", ".join(f"{x:.12g}" for x in cad["bbox_xyzxyz"][:3])
            size = ", ".join(f"{x:.12g}" for x in cad["bbox_dims_xyz"])
            print(
                f"{part.name}: {kind}; lower=({lower}) m; size=({size}) m; "
                f"volume={cad['vol_m3']:.12g} m^3; name_source={part.name_source}; "
                f"confidence={part.name_confidence}; STEP=#{part.step_entity_id}"
            )
        return 0

    if args.command == "prepare":
        try:
            path = write_material_template(
                args.step_file,
                args.materials_csv,
                config,
                overwrite=args.overwrite,
            )
        except FileExistsError as exc:
            parser.error(f"Material template already exists: {exc}. Use --overwrite to replace it.")
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print(f"Wrote material template: {path}")
        return 0

    try:
        result = convert_step(
            args.step_file,
            args.materials_csv,
            args.output_dir or args.step_file.with_name(args.step_file.stem + "_voxels"),
            config,
            write_vtk=args.vtk,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.materials_csv is None:
        print("No material table supplied. Review the generated material properties before simulation.")
    print(f"Wrote gprMax geometry: {result.geometry_file}")
    print(f"Wrote gprMax materials: {result.materials_file}")
    print(f"Wrote CAD markers: {result.markers_file}")
    if result.vtk_file:
        print(f"Wrote VTK geometry: {result.vtk_file}")
    if result.reference_geometry_cad_file:
        print(f"Wrote CAD-coordinate VTK reference geometry: {result.reference_geometry_cad_file}")
    print(f"Grid: {result.shape}; spacing={result.spacing}")
    p1 = [f"{value:.12g}" for value in result.origin]
    database = result.materials_file.stem
    print(f"Grid origin (CAD coordinates): origin_xyz=({', '.join(p1)}) m")
    upper = [f"{x + n * dx:.12g}" for x, n, dx in zip(result.origin, result.shape, result.spacing)]
    print(f"Voxel grid upper corner: ({', '.join(upper)}) m")
    print("Enclose both corners in Domain(p1, p2). GeometryObjectsRead uses the saved origin by default.")
    print(f"#geometry_objects_read: {result.geometry_file} {database}")
    return 0
