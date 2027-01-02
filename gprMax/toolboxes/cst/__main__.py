"""Run DGTD on a saved CST project. Results go in a folder named after
the project. For example, antenna.cst uses antenna/Result for CST data
and antenna/DGTD for solver files. DGTD uses its own mesh,
time window and stopping criteria. If results exist, choose whether to
overwrite them, save a numbered copy such as antenna_1.cst, or exit.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from gprMax import DGTDMesh

from .mesh_check import compare_mesh
from .project import excitation_plan, read_geometry, read_project
from .runner import run_project
from .scene import (
    DEFAULT_ENERGY_DB,
    DEFAULT_MESH,
    DEFAULT_PML_DB,
    _pml_settings,
    _resolve_transient,
)
from .step import compare_step, write_solids
from .terminals import feed_report


def _mesh_preset(value):
    try:
        return DGTDMesh(preset=value).preset
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _export(solids, path):
    """Keep OCCT transfer statistics out of the CLI's JSON stream."""
    from OCP.Message import Message, Message_PrinterOStream, Message_Warning

    printers = [
        (p, p.GetTraceLevel())
        for p in Message.DefaultMessenger_s().Printers()
        if isinstance(p, Message_PrinterOStream) and int(p.GetTraceLevel()) < int(Message_Warning)
    ]
    try:
        for printer, _ in printers:
            printer.SetTraceLevel(Message_Warning)
        step, mapping = write_solids(solids, path)
        return dict(step=str(step), materials=str(mapping))
    finally:
        for printer, level in printers:
            printer.SetTraceLevel(level)


def inspection(
    model,
    *,
    reference=None,
    reference_materials=None,
    intersection_tolerance=None,
    mesh_directory=None,
    points=(),
    resolved=False,
    export=None,
):
    """Build JSON data without embedding binary geometry or the full history."""
    fields = asdict(model)
    for key in ("settings", "combinations", "excitations"):
        del fields[key]
    for face in fields["construction_faces"].values():
        del face["brep"]
    for name, solid in model.solids.items():
        record = fields["solids"][name]
        record["volume_m3"] = solid.volume
        record["dimension"] = solid.dimension
        if record["geometry"]:
            del record["geometry"]["brep"]
    if reference:
        fields["step_comparison"] = compare_step(
            model,
            reference,
            materials=reference_materials,
            intersection=intersection_tolerance is not None,
            intersection_tolerance=intersection_tolerance or 0,
        )
    if mesh_directory:
        fields["mesh_comparison"] = compare_mesh(model, mesh_directory)
    if points:
        from .priority import materials_for

        owners = model.owners_at(points)
        fields["probes"] = [
            dict(point_m=p, solid=name, material=medium)
            for p, name, medium in zip(points, owners, materials_for(model, owners))
        ]
    selected = model.resolved_solids() if resolved else model.solids
    if resolved:
        fields["resolved"] = {
            key: dict(material=s.material, volume_m3=s.volume, area_m2=s.cad().area) for key, s in selected.items()
        }
    if export:
        fields["export"] = _export(selected, export)
    return fields


def _inspect_directory(paths, root, *, resolved, points):
    """Inspect each saved project independently, including coincident basenames."""
    results = {}
    failures = 0
    for path in paths:
        name = path.relative_to(root).as_posix()
        try:
            project = read_geometry(path)
            report = inspection(project, resolved=resolved, points=points)
            check = project.saved_body_check
            if check.get("missing") or check.get("extra"):
                report["error"] = "Replayed body names differ from the saved body list"
        except Exception as exc:
            # A bad archive or a native CAD exception must not hide the
            # results of independent projects later in the directory.
            report = {"error": f"{type(exc).__name__}: {exc}"}
        results[name] = report
        failures += int("error" in report)
    return dict(projects=results, failures=failures)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m gprMax.toolboxes.cst", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("project", type=Path, help="A .cst file, or a directory of projects with --geometry-only")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--inspect", action="store_true", help="Print the model and DGTD settings without running")
    action.add_argument(
        "--geometry-only",
        action="store_true",
        help="Inspect geometry, materials and overlap ownership without solver restrictions",
    )
    parser.add_argument("--step", type=Path, help="Use a final global CST STEP export in place of construction history")
    parser.add_argument("--step-materials", type=Path, help="JSON map of final component:solid names to CST materials")
    parser.add_argument("--compare-step", type=Path, help="Compare inspected geometry with a CST STEP export")
    parser.add_argument(
        "--compare-materials", type=Path, help="Also check a reference material map and CST measurements"
    )
    action.add_argument(
        "--output", type=Path, help="Use a separate .cst name"
    )
    action.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="Skip the prompt and replace Result and DGTD after a successful run",
    )
    parser.add_argument(
        "--intersection-tolerance-m",
        type=float,
        help="Also intersect each body with --compare-step using this extra tolerance in metres (0 for strict)",
    )
    parser.add_argument(
        "--compare-mesh",
        type=Path,
        metavar="RESULT_DIR",
        help="Check ownership against CST's tetrahedral Result directory",
    )
    parser.add_argument("--export-step", type=Path, help="Write the inspected bodies and material map to new files")
    parser.add_argument(
        "--probe",
        type=float,
        nargs=3,
        action="append",
        metavar=("X", "Y", "Z"),
        help="Inspect material at a global point in metres (repeatable)",
    )
    parser.add_argument("--resolved", action="store_true", help="Include the material regions after resolving overlaps")
    parser.add_argument(
        "--modes-only",
        action="store_true",
        help="Mesh and solve the port cross sections",
    )
    parser.add_argument("--gpu", type=int, help="CUDA device index (default CPU)")
    parser.add_argument(
        "--mesh",
        type=_mesh_preset,
        metavar="PRESET",
        default=DEFAULT_MESH,
        help=f"DGTD mesh preset (default %(default)s). Choose from {', '.join(DGTDMesh.presets)}.",
    )
    parser.add_argument(
        "--refinements",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Maximum local refinement passes, with diagnostics (default 0)",
    )
    parser.add_argument(
        "--pml-db",
        type=float,
        default=DEFAULT_PML_DB,
        help="Normal-incidence PML reflection target in dB (default %(default)s)",
    )
    parser.add_argument(
        "--duration-ns",
        type=float,
        help="Override the longer of 20 pulse widths and 10 domain round trips",
    )
    parser.add_argument("--no-convergence", action="store_true", help="Use the full time window")
    parser.add_argument(
        "--energy-db",
        type=float,
        help=f"Residual energy in dB (default {DEFAULT_ENERGY_DB})",
    )
    parser.add_argument(
        "--dft-tolerance",
        type=float,
        help="Also require relative complex DFT convergence (e.g. 0.01 for 1%%, off by default)",
    )
    args = parser.parse_args(argv)
    if (args.step is None) != (args.step_materials is None):
        parser.error("Use --step and --step-materials together")
    if args.intersection_tolerance_m is not None and not args.compare_step:
        parser.error("--intersection-tolerance-m requires --compare-step")
    if args.compare_materials and not args.compare_step:
        parser.error("--compare-materials requires --compare-step")
    if (args.compare_step or args.compare_mesh or args.export_step or args.probe or args.resolved) and not (
        args.inspect or args.geometry_only
    ):
        parser.error("Geometry queries, comparisons and exports require --inspect or --geometry-only")
    geometry = dict(step=args.step, step_materials=args.step_materials)
    if args.geometry_only and args.modes_only:
        parser.error("--geometry-only does not compute waveguide modes")
    if args.project.is_dir():
        if not args.geometry_only:
            parser.error("Inspecting a project directory requires --geometry-only")
        if args.step or args.compare_step or args.compare_mesh or args.export_step:
            parser.error("STEP input, export and reference comparisons require a single project file")
        paths = sorted(p for p in args.project.rglob("*") if p.suffix.lower() == ".cst" and p.is_file())
        if not paths:
            parser.error("No .cst projects found in the directory")
        report = _inspect_directory(paths, args.project, resolved=args.resolved, points=args.probe)
        print(json.dumps(report, indent=2, allow_nan=False))
        if report["failures"]:
            raise SystemExit(1)
        return
    if args.modes_only and args.refinements:
        parser.error("Automatic mesh refinement requires a transient solve")
    if args.no_convergence and (args.energy_db is not None or args.dft_tolerance is not None):
        parser.error("Convergence thresholds cannot be used with --no-convergence")
    time_options = dict(
        duration=None if args.duration_ns is None else args.duration_ns * 1e-9,
        energy_db=DEFAULT_ENERGY_DB if args.energy_db is None else args.energy_db,
        dft_tolerance=args.dft_tolerance,
    )
    if args.no_convergence:
        time_options["energy_db"] = None
    if args.inspect or args.geometry_only:
        reader = read_geometry if args.geometry_only else read_project
        model = reader(args.project, **geometry)
        options = dict(
            reference=args.compare_step,
            reference_materials=args.compare_materials,
            intersection_tolerance=args.intersection_tolerance_m,
            mesh_directory=args.compare_mesh,
            points=args.probe,
            resolved=args.resolved,
            export=args.export_step,
        )
        if args.geometry_only:
            print(json.dumps(inspection(model, **options), indent=2, allow_nan=False))
            return
        duration, stopping, limits = _resolve_transient(model, **time_options)
        width, sigma = _pml_settings(model, args.pml_db)
        if args.modes_only and not model.ports:
            parser.error("Modes preview requires a waveguide port")
        fields = dict(excitation_plan=excitation_plan(model))
        fields["sweep_points"] = model.sweep_points
        fields["time_limit_s"] = duration
        fields["automatic_limits"] = limits
        fields["dgtd"] = dict(
            field_order=2,
            mesh=args.mesh,
            refinements=args.refinements,
            pml_db=args.pml_db,
            pml_m=width,
            pml_sigma_max_s_per_m=sigma,
            convergence=asdict(stopping) if stopping and not args.modes_only else None,
        )
        fields["feeds"] = feed_report(model)
        print(json.dumps({**inspection(model, **options), **fields}, indent=2))
        return
    output = run_project(
        args.project,
        args.output,
        overwrite=args.overwrite,
        gpu=args.gpu,
        modes_only=args.modes_only,
        mesh=args.mesh,
        pml_db=args.pml_db,
        refinements=args.refinements,
        **geometry,
        **time_options,
    )
    if output is None:
        return
    print(f"DGTD files in {output.with_suffix('') / 'DGTD'}")
    print(f"Open {output} in CST.")


if __name__ == "__main__":
    main()
