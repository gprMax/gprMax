"""Run from a Python environment with CST's cst.interface package and a licence."""

import argparse
import json
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .cases import cases
else:
    from cases import cases


def _quoted(path):
    return '"' + str(path).replace('"', '""') + '"'


def _export(project, path):
    """Export both the CAD and CST's independent, post-operation material and mass records."""
    dimensions = path.with_suffix(".tsv")
    step = path.with_suffix(".step")
    project.schematic.execute_vba_code(f"""Sub Main
Dim i As Long
Dim key As String
Open {_quoted(dimensions)} For Output As #1
Print #1, Units.GetGeometryUnitToSI
For i = 0 To Solid.GetNumberOfShapes - 1
 key = Solid.GetNameOfShapeFromIndex(i)
 Print #1, key; vbTab; Solid.GetMaterialNameForShape(key); vbTab; Solid.GetVolume(key); vbTab; Solid.GetArea(key)
Next i
Close #1
With STEP
 .Reset
 .FileName {_quoted(step)}
 .ExportFromActiveCoordinateSystem False
 .ExportAttributes True
 .WriteAll
End With
End Sub""")
    if not step.is_file():
        raise RuntimeError(f"CST did not write {step}")
    units, *rows = dimensions.read_text(encoding="utf-8-sig").splitlines()
    length = float(units)
    materials = {}
    for row in rows:
        name, material, volume, area = row.split("\t")
        if name in materials:
            raise ValueError(f"Duplicate shape name {name}")
        # Keep CST's original two-sided area, including hybrid objects
        # containing a sheet and a volume under the same name.
        materials[name] = {
            "material": material,
            "volume_m3": float(volume) * length**3,
            "cst_area_m2": float(area) * length**2,
        }
    path.with_suffix(".materials.json").write_text(json.dumps(materials, indent=2) + "\n", encoding="utf-8")


def _rcs(project, path):
    project.schematic.execute_vba_code(f"""Sub Main
Dim i As Integer
Dim v As Double
Dim ff As String
ff = "farfield (f=2.5) [pw]"
SelectTreeItem("Farfields\\farfield (f=2.5) [pw]")
With FarfieldPlot
 .SetPlotMode "rcs"
 .SetScaleLinear True
 Open {_quoted(path.with_suffix(".rcs"))} For Output As #1
 For i = 0 To 180 Step 15
  v = .CalculatePoint(i, 0, "spherical abs", ff)
  Print #1, i; vbTab; v
 Next i
 Close #1
End With
End Sub""")


def generate(environment, path, code=None, source=None, solve=False):
    """Use fresh output paths, including for existing trusted CST projects."""
    print(f"Exporting {path.name}", flush=True)
    with ExitStack() as resources:
        if source is None:
            project = environment.new_mws()
        else:
            # CST can upgrade an archive or write a second, lowercase .cst
            # when opening a .CST on Linux. Keep the exact input history
            # for replay and let CST operate on a separate working copy.
            shutil.copyfile(source, path)
            work = Path(resources.enter_context(TemporaryDirectory(prefix="cst-reference-")))
            working_copy = work / path.with_suffix(".cst").name
            shutil.copyfile(path, working_copy)
            project = environment.open_project(str(working_copy))
        resources.callback(project.close)
        if code is not None:
            project.model3d.add_to_history(path.stem, code)
            project.save(str(path))
        _export(project, path)
        if solve and source is None:
            project.model3d.run_solver()
            project.save()
            if path.stem in ("slotted_block", "slotted_board") or path.stem.startswith("crystal_"):
                _rcs(project, path)


def _trusted_inputs(parser, args):
    if args.trusted_directory is None:
        if any(p.suffix.lower() != ".cst" or not p.is_file() for p in args.trusted_project):
            parser.error("Expected existing .cst files")
        return [(path, Path(path.name)) for path in args.trusted_project]
    if args.trusted_project or args.case or args.exclude_case or args.solve:
        parser.error("Use --trusted-directory on its own for geometry export")
    root = args.trusted_directory.resolve()
    inputs = [
        (p, p.relative_to(root))
        for p in sorted(root.rglob("*"))
        if p.suffix.lower() == ".cst" and not p.is_symlink() and p.is_file() and root in p.resolve().parents
    ]
    if not inputs:
        parser.error("No .cst files found in the trusted directory")
    return inputs


def main(argv=None):
    examples = dict(cases())
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path, help="A new output directory")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", choices=examples, help="Repeat to export several cases")
    selection.add_argument("--exclude-case", action="append", choices=examples, default=[], help="Omit a built-in case")
    parser.add_argument("--solve", action="store_true", help="Also solve the selected built-in cases")
    parser.add_argument(
        "--trusted-project",
        type=Path,
        action="append",
        default=[],
        help="Open a copy of an existing trusted CST file. CST may run its macros.",
    )
    parser.add_argument(
        "--trusted-directory",
        type=Path,
        help="Open copies of all .cst files recursively. Only use a trusted tree because CST may run macros.",
    )
    args = parser.parse_args(argv)
    inputs = _trusted_inputs(parser, args)
    names = args.case or ([] if inputs else [key for key in examples if key not in args.exclude_case])
    if not names and not inputs:
        parser.error("Select at least one model to export")
    paths = [name + ".cst" for name in names] + [relative.as_posix() for _, relative in inputs]
    if len({name.casefold() for name in paths}) != len(paths):
        parser.error("Give each project a unique relative filename")
    import cst.interface

    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    environment = cst.interface.DesignEnvironment.new(gui_linux=False)
    failures = []
    try:
        with environment.quiet_mode_enabled():
            for name in names:
                generate(environment, root / (name + ".cst"), code=examples[name], solve=args.solve)
            for source, relative in inputs:
                try:
                    (root / relative).parent.mkdir(parents=True, exist_ok=True)
                    generate(environment, root / relative, source=source)
                except Exception as exc:
                    # One unreadable project should not stop independent exports.
                    failures.append(relative)
                    print(f"{relative} failed with {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        environment.close()
    if failures:
        raise SystemExit(f"Could not export {len(failures)} of {len(inputs)} supplied projects")


if __name__ == "__main__":
    main()
