"""Compare replayed shapes, final materials and mesh ownership with local CST exports."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from gprMax.toolboxes.cst import compare_mesh, compare_step, read_geometry, read_step


def mesh_owner(path):
    """For exactly two crossing bricks the common piece is the owner's second mesh group."""
    groups = {}
    for shape in ElementTree.parse(path).findall(".//Shape"):
        name = shape.get("name", "").split("\\")[-1]
        if name in ("part:left", "part:right"):
            groups[name] = shape.find("MeshGroup3D").get("list").split()
    if sorted(map(len, groups.values())) != [1, 2]:
        raise ValueError("Expected two intersecting bricks divided into three CST mesh groups")
    return next(key for key in groups if len(groups[key]) == 2)


def compare_rcs(reference, result):
    """Compare the CST and DGTD absolute RCS at matching angles and frequency."""
    import h5py

    theta, expected = np.loadtxt(reference, unpack=True)
    with h5py.File(result) as data:
        root = data["ntff/box/frequency/radiation"]
        (idx,) = np.flatnonzero(np.isclose(root["frequencies"][:], 2.5e9))
        pattern = root["far_field/pattern"]
        polar, azimuth = pattern["theta"][:], pattern["phi"][:]
        indices = []
        for angle in theta:
            (row,) = np.flatnonzero(np.isclose(polar, angle) & np.isclose(azimuth, 0))
            indices.append(row)
        actual = pattern["fields/rcs"][idx][indices]
    if not np.isfinite([expected, actual]).all() or np.any(expected <= 0) or np.any(actual <= 0):
        raise ValueError("Expected strictly positive RCS at the sample angles")
    difference = 10 * np.log10(actual / expected)
    return dict(
        samples=len(theta),
        mean_absolute_db=float(np.mean(np.abs(difference))),
        maximum_absolute_db=float(np.max(np.abs(difference))),
        rms_db=float(np.sqrt(np.mean(difference**2))),
        relative_l2=float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)),
    )


def compare_crystals(directory):
    """Compare the attached-frame response with both global-axis controls."""
    records = {}
    for variant in ("global", "attached", "swapped"):
        path = directory / ("crystal_" + variant + ".rcs")
        theta, rcs = np.loadtxt(path, unpack=True)
        if not np.array_equal(theta, np.arange(0, 181, 15)) or not np.isfinite(rcs).all() or np.any(rcs <= 0):
            raise ValueError(f"Invalid reference scattering pattern in {path}")
        records[variant] = 10 * np.log10(rcs)
    return {
        key + "_mean_absolute_db": float(np.mean(np.abs(records[key] - records["attached"])))
        for key in ("global", "swapped")
    }


def audit(
    path, *, intersection=True, check_mesh=False, tolerance=2e-4, length_tolerance=1e-7, intersection_tolerance=0
):
    """Use CST for the name, material and mass checks. STEP adds independent position checks."""
    reference = json.loads(path.with_suffix(".materials.json").read_text(encoding="utf-8"))
    step = path.with_suffix(".step")
    project = read_geometry(path)
    fallback = read_step(step, reference)
    errors = compare_step(
        project, step, materials=reference, intersection=intersection, intersection_tolerance=intersection_tolerance
    )
    failed = []
    for name, diff in errors.items():
        if "missing" in diff:
            failed.append(name)
            continue
        body = project.solids[name]
        shape = body.cad()
        record = reference[name]
        area = record.get("cst_area_m2", record.get("area_m2"))
        if (
            not diff["material_match"]
            or not diff["dimension_match"]
            or not diff.get("active_match", True)
            or not diff.get("use_for_bounds_match", True)
            or not diff.get("frame_present_match", True)
            or diff.get("frame_origin_error_m", 0) > length_tolerance
            or diff.get("frame_basis_max_error", 0) > tolerance
            or diff["max_bound_error_m"] > length_tolerance
            or diff["centroid_error_m"] > length_tolerance
            or diff["volume_error_m3"] > tolerance * shape.volume
            or diff["area_error_m2"] > tolerance * shape.area
            or diff["cst_volume_m3_error"] > tolerance * record["volume_m3"]
            or diff["cst_area_m2_error"] > tolerance * area
            or diff.get("single_sided_area_m2_error", 0) > tolerance * shape.area
            or diff.get("sheet_relative_symmetric_difference", 0) > tolerance
            or diff.get("relative_symmetric_difference", 0) > tolerance
        ):
            failed.append(name)
    report = dict(bodies=errors, failed=failed)
    if check_mesh:
        samples = compare_mesh(project, path.with_suffix("") / "Result")
        report["mesh"] = samples
        failed.extend(key for key, value in samples.items() if value["mismatches"])
    if check_mesh and set(reference) == {"part:left", "part:right"}:
        owner = mesh_owner(path.with_suffix("") / "Result" / "model.gex")
        actual = project.material_at((0.0015, 0.002, 0.003))
        report["overlap"] = dict(cst=owner, material=actual)
        if actual != fallback[owner].material:
            failed.append("overlap")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--metrics-only", action="store_true", help="Skip the CAD intersection calculation")
    parser.add_argument("--length-tolerance-m", type=float, default=1e-7, help="Bound and centroid tolerance in metres")
    parser.add_argument(
        "--intersection-tolerance-m", type=float, default=0, help="Extra STEP intersection tolerance in metres"
    )
    parser.add_argument(
        "--check-mesh", action="store_true", help="Check CST mesh ownership using model.gex and 3d.slim"
    )
    parser.add_argument("--rcs", type=Path, help="DGTD simulation.h5 from slotted_block.cst")
    parser.add_argument("--board-rcs", type=Path, help="DGTD simulation.h5 from slotted_board.cst")
    args = parser.parse_args(argv)
    if not np.isfinite(args.length_tolerance_m) or args.length_tolerance_m < 0:
        parser.error("Expected a non-negative finite length tolerance")
    if args.metrics_only and args.intersection_tolerance_m:
        parser.error("Cannot set an intersection tolerance with --metrics-only")
    paths = sorted(p for p in args.directory.rglob("*") if p.suffix.lower() == ".cst" and p.is_file())
    if not paths:
        parser.error("No CST projects in the comparison directory")
    results = {}
    for path in paths:
        name = path.relative_to(args.directory).as_posix()
        try:
            results[name] = audit(
                path,
                intersection=not args.metrics_only,
                check_mesh=args.check_mesh,
                length_tolerance=args.length_tolerance_m,
                intersection_tolerance=args.intersection_tolerance_m,
            )
        except Exception as exc:
            results[name] = dict(failed=[f"{type(exc).__name__}: {exc}"])
    summary = dict(projects=results, failures=sum(bool(r["failed"]) for r in results.values()))
    if all((args.directory / f"crystal_{variant}.rcs").is_file() for variant in ("global", "attached", "swapped")):
        comparison = compare_crystals(args.directory)
        summary["crystal_axes"] = comparison
        if comparison["global_mean_absolute_db"] >= comparison["swapped_mean_absolute_db"]:
            summary["failures"] += 1
    if args.rcs:
        summary["rcs"] = compare_rcs(args.directory / "slotted_block.rcs", args.rcs)
    if args.board_rcs:
        summary["board_rcs"] = compare_rcs(args.directory / "slotted_board.rcs", args.board_rcs)
    print(json.dumps(summary, indent=2, allow_nan=False))
    if summary["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
