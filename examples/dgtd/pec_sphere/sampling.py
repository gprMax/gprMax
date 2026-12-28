"""Common observation angles and spectral normalization for the sphere benchmarks."""

import csv
import json
import re
from time import perf_counter

import h5py
import numpy as np

from examples.dgtd._shared.runner import run_case

FREQ = np.arange(2, 5.01, 0.5) * 1e9
ANGLE = np.arange(0, 181, 3.0)
RADIUS = 0.016


def run_sphere(build_scene, args, solver):
    size = args.size_mm
    if size is not None and (not np.isfinite(size) or size <= 0):
        raise ValueError("--size-mm must be positive and finite")
    scene = build_scene(size)
    prefix = f"dg_p{scene.dgtd_domain.solver.field_order}" if solver == "dg" else solver
    stem = f"{prefix}_coarse" if size is None else f"{prefix}_{size:g}mm".replace(".", "p")
    if getattr(args, "empty", False):
        stem += "_empty"
    args.output.mkdir(parents=True, exist_ok=True)
    result = args.output / (stem + ".h5")
    if result.exists():
        raise FileExistsError(result)
    start = perf_counter()
    run_case(scene, args, stem)
    if args.geometry_only:
        return
    meta = dict(case=stem, solver=solver, size_mm=size, wall_seconds=perf_counter() - start)
    if solver == "dg":
        with h5py.File(result) as h:
            attrs = h["dgtd"].attrs
            meta.update(
                time_integrator=str(attrs["time_integrator"]),
                integration_dt=float(attrs.get("integration_dt", h.attrs["dt"])),
                slow_tetrahedra=int(attrs.get("slow_tetrahedra", 0)),
                lts_levels=int(attrs["lts_levels"]),
                order=int(attrs["order"]),
                geometry_order=int(attrs["geometry_order"]),
                curved_tetrahedra=int(attrs["curved_tetrahedra"]),
                tetrahedra=int(attrs["tetrahedra"]),
                mesh_hash=str(attrs["mesh_sha256"]),
                solve_seconds=float(attrs["time_loop_seconds"]),
            )
            if getattr(args, "empty", False):
                band = h["ntff/box/frequency/band"]
                far = band["far_field/cuts"]
                valid = band["rcs_valid"][:]
                meta.update(
                    frequencies_hz=band["frequencies"][:].tolist(), rcs_valid=valid.tolist()
                )
                for pol in ("co", "cross"):
                    peak = far["rcs_" + pol][:].max(axis=1)
                    if not np.isfinite(peak[valid]).all():
                        raise ValueError("Nonfinite empty-domain RCS in the valid band")
                    meta[f"max_rcs_{pol}_m2"] = [
                        float(v) if ok else None for v, ok in zip(peak, valid)
                    ]
    (args.output / (stem + ".json")).write_text(json.dumps(meta, indent=2) + "\n")


def read_fields(h, prefix="", *, azimuth=0, polar_angle=90):
    band = h[prefix + "ntff/box/frequency/band"]
    np.testing.assert_allclose(band["frequencies"][:], FREQ, rtol=1e-12)
    group = band["far_field/cuts"]
    e = np.stack([group["fields/" + comp][:] for comp in ("Etheta", "Ephi")], -1)
    if not np.isfinite(e).all() or e.shape != (len(FREQ), 2 * len(ANGLE), 2):
        raise ValueError("Incomplete far-field cut")
    d = group["directions"][:]
    phi = np.deg2rad(azimuth)
    theta = np.deg2rad(polar_angle)
    along = d @ [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    np.testing.assert_allclose(along, np.tile(np.cos(np.deg2rad(ANGLE)), 2), atol=1e-13)
    return e.reshape(len(FREQ), 2, len(ANGLE), 2)


def read_rcs(h, *, azimuth=0, polar_angle=90, index=None):
    """Validate the whole band for benchmarks or just the requested cut for plotting."""
    fields = read_fields(h, azimuth=azimuth, polar_angle=polar_angle)
    values = h["ntff/box/frequency/band/far_field/cuts/fields/rcs"][:]
    if values.shape != (len(FREQ), 2 * len(ANGLE)):
        raise ValueError("Incomplete sphere RCS cut")
    values = values.reshape(fields.shape[:-1])
    if index is not None:
        values = values[index]
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid sphere RCS cut")
    return values


def solve_time(folder, case):
    manifest = json.loads((folder / (case + ".json")).read_text())
    if "solve_seconds" not in manifest:
        manifest["solve_seconds"] = read_solve_seconds(folder / (case + ".log"))
    return manifest


def read_solve_seconds(path):
    line = re.search(r"Time taken: (.+)", path.read_text(encoding="utf-8-sig"))
    if line is None:
        raise ValueError(f"Missing solve timer in {path}")
    durations = re.findall(r"([\d.]+) (hours?|minutes?|seconds?)", line.group(1))
    if not durations:
        raise ValueError("Missing solve timer")
    seconds = {"hour": 3600, "minute": 60, "second": 1}
    return sum(float(v) * seconds[unit.rstrip("s")] for v, unit in durations)


def relative_error(test, ref):
    """Per-frequency L2 on linear cut samples, followed by equal-frequency RMS averaging."""
    return np.linalg.norm((test - ref).reshape(len(FREQ), -1), axis=1) / np.linalg.norm(
        ref.reshape(len(FREQ), -1), axis=1
    )


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def write(dest, name, cols, rows):
    with (dest / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)
