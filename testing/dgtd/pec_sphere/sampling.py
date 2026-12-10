"""Common observation angles and spectral normalization for the sphere benchmarks."""

import csv
import json
import re
from time import perf_counter

import gprMax as g
import h5py
import numpy as np
from testing.dgtd.runner import run_case

FREQ = np.arange(2, 5.01, 0.5) * 1e9
ANGLE = np.arange(0, 181, 3.0)
CENTER = 0.081
RADIUS = 0.016


def run_sphere(build_scene, args, solver):
    size = args.size_mm
    if not np.isfinite(size) or size <= 0:
        raise ValueError("--size-mm must be positive and finite")
    stem = f"{solver}_{size:g}mm".replace(".", "p")
    args.output.mkdir(parents=True, exist_ok=True)
    result = args.output / (stem + ".h5")
    if result.exists():
        raise FileExistsError(result)
    scene = build_scene(args.output, stem, size)
    start = perf_counter()
    run_case(scene, args, stem)
    if args.geometry_only:
        return
    meta = dict(case=stem, solver=solver, size_mm=size, wall_seconds=perf_counter() - start)
    if solver == "dg":
        with h5py.File(result) as h:
            attrs = h["dgtd"].attrs
            meta.update(
                order=int(attrs["order"]),
                tetrahedra=int(attrs["tetrahedra"]),
                mesh_hash=str(attrs["mesh_sha256"]),
                solve_seconds=float(attrs["time_loop_seconds"]),
            )
    (args.output / (stem + ".json")).write_text(json.dumps(meta, indent=2))


def receivers(owner, inside, center=CENTER, half=None):
    # In-plane E polarization (+z) gives the parallel cut in xz, perpendicular in xy.
    a = np.deg2rad(ANGLE)
    theta = np.r_[np.full(len(a), 90.0), np.rad2deg(np.arccos(np.clip(np.sin(a), -1, 1)))]
    phi = np.r_[ANGLE, np.where(ANGLE > 90, 180.0, 0.0)]
    if half is None:
        half = 0.021 if inside else 0.057
    owner.add(g.NTFFSurface(p1=(center - half,) * 3, p2=(center + half,) * 3, id="box", origin=(center,) * 3))
    if inside:
        owner.add(g.NTFFFrequencyTransform("box", "band", FREQ, save_surface_dft=False))
        owner.add(g.NTFFFarField(theta=theta, phi=phi, transform_id="band", id="cuts", outputs=("Etheta", "Ephi")))
    else:
        owner.add(g.KSIRFrequencyTransform("box", "band", FREQ, save_surface_dft=False, plane_wave_index=0))
        owner.add(
            g.KSIRFarField(theta=theta, phi=phi, transform_id="band", id="cuts", outputs=("Etheta", "Ephi", "rcs"))
        )


def read_fields(h, prefix=""):
    band = h[prefix + "ntff/box/frequency/band"]
    np.testing.assert_allclose(band["frequencies"][:], FREQ, rtol=1e-12)
    group = band["far_field/cuts"]
    e = np.stack([group["fields/" + comp][:] for comp in ("Etheta", "Ephi")], -1)
    if not np.isfinite(e).all() or e.shape != (len(FREQ), 2 * len(ANGLE), 2):
        raise ValueError("Incomplete far-field cut")
    d = group["directions"][:]
    np.testing.assert_allclose(d[:, 0], np.tile(np.cos(np.deg2rad(ANGLE)), 2), atol=1e-13)
    return e.reshape(len(FREQ), 2, len(ANGLE), 2)


def incident_power(h):
    group = h["ntff/box/frequency/band/far_field/cuts/fields"]
    # The host solver scales the physical scattered fields using its auxiliary discrete plane wave.
    # Recover exactly the spectrum used by that solver, with all strong directions as a cross-check.
    scattered = 4 * np.pi * np.sum(abs(read_fields(h)) ** 2, -1).reshape(len(FREQ), -1)
    sigma = group["rcs"][:]
    if not np.isfinite(sigma).all():
        raise ValueError("Nonfinite RCS normalization")
    power = []
    for row, field in zip(sigma, scattered):
        strong = row > max(row) * 1e-4
        norms = field[strong] / row[strong]
        np.testing.assert_allclose(norms, norms[0], rtol=5e-11, atol=0)
        power.append(np.mean(norms))
    power = np.asarray(power)
    if not np.all(power > power.max() * 1e-4):
        raise ValueError("Weak incident spectrum")
    return power


def sigma(e, inc):
    return 4 * np.pi * np.sum(abs(e) ** 2, -1) / inc[:, None, None]


def domain_rcs(h):
    t = np.arange(h.attrs["Iterations"]) * h.attrs["dt"]
    f0 = 3.5e9
    u = np.pi * f0 * (t - 0.55e-9)
    pulse = (1 - 2 * u * u) * np.exp(-u * u)
    numeric = h.attrs["dt"] * (np.exp(-2j * np.pi * FREQ[:, None] * t) @ pulse)
    exact = 2 * FREQ**2 / (np.sqrt(np.pi) * f0**3) * np.exp(-((FREQ / f0) ** 2))
    np.testing.assert_allclose(abs(numeric), exact, rtol=1e-11, atol=0)
    return sigma(read_fields(h), abs(numeric) ** 2)


def solve_time(folder, case):
    manifest = json.loads((folder / (case + ".json")).read_text())
    if "solve_seconds" in manifest:
        return manifest
    line = re.search(r"Time taken: (.+)", (folder / (case + ".log")).read_text(encoding="utf-8-sig"))
    if line is None:
        raise ValueError(f"Missing solve timer in {case}.log")
    durations = re.findall(r"([\d.]+) (hours?|minutes?|seconds?)", line.group(1))
    if not durations:
        raise ValueError("Missing solve timer")
    seconds = {"hour": 3600, "minute": 60, "second": 1}
    manifest["solve_seconds"] = sum(float(v) * seconds[unit.rstrip("s")] for v, unit in durations)
    return manifest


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
