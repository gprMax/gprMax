"""Compare the five interface settings on one fixed, empty DGTD insert."""

import argparse
import json
import os
import sys
from itertools import combinations, permutations
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from scipy.constants import c

import gprMax as g
from gprMax.dgtd import INTERFACE_MATCHING
from .diagnostics import write_rows

DX = 0.005
MID = 32
SIZE = np.array([8, 10, 10])
N = np.array([10, 9, 8, 7.5, 7, 6.5, 6])
STEPS = 310


def mesh(size=SIZE, spacing=DX, midpoint=MID):
    """Six Kuhn tetrahedra per cell. Use identical node and face order in all runs."""
    offsets = np.array([
        np.vstack((np.zeros(3, int), np.eye(3, dtype=int)[list(order)].cumsum(0)))
        for order in permutations(range(3))
    ])
    xyz = np.indices(size + 1).reshape(3, -1).T
    cubes = np.indices(size).reshape(3, -1).T
    vertices = cubes[:, None, None, :] + offsets
    tet = np.ravel_multi_index(np.moveaxis(vertices, -1, 0), size + 1).reshape(-1, 4)
    facets = np.concatenate([tet[:, face] for face in combinations(range(4), 3)])
    faces, counts = np.unique(np.sort(facets, axis=1), axis=0, return_counts=True)
    return dict(
        vertices=spacing * (midpoint - size // 2 + xyz),
        tet=tet,
        tet_names=np.array(["free_space"]),
        tet_group=np.zeros(len(tet), int),
        tri=faces[counts == 1],
        tri_names=np.array(["yee"]),
        tri_group=np.zeros(sum(counts == 1), int),
        gmsh_version="fixed Kuhn lattice",
    )


def run(folder, profile, angle, gpu):
    """Measure Ez upstream and downstream in the total-field region."""
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(2 * MID * DX,) * 3),
        g.Discretisation(p1=(DX,) * 3),
        g.TimeWindow(iterations=STEPS),
        g.TimeStepStabilityFactor(f=1.0),
        g.OMPThreads(n=4),
        g.PMLThickness(thickness=8),
        g.Waveform(wave_type="ricker", amp=1, freq=6e9, id="pulse"),
    ):
        scene.add(obj)
    source = dict(p1=((MID - 16) * DX,) * 3, p2=((MID + 16) * DX,) * 3, psi=90, waveform_id="pulse")
    if angle == 0:
        scene.add(g.DiscretePlaneWaveAxial(axis="x", **source))
    else:
        scene.add(g.DiscretePlaneWaveAngles(theta=90, phi=angle, **source))
    if profile != "yee":
        region = g.SubGridDGTD(
            tuple((MID - SIZE // 2) * DX), tuple((MID + SIZE // 2) * DX),
            interface_matching=profile,
        )
        # All profiles use the same affine lattice and uniform clock.
        region.add(g.DGTDMesh("coarser", max_frequency=11e9, geometry_order=1))
        region.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
        scene.add(region)
    # Use symmetric upstream and downstream patches. At 45 degrees,
    # rotate the transverse samples along the lattice diagonal.
    points = np.array([
        (x, y, z) if angle == 0 else (x - y, x + y, z)
        for x in ((-14, -13, 13, 14) if angle == 0 else (-11, -10, 10, 11))
        for y in range(-2, 3) for z in range(-2, 2)
    ])
    for i, point in enumerate(points):
        scene.add(g.Rx(id=f"r{i}", p1=tuple((MID + point) * DX), outputs=("Ez",)))
    folder.mkdir()
    with patch("gprMax.dgtd.runtime.read_mesh", side_effect=lambda *a, **kw: mesh()):
        g.run(
            scenes=[scene], outputfile=folder / "run", gpu=[gpu] if gpu is not None else None,
            gpu_precision="double", cpu_precision="double", hide_progress_bars=True, log_level=40,
        )
    with h5py.File(folder / "run.h5") as h:
        dt = float(h.attrs["dt"])
        np.testing.assert_allclose(c * dt / DX, 1 / np.sqrt(3), rtol=1e-10)
        records = []
        for i, point in enumerate(points):
            rx = h[f"rxs/rx{i + 1}"]
            np.testing.assert_allclose(rx.attrs["Position"], DX * (MID + point))
            records.append(rx["Ez"][:])
        data = np.array(records)
        if data.shape != (len(points), STEPS) or not np.isfinite(data).all():
            raise ValueError("Incomplete or nonfinite field record")
        field = dt * np.exp(-2j * np.pi * (c / (N * DX))[:, None] * dt * np.arange(STEPS)) @ data.T
        info = {"dt": dt, "requested": profile, "resolved": profile}
        if profile != "yee":
            a = h["dgtd"].attrs
            info.update(
                resolved=str(a["interface_matching"]), mesh=str(a["mesh_sha256"]),
                substeps=2 * int(a["substeps_per_half_step"]), rows=int(a["interface_matching_rows"]),
                time_integrator=str(a["time_integrator"]), geometry_order=int(a["geometry_order"]),
                version=int(a["interface_matching_version"]), phase=str(a["phase_correction"]),
                exchange_filter_s2=float(a["exchange_filter_s2"]),
            )
            if info["resolved"] != ("broadband" if profile == "auto" else profile):
                raise ValueError(f"Unexpected matching profile {info}")
    return info, field.reshape(len(N), 4, -1)


def metrics(reference, field):
    """Per-frequency upstream relative RMS field and downstream complex overlap."""
    power = np.sum(abs(reference) ** 2, axis=2)
    valid = (power > 0) & (power >= 1e-4 * power.max(axis=0))
    if not valid.all() or not np.isfinite(power).all() or not np.isfinite(field).all():
        raise ValueError("Invalid field or weak all-Yee reference")
    residual = np.sum(abs(field - reference) ** 2, axis=2) / power
    overlap = (reference.conj() * field).sum(axis=2) / power
    return np.sqrt(residual[:, :2].mean(axis=1)), overlap[:, 2:].mean(axis=1)


def compare(output, gpu):
    output.mkdir(parents=True, exist_ok=False)
    profiles = ["yee", "none", "compact", "broadband", "broadband-phase", "auto"]
    assert set(profiles[1:]) == set(INTERFACE_MATCHING)
    manifest = dict(
        pid=os.getpid(), command=sys.argv, gpu=gpu, status="running", steps=STEPS,
        spacing_m=DX, size=SIZE.tolist(), angles=[0, 45], profiles=profiles, completed={},
    )

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))

    rows = []
    save()
    try:
        for angle in manifest["angles"]:
            for profile in profiles:
                key = f"{angle}-{profile}"
                print(f"Starting {key}", flush=True)
                info, field = run(output / key, profile, angle, gpu)
                if profile == "yee":
                    reference = field
                else:
                    if info["mesh"] != manifest.setdefault("mesh", info["mesh"]):
                        raise ValueError("DG mesh changed")
                    if info["substeps"] != manifest.setdefault("substeps", info["substeps"]):
                        raise ValueError("DG clock changed")
                    if profile == "broadband":
                        automatic_reference = field
                    if profile == "auto":
                        np.testing.assert_allclose(field, automatic_reference, rtol=1e-10, atol=1e-20)
                    residual, transmitted = metrics(reference, field)
                    if profile == "none":
                        baseline = residual
                    gain = 20 * np.log10(baseline / residual)
                    if not np.isfinite(gain).all() or not np.isfinite(transmitted).all():
                        raise ValueError("Invalid comparison")
                    for n, r, db, t in zip(N, residual, gain, transmitted):
                        rows.append(dict(
                            azimuth_deg=angle, requested=profile, resolved=info["resolved"],
                            cells_per_wavelength=n, upstream_residual=r, gain_vs_whitney_dB=db,
                            transmitted_amplitude=abs(t), phase_deg=np.angle(t, deg=True),
                        ))
                manifest["completed"][key] = info
                save()
        write_rows(output / "comparison.csv", rows)
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--output", type=Path, default=Path("runs/subgrid_interface_matching/comparison"))
    args = parser.parse_args()
    compare(args.output, args.gpu)
