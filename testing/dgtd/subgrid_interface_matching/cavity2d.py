"""Stress the public planar Yee/DG matching profiles at full host CFL.

Run from the checkout with

    python -m testing.dgtd.subgrid_interface_matching.cavity2d \
        --profiles none compact broadband --sizes 4 10 --steps 10000

A finite off-axis pulse excites a closed vacuum cavity. Monitor the positive
field norm of the whole coupled state, with every volume counted once. The
staggered host H and E fields have different sample times, so this diagnostic
oscillates even in a lossless run. Compare post-pulse windows for secular growth.
"""

import argparse
import csv
import json
from math import inf
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g
from gprMax import config
from gprMax.solvers import Solver

DX = 0.005
DT = DX / (config.c * np.sqrt(2))
FREQUENCY = config.c / (15 * DX)
RELEASE = 80
ROWS = {"none": 1, "compact": 3, "broadband": 4}


def _scene(mode, profile, size, steps):
    """Keep eight or more exterior Yee cells on each side of a square insert."""
    nx, ny = 18 + size, 16 + size
    scene = g.Scene()
    scene.add(g.DomainMode(mode=mode))
    scene.add(g.Domain(p1=(nx * DX, ny * DX, inf)))
    scene.add(g.Discretisation(p1=(DX,) * 3))
    scene.add(g.TimeStepStabilityFactor(f=1.0))
    scene.add(g.TimeWindow(iterations=steps))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.OMPThreads(n=1))
    scene.add(
        g.Waveform(id="pulse", wave_type="ricker", freq=FREQUENCY, amp=1 if mode == "TM" else DX)
    )
    source = g.HertzianDipole if mode == "TM" else g.MagneticDipole
    scene.add(
        source(
            p1=(2 * DX, 6 * DX, inf),
            polarisation="z",
            waveform_id="pulse",
            start=0,
            stop=3.2 / FREQUENCY,
        )
    )
    region = g.SubGridDGTD(
        p1=(9 * DX, 8 * DX, 0),
        p2=((9 + size) * DX, (8 + size) * DX, inf),
        interface_matching=profile,
    )
    region.add(g.DGTDMesh(max_frequency=2 * FREQUENCY, geometry_order=2))
    region.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
    scene.add(region)
    for label, x in (("corner", 9), ("inside", nx // 2), ("outside", nx - 3)):
        y = 8 if label == "corner" else ny // 2
        scene.add(
            g.Rx(p1=(x * DX, y * DX, inf), id=label, outputs=["Ez" if mode == "TM" else "Hz"])
        )
    return scene


def _energy_monitor(solver):
    """Measure host, interface and triangle contributions per invariant metre."""
    grid, runtime = solver.updates.grid, solver.dgtd
    op, link = runtime.geometry.op, runtime.geometry.link
    np.testing.assert_allclose(grid.dt, DT, rtol=1e-12, atol=0)
    if any(grid.pmls["thickness"].values()):
        raise ValueError("Cavity stability requires a closed PEC domain with no PML")
    nx, ny = grid.size[:2]
    live = op.mode.live_index
    host = []
    for magnetic, family in enumerate(("E", "H")):
        fraction = np.zeros((3, *grid.Ex.shape))
        for axis in range(3):
            name = family + "xyz"[axis]
            if name not in op.components:
                continue
            # Half-cell offsets at the physical PEC walls determine whether
            # each dual interval has length dx or dx/2.
            lengths = []
            for i, size in enumerate((nx, ny)):
                weights = np.ones(size + 1)
                if (axis == i) ^ bool(magnetic):
                    weights[-1] = 0
                else:
                    weights[[0, -1]] = 0.5
                lengths.append(weights)
            fraction[axis, :, :, live] = np.outer(*lengths)
        # The host arrays include interior DG samples and published interface
        # traces. Replace both copies with their actual fine-clock state below.
        fraction.ravel()[link.sample_h[0] if magnetic else link.sample_e[0]] = 0
        ids = link.h_ids if magnetic else link.edge_ids
        scale = DX**2 * (op.bulk.mu0 if magnetic else op.bulk.eps0)
        shared = (link.h_mass if magnetic else link.e_mass) / scale
        if link.storage is not None:
            storage = link.storage.h if magnetic else link.storage.e
            fraction.ravel()[storage.ids] = storage.mass
        fraction.ravel()[ids] = shared
        # Recover geometric fractions before checking that every active field
        # covers exactly the cavity area, including partially clipped corners.
        physical = fraction.copy()
        if link.storage is not None:
            np.testing.assert_allclose(
                physical.ravel()[storage.ids], storage.mass, rtol=1e-12, atol=0
            )
            physical.ravel()[storage.ids] = storage.fraction
        fraction.ravel()[ids] = 0
        for axis in range(3):
            name = family + "xyz"[axis]
            if name in op.components:
                area = physical[axis].sum() * DX**2 + op.mass.sum()
                np.testing.assert_allclose(area, nx * ny * DX**2, rtol=1e-11, atol=0)
                host.append(
                    (getattr(grid, name)[:, :, live], fraction[axis, :, :, live] * (0.5 * scale))
                )
    interface = 0.5 * np.r_[link.e_mass, link.h_mass]

    def sample():
        state = runtime.state
        volume = state[: op.size].reshape(op.k, op.n, 3)
        exterior = sum(np.sum(weight * values**2) for values, weight in host)
        shared = interface @ state[op.size :] ** 2
        return exterior, shared, op.energy(volume)

    return sample


def _solve(scene, prefix, steps, interval):
    """Observe completed host updates while leaving all numerical kernels intact."""
    original = Solver._solve
    rows = []

    def measure(solver, iterator):
        sample = _energy_monitor(solver)

        def sampled():
            released = None
            for i in iterator:
                yield i
                step = i + 1
                if step % interval and step not in (RELEASE, steps):
                    continue
                parts = sample()
                total = sum(parts)
                rows.append((step, *parts, total))
                writer.writerow(rows[-1])
                stream.flush()
                if step == RELEASE:
                    released = total
                if not np.isfinite(total) or (released is not None and total > 1e6 * released):
                    raise FloatingPointError(f"Runaway energy at host step {step} in {prefix}")

        original(solver, sampled())

    with prefix.with_suffix(".csv").open("w", newline="") as stream, patch.object(
        Solver, "_solve", measure
    ):
        writer = csv.writer(stream)
        writer.writerow(
            ("step", "host_J_per_m", "interface_J_per_m", "dg_J_per_m", "total_J_per_m")
        )
        g.run(
            scenes=[scene],
            outputfile=prefix,
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )
    return np.asarray(rows)


def _summary(prefix, samples, mode, profile, size, steps):
    report = dict(
        mode=mode,
        profile=profile,
        insert_cells=size,
        host_steps=steps,
        duration_s=steps * DT,
        host_dt_s=DT,
        frequency_Hz=FREQUENCY,
        drive_stop_s=3.2 / FREQUENCY,
        release_step=RELEASE,
    )
    width = (steps - RELEASE) // 10
    t = samples[:, 0]
    early, late = (t >= RELEASE) & (t < RELEASE + width), t > steps - width
    for i, name in enumerate(("host", "interface", "dg", "total"), 1):
        energy = samples[:, i]
        initial = energy[early]
        if not initial.mean() > 0 or not np.all(np.isfinite(energy)):
            raise ValueError(f"Invalid {name} energy for {prefix}")
        report[name] = dict(
            early_mean_J_per_m=float(initial.mean()),
            late_over_early=float(energy[late].mean() / initial.mean()),
            late_peak_over_early_peak=float(energy[late].max() / initial.max()),
            peak_over_early_peak=float(energy[t >= RELEASE].max() / initial.max()),
        )
    with h5py.File(prefix.with_suffix(".h5")) as h5:
        attrs = h5["dgtd"].attrs
        np.testing.assert_allclose(attrs["host_dt"], DT, rtol=1e-12, atol=0)
        if (
            attrs["interface_matching"] != profile
            or attrs["interface_matching_rows"] != ROWS[profile]
        ):
            raise ValueError(f"Requested {profile} matching was not active in {prefix}")
        if attrs["order"] != 2 or attrs["geometry_order"] != 2:
            raise ValueError(f"Expected P2/Q2 for {prefix}")
        if attrs["field_precision"] != "double" or attrs["time_integrator"] != "lts-verlet":
            raise ValueError(f"Expected double-precision LTS-Verlet for {prefix}")
        if profile != "none":
            storage = h5["dgtd/yee_storage"]
            report["mass_table"] = storage["rows"][:].tolist()
            report["trace_weight"] = float(storage.attrs["trace_weight"])
        report.update(
            mesh=str(attrs["mesh_sha256"]),
            triangles=int(attrs["triangles"]),
            rows=int(attrs["interface_matching_rows"]),
            substeps=2 * int(attrs["substeps_per_half_step"]),
        )
        for n in range(1, 4):
            rx = h5[f"rxs/rx{n}"]
            values = rx["Ez" if mode == "TM" else "Hz"][:]
            if len(values) != steps or not np.isfinite(values).all() or not abs(values).max() > 0:
                raise ValueError(f"Invalid receiver record for {prefix}")
            report[rx.attrs["Name"] + "_peak"] = float(abs(values).max())
    return report


def run(directory, sizes, modes, profiles, steps, interval, summary_only=False):
    directory.mkdir(parents=True, exist_ok=True)
    if steps <= RELEASE + 10 * interval or interval <= 0:
        raise ValueError("Provide enough post-pulse samples to compare two disjoint energy windows")
    summaries = []
    for size in sizes:
        for mode in modes:
            reference = None
            for profile in profiles:
                prefix = directory / f"{mode}_{size}_{profile}"
                metadata = prefix.with_suffix(".json")
                if summary_only:
                    samples = np.loadtxt(prefix.with_suffix(".csv"), delimiter=",", skiprows=1)
                    elapsed = json.loads(metadata.read_text())["wall_seconds"]
                else:
                    print(f"Starting {prefix.name} for {steps} Yee steps", flush=True)
                    start = perf_counter()
                    samples = _solve(_scene(mode, profile, size, steps), prefix, steps, interval)
                    elapsed = perf_counter() - start
                expected = np.unique(
                    np.r_[np.arange(interval, steps + 1, interval), RELEASE, steps]
                )
                np.testing.assert_array_equal(samples[:, 0], expected)
                row = _summary(prefix, samples, mode, profile, size, steps)
                row["wall_seconds"] = elapsed
                if reference is not None and reference != row["mesh"]:
                    raise ValueError(f"Mesh changed between profiles for {prefix}")
                reference = row["mesh"]
                metadata.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
                columns = (
                    "mode",
                    "insert_cells",
                    "profile",
                    "rows",
                    "triangles",
                    "host_steps",
                    "substeps",
                    "duration_s",
                    "mesh",
                )
                summaries.append({**{k: row[k] for k in columns}, **row["total"]})
                print(
                    f"{prefix.name}: {row['triangles']} triangles, {row['substeps']} substeps, "
                    f"late/early mean {row['total']['late_over_early']:.6g}, "
                    f"peak/early peak {row['total']['peak_over_early_peak']:.6g}, "
                    f"elapsed {row['wall_seconds']:.1f} s",
                    flush=True,
                )
    with (directory / "cavity2d.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/dgtd_2d/stability"))
    parser.add_argument("--profiles", nargs="+", choices=list(ROWS), default=list(ROWS))
    parser.add_argument("--modes", nargs="+", choices=["TM", "TE"], default=["TM", "TE"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 10])
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument(
        "--summary-only", action="store_true", help="Recompute the summary from completed records"
    )
    args = parser.parse_args()
    run(
        args.output,
        args.sizes,
        args.modes,
        args.profiles,
        args.steps,
        args.interval,
        args.summary_only,
    )
