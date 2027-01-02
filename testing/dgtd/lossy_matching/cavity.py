"""Pulse a homogeneous closed PEC cavity and track the full coupled state at full Courant.

The positive field norm uses the actual storage masses and counts each volume once.
Its slow magnetic fields are half a host step behind E. This diagnostic measures
growth without assuming a lossless invariant. Probe traces retain every host step.
"""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g
from gprMax import config
from gprMax.dgtd.geometry import mass_matrices
from gprMax.solvers import Solver
from testing.dgtd.subgrid_interface_matching.compare import mesh
from testing.dgtd.subgrid_stability.run_dgtd import _exterior_fractions

from .profiles import use_profile, weights


def _scene(er, se, dx, steps, frequency, stop, source_x=1):
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(16 * dx,) * 3),
        g.Discretisation(p1=(dx,) * 3),
        g.TimeStepStabilityFactor(f=1.0),
        g.TimeWindow(iterations=steps),
        g.OMPThreads(n=1),
        g.PMLThickness(thickness=0),
        g.Material(id="medium", er=er, mr=1, se=se, sm=0),
        g.Box(p1=(0.0,) * 3, p2=(16 * dx,) * 3, material_id="medium"),
        g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=frequency),
        g.HertzianDipole(
            p1=(source_x * dx, 7 * dx, 6 * dx),
            polarisation="z",
            waveform_id="pulse",
            start=0,
            stop=stop,
        ),
    ):
        scene.add(obj)
    for label, x in (("shared", 6), ("center", 8), ("exterior", 13)):
        scene.add(g.Rx(id=label, p1=(x * dx, 8 * dx, 7 * dx), outputs=("Ez", "Hy")))
    region = g.SubGridDGTD((6 * dx,) * 3, (10 * dx,) * 3, interface_matching="auto")
    region.add(g.DGTDMesh("coarser", max_frequency=3 * frequency, geometry_order=1))
    region.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
    scene.add(region)
    return scene


def _energy_monitor(solver, er, dx, gpu):
    """Precompute positive diagonal Yee weights and the DG polynomial mass in SI units."""
    grid, runtime = solver.updates.grid, solver.dgtd
    op, link = grid.dgtd_geometry.op, grid.dgtd_geometry.link
    mass = mass_matrices(op, np.arange(op.k))
    material = 0.5 / op.bulk.inverse_mass(np.arange(op.k))
    e, h = np.asarray(_exterior_fractions(grid.Ex.shape, link))
    if link.storage is not None:
        for volume, storage in ((e, link.storage.e), (h, link.storage.h)):
            np.testing.assert_array_equal(volume.ravel()[storage.ids], storage.fraction)
            volume.ravel()[storage.ids] = storage.mass
    e *= 0.5 * dx**3 * er * config.e0
    h *= 0.5 * dx**3 * config.m0
    # Count the fine-clock values separately. The H published to the host is a
    # filtered midpoint that must not replace the actual magnetic state here.
    edge_e = e.ravel()[link.edge_ids]
    edge_h = h.ravel()[link.h_ids]
    e.ravel()[link.edge_ids] = 0
    h.ravel()[link.h_ids] = 0
    host_weights = dict(zip(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), (*e, *h)))

    def sample():
        state = runtime.state if gpu is None else runtime.state.get()
        boundary = runtime.boundary_h if gpu is None else runtime.boundary_h.get()
        u = state[: op.size].reshape(op.k, op.n, 6)
        dg = np.sum(np.einsum("knc,knc->kc", u, mass @ u) * material)
        shared = edge_e @ state[op.size :] ** 2 + edge_h @ boundary**2
        host = 0.0
        for name, weight in host_weights.items():
            field = getattr(grid, name) if gpu is None else getattr(grid, name + "_dev").get()
            host += np.sum(weight * field**2)
        return host, shared, dg

    return sample


def _solve(scene, prefix, rows, steps, interval, er, dx, gpu, release, transverse=None):
    """Write in-progress post-step energies, including the first source-free step."""
    lattice = mesh(size=np.full(3, 2), spacing=2 * dx, midpoint=4)
    lattice["tet_names"] = np.array(["medium"])
    original = Solver._solve
    samples = []

    def measure(solver, iterator):
        sample = _energy_monitor(solver, er, dx, gpu)

        def sampled():
            for i in iterator:
                yield i
                n = i + 1
                if n % interval and n not in (release, steps):
                    continue
                host, shared, dg = sample()
                total = host + shared + dg
                row = n, host, shared, dg, total
                writer.writerow(row)
                stream.flush()
                if not np.isfinite(total):
                    raise FloatingPointError(f"Nonfinite energy at host step {n}")
                samples.append(row)

        original(solver, sampled())

    with (
        prefix.with_suffix(".csv").open("x", newline="") as stream,
        patch("gprMax.dgtd.runtime.read_mesh", return_value=lattice),
        patch.object(Solver, "_solve", measure),
        use_profile(rows, transverse),
    ):
        writer = csv.writer(stream)
        writer.writerow(("step", "host_J", "shared_J", "dg_J", "total_J"))
        g.run(
            scenes=[scene],
            outputfile=prefix,
            cpu_precision="double",
            gpu_precision="double",
            gpu=None if gpu is None else [gpu],
            hide_progress_bars=True,
            log_level=40,
        )
    return np.asarray(samples)


def _summary(path, rows, steps, er, se, dt, release, samples):
    """Compare the final tenth of the source-free interval to the initial tenth."""
    width = (steps - release) // 10
    step = samples[:, 0]
    early = (step >= release) & (step < release + width)
    late = step > steps - width
    report = {}
    for column, name in enumerate(("host", "shared", "dg", "total"), start=1):
        energy = samples[:, column]
        peak = energy[early].max()
        if not peak > 0:
            raise ValueError(f"Missing post-pulse energy in {name}")
        report[f"{name}_early_peak_J"] = peak
        report[f"{name}_late_over_early"] = energy[late].max() / peak
        report[f"{name}_post_over_early"] = energy[step >= release].max() / peak

    with h5py.File(path) as f:
        np.testing.assert_allclose(f.attrs["dt"], dt, rtol=1e-12, atol=0)
        dg = f["dgtd"]
        attrs = dg.attrs
        np.testing.assert_allclose(dg["volume_properties"][0], [er, se, 1, 0])
        if rows is None:
            assert attrs["interface_matching"] == "none" and "yee_storage" not in dg
        else:
            np.testing.assert_array_equal(dg["yee_storage/rows"][:], rows)
        report.update(
            mesh=str(attrs["mesh_sha256"]),
            profile=str(attrs["interface_matching"]),
            backend=str(attrs["backend"]),
            fine_steps=2 * int(attrs["substeps_per_half_step"]),
            slow_tetrahedra=int(attrs["slow_tetrahedra"]),
            window_steps=width,
        )
        for index, name in enumerate(("shared", "center", "exterior"), 1):
            rx = f[f"rxs/rx{index}"]
            if rx.attrs["Name"] != name:
                raise ValueError(f"Expected receiver {name} at index {index}")
            for component in ("Ez", "Hy"):
                u = np.abs(rx[component][:])
                if u.size != steps or not np.isfinite(u).all() or not u.max() > 0:
                    raise ValueError(f"Invalid {name} {component} trace")
                key = f"{name}_{component}"
                report[f"{key}_peak"] = u.max()
                report[f"{key}_late_over_peak"] = u[-width:].max() / u.max()
    return report


def main():
    """Run one material and spacing for the requested row counts in separate files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--er", type=float, default=4.0)
    parser.add_argument("--se", type=float, default=0.005, help="Electric conductivity in S/m")
    parser.add_argument("--dx", type=float, default=0.003, help="Cubic Yee spacing in metres")
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--rows", nargs="+", type=int, choices=(0, 3, 4), default=[0, 3, 4])
    parser.add_argument("--joint", action="store_true", help="Use the joint pulse and planar fits")
    args = parser.parse_args()
    er, se, dx = args.er, args.se, args.dx
    if not np.isfinite([er, se, dx]).all() or min(er, dx) <= 0 or se < 0:
        parser.error("Use finite positive er and dx and finite nonnegative se")
    dt = dx / (np.sqrt(3) * config.c)
    # Keep 16 cells per lossless material wavelength at the Ricker peak.
    # The established cavity pulse ends at 3.2 periods, well into its tail.
    frequency = config.c / (16 * dx * np.sqrt(er))
    stop = 3.2 / frequency
    # The dipole is active through i * dt <= stop. Log n = i + 1 after each step.
    release = int(np.floor(stop / dt)) + 2
    if args.interval < 1 or args.steps < release + 10 * args.interval:
        parser.error("Use a positive interval and at least ten intervals after the pulse")
    args.output.mkdir(parents=True, exist_ok=True)
    for count in args.rows:
        prefix = args.output / f"rows{count}"
        rows = weights(count, er, se, dx, args.joint)
        scene = _scene(er, se, dx, args.steps, frequency, stop)
        print(f"Starting {args.steps} host steps with {count} matching rows", flush=True)
        samples = _solve(scene, prefix, rows, args.steps, args.interval, er, dx, args.gpu, release)
        report = _summary(prefix.with_suffix(".h5"), rows, args.steps, er, se, dt, release, samples)
        report.update(
            er=er,
            se=se,
            dx=dx,
            rows=count,
            steps=args.steps,
            interval=args.interval,
            dt_s=dt,
            frequency_Hz=frequency,
            release_step=release,
        )
        prefix.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Late/early total energy {report['total_late_over_early']:.6g}", flush=True)


if __name__ == "__main__":
    main()
