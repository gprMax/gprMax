"""Calibrate the affine CUDA or Metal hp operator with isolated and held-out batches.

Timings exclude setup and compilation. Use the same GPU as the production run.
The profile stores estimated microseconds per RK stage for P1 through P6.
"""

import argparse
import csv
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import nnls

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax.config as config
from gprMax.dgtd.backends import CUDA
from gprMax.dgtd.cuda_graph import capture
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_calibration import Calibration
from gprMax.dgtd.hp_maxwell import CompactMaxwell, _compile
from gprMax.dgtd.reference import ReferenceTet
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.volume.run import cube

DEGREES = range(1, 7)


def _timings(backend, action, repeats, stages):
    """Measure GPU elapsed time, excluding compilation, encoding and host submission."""
    if hasattr(backend, "metal"):
        # A command buffer has one pair of GPU timestamps. Keep the
        # repeated stage sequence in that buffer and wait before reading.
        backend.submit()
        backend.queue.synchronise()
        values = []
        for _ in range(repeats + 3):
            for _ in range(stages):
                action()
            command = backend.command
            backend.submit()
            backend.queue.synchronise()
            values.append(1e6 * (command.GPUEndTime() - command.GPUStartTime()) / stages)
        return np.asarray(values[3:])

    from pycuda import driver

    graph = capture(backend, [action] * stages)
    if graph is None:
        raise RuntimeError("DGTD calibration requires CUDA graph capture")
    try:
        for _ in range(3):
            graph()
        start, end = driver.Event(), driver.Event()
        values = []
        for _ in range(repeats):
            start.record()
            graph()
            end.record()
            end.synchronize()
            values.append(1000.0 * end.time_since(start) / stages)
    finally:
        graph.close()
    return np.array(values)


def _batches(backend, op, orders, groups, repeats, stages):
    """Time the real local Maxwell kernels, including the packed RK update."""
    op.spec.hp_refinement = _DegreePolicy(orders=orders)
    hp = configure(op, [])
    state = backend.buffer(np.random.default_rng(193).normal(size=int(hp.offsets[-1]) * 6))
    rhs, drive, residual = backend.zeros(state.size), backend.zeros(1), backend.zeros(state.size)
    operator = CompactMaxwell(backend, op)
    for cells in groups:
        apply = operator.bind(state, drive, rhs, elements=cells)
        width = int(6 * np.diff(hp.offsets)[cells].sum())
        # The update cost depends only on vector length. Use a contiguous
        # prefix for isolated receiver groups. A zero time increment keeps
        # the repeated microbenchmark at a fixed finite state.
        update = backend.integrator(state[:width], residual[:width], rhs[:width])

        def stage():
            apply()
            update(0.0, 1.0, 0.0)

        yield _timings(backend, stage, repeats, stages)


def _checkerboard(op, n):
    """Bipartition the Freudenthal tetrahedra at every interior face."""
    parity = np.indices((n,) * 3).sum(axis=0).ravel() % 2
    red = ((np.repeat(parity, 6) + np.tile([0, 1, 1, 0, 0, 1], n**3)) % 2) == 0
    other = op.plus[:, :, 0] // op.n
    k, f = np.nonzero(other >= 0)
    if not np.all(red[k] != red[other[k, f]]):
        raise ValueError("Expected a bipartite calibration mesh")
    return red, np.flatnonzero(red & np.all(other >= 0, axis=1))


def sweep(backend, op, n, repeats, stages):
    """Measure homogeneous groups and matched groups of four interior faces."""
    red, interior = _checkerboard(op, n)
    # Measure several occupancy regimes up to the full domain. For crossed
    # faces use the very same receiver IDs with and without a degree change.
    counts = np.unique(np.geomspace(16, op.k, 10).astype(int))
    groups = [np.arange(k) for k in counts]
    receivers = [interior[:k] for k in np.unique(np.geomspace(96, len(interior), 5).astype(int))]
    for p in DEGREES:
        samples = _batches(backend, op, np.full(op.k, p), groups, repeats, stages)
        for cells, values in zip(groups, samples):
            yield "volume", p, p, len(cells), values
        for q in DEGREES:
            samples = _batches(backend, op, np.where(red, p, q), receivers, repeats, stages)
            for cells, values in zip(receivers, samples):
                yield "face", p, q, len(cells), values


def fit(name, rows, *, backend="cuda"):
    """Estimate nonnegative costs from batch medians with equal relative weight."""
    volume, launch = np.zeros(7), np.zeros(7)
    face = np.zeros((7, 7))
    times = {(kind, p, q, count): float(np.median(values)) for kind, p, q, count, values in rows}
    if any(t <= 0 or not np.isfinite(t) for t in times.values()):
        raise ValueError("Expected finite, positive GPU calibration timings")
    for p in DEGREES:
        x = np.array([k for kind, a, _, k in times if kind == "volume" and a == p])
        y = np.array([times["volume", p, p, k] for k in x])
        if len(x) < 2:
            raise ValueError(f"Insufficient DGTD volume observations for P{p}")
        design = np.column_stack((x, np.ones_like(x)))
        (slope, launch[p]), _ = nnls(design / y[:, None], np.ones_like(y))
        # A batch that still fits in one wave of blocks can give a flat
        # timing curve. Floor a zero slope at 1% of the fastest observed
        # unit cost and require a 1% rise for the next degree.
        volume[p] = max(slope, 0.01 * min(y / x), volume[p - 1] * 1.01)
        for q in DEGREES:
            if p == q:
                continue
            deltas = [
                (t - times["face", p, p, k]) / (4 * k)
                for (kind, a, b, k), t in times.items()
                if (kind, a, b) == ("face", p, q)
            ]
            if not deltas:
                raise ValueError(f"Missing DGTD transfer observations for P{q} to P{p}")
            face[p, q] = max(0.0, float(np.median(deltas)))
    return Calibration(name, volume, face, launch, backend=backend)


def predict(profile, op, orders):
    other = op.plus[:, :, 0] // op.n
    k, f = np.nonzero(other >= 0)
    return (
        profile.volume[orders].sum()
        + profile.launch[np.unique(orders)].sum()
        + profile.face[orders[k], orders[other[k, f]]].sum()
    )


def holdout(backend, profile, sizes, repeats, stages):
    """Check the fitted model on unseen geometries and non-bipartite degree maps."""
    for n in sizes:
        op = cube(n, 6)
        rank = np.argsort(1 / op.faces[:, :, 3].sum(axis=1), kind="stable")
        for choices, placement in product(
            ((1, 2), (2, 4), (5, 6), (4, 5, 6), tuple(DEGREES)), ("graded", "shuffled")
        ):
            orders = np.empty(op.k, dtype=int)
            orders[rank] = np.repeat(choices, op.k // len(choices))
            if placement == "shuffled":
                np.random.default_rng(775).shuffle(orders)
            groups = [np.arange(op.k)]
            (values,) = _batches(backend, op, orders, groups, repeats, stages)
            yield n, placement, "".join(map(str, choices)), predict(profile, op, orders), values


def calibration_backend(device, op, use_metal):
    """Load the native solver kernels for a P6 calibration domain."""
    if use_metal:
        from gprMax.dgtd.metal import Metal

        print(device.name(), "Metal FP32", flush=True)
        return Metal.standalone(op, device)

    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    config.sim_config = SimpleNamespace(devices={"nvcc_opts": ["-w"]})
    grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(0), dgtd_geometry=SimpleNamespace(op=op))
    backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
    _compile(backend, {p: ReferenceTet(p) for p in DEGREES})
    print(device.name(), driver.get_driver_version(), flush=True)
    return backend


def measure(device, args):
    op = cube(args.n, 6)
    metal = getattr(args, "metal", False)
    backend = calibration_backend(device, op, metal)
    path = args.output
    path.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    samples = [f"sample{i + 1}_us" for i in range(args.repeats)]
    with path.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["kind", "receiver", "donor", "cells", "stages", *samples])
        for row in sweep(backend, op, args.n, args.repeats, args.stages):
            rows.append(row)
            writer.writerow([*row[:-1], args.stages, *row[-1]])
            out.flush()
    profile = fit(str(device.name()), rows, backend="metal" if metal else "cuda")
    profile.save(path)
    print(profile, flush=True)
    check = path.with_name(path.stem + "-validation.csv")
    errors = []
    with check.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "n",
                "layout",
                "degrees",
                "predicted_us",
                "measured_us",
                "relative_error",
                "stages",
                *samples,
            ]
        )
        for n, placement, choices, prediction, values in holdout(
            backend, profile, args.validate, args.repeats, args.stages
        ):
            median = np.median(values)
            err = abs(prediction / median - 1)
            errors.append(err)
            writer.writerow([n, placement, choices, prediction, median, err, args.stages, *values])
            out.flush()
    print(
        "Held-out stage time absolute relative error, median and maximum",
        np.median(errors),
        max(errors),
    )


def run_device(args, measure):
    if args.metal:
        import Metal

        device = Metal.MTLCreateSystemDefaultDevice()
        if device is None:
            raise RuntimeError("DGTD calibration needs an Apple Metal device")
        measure(device, args)
        return

    from pycuda import driver

    driver.init()
    device = driver.Device(args.gpu)
    context = device.make_context()
    try:
        measure(device, args)
    finally:
        context.pop()
        context.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--gpu", type=int, default=0)
    devices.add_argument("--metal", action="store_true", help="Time the default Apple GPU")
    parser.add_argument("--n", type=int, default=10, help="Calibration cube width in cells")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--stages", type=int, default=12)
    parser.add_argument("--validate", nargs="+", type=int, default=[2, 3, 4, 6, 8])
    parser.add_argument("--output", required=True, type=Path, help="Profile JSON path")
    args = parser.parse_args()
    if args.n < 5 or args.repeats < 3 or args.stages < 2 or min(args.validate) < 1:
        parser.error("Use n>=5, repeats>=3, stages>=2 and positive validation sizes")
    if args.output.suffix.lower() != ".json":
        parser.error("Output must have a .json extension")
    run_device(args, measure)


if __name__ == "__main__":
    main()
