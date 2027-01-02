"""Compare the two FP64 hp RK4 implementations on the same graded PEC mesh.

Report medians of CUDA event times, including the five volume, trace and
update stages in each RK4 step. Exclude JIT compilation and initialization.
Buffer sizes count every device array requested by the two RK4 solvers,
including mesh, face and transfer tables, excluding driver and graph memory.
"""

import argparse
import csv
import sys
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax.config as config
from gprMax.dgtd.backends import CUDA
from gprMax.dgtd.cuda_graph import capture
from gprMax.dgtd.hp import configure, transfer
from gprMax.dgtd.hp_maxwell import CompactMaxwell
from gprMax.dgtd.hp_volume import PackedStages, PackedVolume
from gprMax.dgtd.reference import ReferenceTet
from gprMax.dgtd.rk4 import RK_A, RK_B
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.volume.run import cube, exact, run


class MeteredCUDA(CUDA):
    """The RK4 operators retain all these buffers for the entire step."""

    array_bytes = 0

    def buffer(self, array):
        self.array_bytes += array.nbytes
        return super().buffer(array)

    def zeros(self, size):
        self.array_bytes += int(size) * 8
        return super().zeros(size)


def solve(op, initial, compact, steps, repeats, dt, *, timings=None):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(0), dgtd_geometry=SimpleNamespace(op=op))
    started = perf_counter()
    backend = MeteredCUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
    layout = PackedVolume(op) if getattr(op, "hp", None) is not None else None
    if layout is not None and not compact:
        initial = layout.expand(initial, 0, op.k).ravel()
    state, rhs, drive = backend.buffer(initial), backend.zeros(initial.size), backend.zeros(1)
    if compact:
        action = CompactMaxwell(backend, op).bind(state, drive, rhs)
    else:
        action = backend.maxwell(op, state, drive, None, rhs)
    if layout is not None and not compact:
        update = PackedStages(backend, op, state, rhs).rk()
    else:
        update = backend.integrator(state, backend.zeros(initial.size), rhs)

    def tick():
        for a, b in zip(RK_A, RK_B):
            action()
            update(a, b, dt)

    graph = capture(backend, [tick], min_actions=1)
    step = graph or tick
    if timings is not None:
        driver.Context.synchronize()
        timings["device_setup_ms"] = 1000 * (perf_counter() - started)
    for _ in range(3):
        step()
    times = []
    start, end = driver.Event(), driver.Event()
    for _ in range(repeats):
        state.set(initial)
        start.record()
        for _ in range(steps):
            step()
        end.record()
        end.synchronize()
        times.append(end.time_since(start) / steps)
    if graph:
        graph.close()
    final = state.get()
    if compact:
        final = layout.expand(final, 0, op.k).ravel()
    return final, np.median(times), backend.array_bytes, graph is not None


def compare(op, low, placement, steps, repeats):
    high = op.spec.order
    rank = np.argsort(1 / op.faces[:, :, 3].sum(axis=1), kind="stable")
    if placement == "shuffled":
        np.random.default_rng(162).shuffle(rank)
    orders = np.full(op.k, low)
    orders[rank[-op.k // 3 :]] = high
    op.spec.hp_refinement = _DegreePolicy(orders=orders)
    hp = configure(op, [])
    initial = np.empty((int(hp.offsets[-1]), 6))
    for p in (low, high):
        ref = ReferenceTet(p)
        cells = np.flatnonzero(hp.orders == p)
        nodes = hp.offsets[cells, None] + np.arange(ref.count)
        initial[nodes] = exact(ref.nodes @ op.xyz[cells], 0.0)
    before, old_ms, old_bytes, old_graph = solve(
        op, initial.ravel(), False, steps, repeats, op.dt_limit
    )
    after, new_ms, new_bytes, new_graph = solve(
        op, initial.ravel(), True, steps, repeats, op.dt_limit
    )
    error = np.linalg.norm(after - before) / np.linalg.norm(before)
    if not error < 1e-10 or old_graph != new_graph:
        raise AssertionError(f"Inconsistent runs: {error}, graphs {old_graph} and {new_graph}")
    return dict(
        cells=op.k,
        low=low,
        high=high,
        placement=placement,
        steps=steps,
        repeats=repeats,
        graph=old_graph,
        dt=op.dt_limit,
        dof_ratio=initial.size / op.size,
        expanded_ms=old_ms,
        compact_ms=new_ms,
        speedup=old_ms / new_ms,
        expanded_bytes=old_bytes,
        compact_bytes=new_bytes,
        bytes_saved=1 - new_bytes / old_bytes,
        relative_difference=error,
    )


def advance_cuda(op, initial, steps, dt, *, repeats, timings=None):
    started = perf_counter()
    hp = getattr(op, "hp", None)
    if hp is not None:
        packed = np.empty((hp.offsets[-1], 6))
        for p in np.unique(hp.orders):
            cells = np.flatnonzero(hp.orders == p)
            if p == op.spec.order:
                values = initial[cells]
            else:
                values = transfer(3, int(p), op.spec.order)[1] @ initial[cells]
            packed[hp.offsets[cells, None] + np.arange(values.shape[1])] = values
        initial = packed
    if timings is not None:
        timings["pack_ms"] = 1000 * (perf_counter() - started)
    final, ms, size, graph = solve(
        op, initial.ravel(), hp is not None, steps, repeats, dt, timings=timings
    )
    return final, dict(loop_ms=ms * steps, array_bytes=size, graph=graph, repeats=repeats)


def cavity(sizes, repeats):
    """Run the uniform and mixed layouts for exactly a quarter period."""
    advance = partial(advance_cuda, repeats=repeats)
    for n in sizes:
        for policy in ("P3", "P4", "P5", "P6", "large45", "small56", "large56", "auto36", "auto46"):
            yield run(n, policy, 1, advance=advance)


def layouts(n, steps, repeats):
    for high, lows in ((2, (1,)), (4, (2,)), (5, (4,)), (6, (2, 4, 5))):
        op = cube(n, high)
        for low in lows:
            for placement in ("large", "shuffled"):
                yield compare(op, low, placement, steps, repeats)


def main():
    from pycuda import driver

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument(
        "--cavity", type=int, nargs="+", help="Time physical quarter periods for these mesh sizes"
    )
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.n, args.steps, args.repeats, *(args.cavity or [])) < 1:
        parser.error("n, steps and repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    driver.init()
    device = driver.Device(args.gpu)
    print(device.name(), flush=True)
    context = device.make_context()
    config.sim_config = SimpleNamespace(devices={"nvcc_opts": ["-w"]})
    try:
        with args.output.open("w", newline="") as file:
            writer = None
            rows = (
                cavity(args.cavity, args.repeats)
                if args.cavity
                else layouts(args.n, args.steps, args.repeats)
            )
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                print(row, flush=True)
    finally:
        context.pop()
        context.detach()


if __name__ == "__main__":
    main()
