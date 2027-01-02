"""Interleave the production CUDA stepper for every feasible GPR order trial."""

import csv
import sys
from copy import copy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g
from examples.dgtd.hp_refinement import silhouettes
from examples.dgtd.hp_refinement.run import LARGE_FACTOR, relative_error
from gprMax import config
from gprMax.dgtd import standalone
from gprMax.dgtd import standalone2d as planar
from gprMax.dgtd.hp_mesh import Clock
from gprMax.dgtd.refinement import Refinement


def stepper(plan, backend, clock):
    # This scene has one line source, one Ez monitor and no port or incident wave.
    assert Clock.capture(plan) == clock
    trial = copy(plan)
    trial.strides = plan.strides.copy()
    planar._bind(trial, trial.objects)
    eq = planar.Evolution2D(trial.op, trial.rates)
    step = planar.PlanarStepper(backend, eq, [], trial, lines=trial.sources)
    obs = planar.FieldMonitors2D(
        trial.op, trial.objects, clock.sync, clock.iterations, None
    )
    obs.bind_device(backend, step.state[: eq.field_size], prolong=eq.space.prolong)
    return step, obs


def measure(plans, backend, clock, reference, out):
    from pycuda.driver import Context

    count = 16
    warmup = 31
    size = (clock.iterations - 1 - warmup) // count
    times = np.empty((count, len(plans)))
    runners = [stepper(p, backend, clock) for p in plans]

    def advance(i, start, stop):
        step, obs = runners[i]
        for j in range(start, stop):
            obs.sample(None, j)
            step.step()
        Context.synchronize()

    for i in range(len(plans)):
        advance(i, 0, warmup)
    rng = np.random.default_rng(22)
    for b in range(count):
        start = warmup + b * size
        for i in rng.permutation(len(plans)):
            t = perf_counter()
            advance(i, start, start + size)
            times[b, i] = (perf_counter() - t) * 1e3 / size
        print("block", b, times[b].round(4))
    traces = [reference]
    with (out / "trials.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["ceiling", "triangles", "steps_per_block", "relative_l2", "median_ms"]
            + [f"ms_{j + 1}" for j in range(count)]
        )
        for i, (plan, (_, obs)) in enumerate(zip(plans, runners, strict=True)):
            advance(i, warmup + size * count, clock.iterations - 1)
            obs.sample(None, clock.iterations - 1)
            obs.read(0, clock.iterations)
            x = obs.data[:, 0, 0]
            assert np.isfinite(x).all()
            traces.append(x)
            writer.writerow(
                [
                    plan.op.spec.order,
                    plan.op.k,
                    size,
                    relative_error(reference, x),
                    np.median(times[:, i]),
                    *times[:, i],
                ]
            )
    np.savetxt(
        out / "traces.csv",
        np.column_stack(traces),
        delimiter=",",
        header="mesh,P3,P4,P5,P6",
        comments="",
    )


def main(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    plans = []
    prepare, select = Refinement._prepare_joint, Refinement._joint_trial

    def capture(self, *args):
        plan = prepare(self, *args)
        plans.append(plan)
        return plan

    def benchmark(self, report):
        clock = Clock.capture(self.selected)
        select(self, report)
        with h5py.File(folder / "targets_mesh.h5") as f:
            dg = f["dgtd"].attrs
            assert dg["mesh_sha256"] == report["hp_reference_mesh_sha256"]
            assert (clock.sync, clock.dt, clock.iterations) == (
                dg["dt"],
                dg["integration_dt"],
                len(f["rxs/rx1/Ez"]),
            )
            trace = f["rxs/rx1/Ez"][:]
        assert [plan.op.spec.order for plan in plans] == [3, 4, 5, 6]
        with standalone.cuda_backend(
            self.selected.op, config.get_model_config()
        ) as backend:
            measure(plans, backend, clock, trace, out)
        plans.clear()

    policy = g.DGTDHPRefinement(
        max_order=6,
        max_coarsening_factor=LARGE_FACTOR,
        retry_wavelength=True,
        calibration="off",
        save_trial_meshes=True,
    )
    scene = silhouettes.scene(
        True, policy, 2, window_ns=27, box="large", pilot_preset="extra_fine"
    )
    with (
        patch.object(Refinement, "_prepare_joint", capture),
        patch.object(Refinement, "_joint_trial", benchmark),
    ):
        g.run(
            scenes=[scene],
            outputfile=out / "selected",
            gpu=[0],
            log_level=40,
            hide_progress_bars=True,
        )
    with h5py.File(out / "selected.h5") as f:
        col = f["dgtd/mesh_refinement/pass_1"].attrs["hp_order_ceiling"] - 2
        expected = np.loadtxt(out / "traces.csv", skiprows=1, delimiter=",")[:, col]
        np.testing.assert_allclose(f["rxs/rx1/Ez"][:], expected, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
