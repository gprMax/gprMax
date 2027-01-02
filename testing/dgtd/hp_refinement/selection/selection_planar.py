"""Compare hp selectors and uniform P5/P6 against analytic PEC solutions.

A P2 solve supplies the same 33 physical field samples to both selectors.
The production trajectory restarts from the prescribed initial data. The
sparse matrix traversal count is independent of timings and includes the
full-width RK4 startup on top of the local AB3 tier refreshes. Predicted
work is the selector's nominal estimate per simulated second before dt
rounding or the step-halving sensitivity check. Work ratios use uniform
P6. Score all maps with the same pilot for the error proxy. Uniform runs
do not need that pilot to advance their fields. The fundamental TM and
TE modes use one half wave per edge. TM32 and TE23 vary the wavelength
and direction relative to the graded x mesh.
"""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.hp_selection import Sensor, error_estimates
from gprMax.dgtd.hp_work import WorkModel
from gprMax.dgtd.lts import dyadic_strides
from gprMax.dgtd.stepping2d import PlanarStepper
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.planar.run import build, cavity_modes, sample


def pulse(xy, time):
    """A right-going TE pulse with piecewise linear Ey=Hz and Ex=0."""
    amplitude = np.maximum(0, 1 - 8 * abs(xy[..., 0] - 0.25 - time))
    return np.stack((np.zeros_like(amplitude), amplitude, amplitude), axis=-1)


def problem(case, n):
    """Return grid, polarization, duration, initial and exact final fields."""
    s = np.linspace(0, 1, n + 1)
    if case == "pulse":
        # All three corners lie on mesh lines at both endpoints so physical
        # L2 error can be integrated exactly by polynomial quadrature.
        if n % 8:
            raise ValueError("Pulse cells must align with the initial and final corners")
        return (s, s[::2], "TE", 0.25, lambda xy: pulse(xy, 0), lambda xy: pulse(xy, 0.25))
    family = case[:2]
    mode = {"TM": (1, 1), "TE": (1, 1), "TM32": (3, 2), "TE23": (2, 3)}[case]
    return (
        0.2 * s + 0.8 * s**2,
        s,
        family,
        0.5 / np.hypot(*mode),
        lambda xy: cavity_modes(family, xy, mode)[0],
        lambda xy: cavity_modes(family, xy, mode)[1],
    )


def pilot_fields(grid, threads=1):
    """Run the pilot on the production mesh independently of the candidate order map."""
    x, y, family, duration, initial, _ = grid
    system = build(x, y, family, (2, 2), "rk4")
    op = system.op
    steps = max(32, int(np.ceil(duration / op.dt_limit)))
    plan = SimpleNamespace(dt=duration / steps, ticks=1, strides=None)
    stepper = PlanarStepper(OpenMP(threads), system, (), plan)
    stepper.state[:] = sample(op, initial)
    sensor = Sensor(op, np.arange(op.k))
    indices = np.rint(np.linspace(0, steps, 33)).astype(int)
    previous = 0
    for index in indices:
        for _ in range(index - previous):
            stepper.step()
        sensor.sample(stepper.fields())
        previous = index
    return sensor.finish(), steps, len(indices)


def trajectory(system, duration, initial, method, threads, substeps):
    op = system.op
    ticks = 1 if method == "rk4" else 1 << (op.spec.lts_levels - 1)
    steps = ticks * int(np.ceil(duration / (ticks * op.dt_limit)))
    # Keep tier boundaries fixed under the step-halving check.
    strides = None if method == "rk4" else dyadic_strides(op.dt_limits, duration / steps, ticks)
    steps *= substeps
    plan = SimpleNamespace(dt=duration / steps, ticks=ticks, strides=strides)
    stepper = PlanarStepper(OpenMP(threads), system, (), plan)
    stepper.state[:] = sample(op, initial)
    energy = op.energy(stepper.fields())
    start = perf_counter()
    for _ in range(steps // ticks):
        stepper.step()
    elapsed = perf_counter() - start
    matrix = system.matrix
    if strides is None:
        entries = 5 * steps * matrix.nnz
    else:
        visits = steps // strides[system.owners].astype(np.int64)
        entries = int(np.diff(matrix.indptr) @ visits) + 5 * min(steps, 2 * ticks) * matrix.nnz
    return (
        stepper.fields(),
        energy,
        {
            "steps": steps,
            "dt": plan.dt,
            "max_stride": int(max(strides)) if strides is not None else 1,
            "nnz": matrix.nnz,
            "visited_entries": entries,
            "loop_seconds": elapsed,
        },
    )


def compare(
    case, n, method, *, threads=1, policies=("legacy", "cost", "P5", "P6"), substeps=(1, 2)
):
    grid = problem(case, n)
    x, y, family, duration, initial, exact = grid
    start = perf_counter()
    indicators, pilot_steps, samples = pilot_fields(grid, threads)
    pilot_seconds = perf_counter() - start
    model = None
    for key in policies:
        automatic = key in ("legacy", "cost")
        degree = 6 if automatic else int(key[1:])
        policy = (
            _DegreePolicy(selector=key, min_order=3, refine_fraction=1 / 3)
            if automatic
            else None
        )
        start = perf_counter()
        system = build(
            x,
            y,
            family,
            (degree, degree),
            method,
            policy=policy,
            pilot=indicators if automatic else None,
        )
        build_seconds = perf_counter() - start
        op = system.op
        orders = op.hp.orders if automatic else np.full(op.k, degree)
        if model is None:
            ceiling = op if degree == 6 else build(x, y, family, (6, 6), method).op
            model = WorkModel(ceiling, None)
            uniform = model.total(6)
            estimates, _ = error_estimates(ceiling, _DegreePolicy(), indicators)
        predicted = model.total(orders)
        error_proxy = np.sqrt(estimates[model.cells, orders].sum())
        bary, weight = quadrature(2, 18)
        basis = op.ref.basis(bary)
        weights = 2 * op.mass.sum(axis=(1, 2))[:, None, None] * weight[:, None]
        reference = exact(bary @ op.xyz)
        for factor in substeps:
            final, energy, metrics = trajectory(system, duration, initial, method, threads, factor)
            difference = basis @ final - reference
            relative = np.sqrt(np.sum(weights * difference**2) / np.sum(weights * reference**2))
            if not np.isfinite(relative):
                raise FloatingPointError("Nonfinite field error")
            yield dict(
                case=case,
                method=method,
                n=n,
                triangles=op.k,
                policy=key,
                substeps=factor,
                pilot_steps=pilot_steps if automatic else 0,
                samples=samples if automatic else 0,
                **{f"p{p}": int(np.sum(orders == p)) for p in range(3, 7)},
                dofs=system.size,
                predicted_work=predicted,
                work_ratio=predicted / uniform,
                error_proxy=error_proxy,
                duration=duration,
                relative_l2=relative,
                energy_ratio=op.energy(final) / energy,
                pilot_seconds=pilot_seconds if automatic else 0,
                build_seconds=build_seconds,
                **metrics,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="Use the smallest mesh and nominal dt")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as file:
        writer = None
        cases = {"TM": (3, 4, 6), "TE": (3, 4, 6), "TM32": (4, 6), "TE23": (4, 6), "pulse": (8,)}
        for case, sizes in cases.items():
            for n in sizes[:1] if args.quick else sizes:
                for method in ("rk4", "lts-ab3"):
                    for row in compare(
                        case,
                        n,
                        method,
                        threads=args.threads,
                        substeps=(1,) if args.quick else (1, 2),
                    ):
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(
                            {k: f"{v:.12g}" if isinstance(v, float) else v for k, v in row.items()}
                        )
                        file.flush()


if __name__ == "__main__":
    main()
