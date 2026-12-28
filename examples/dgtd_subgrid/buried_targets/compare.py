"""Compare the two-target echo and CPU cost against refined P4 DGTD solutions."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import h5py
import matplotlib.pyplot as plt
import numpy as np

import gprMax as g
from examples.dgtd._shared.plot_ascan import trace
from examples.dgtd_subgrid.buried_targets.run import scene


METHODS = {"fdtd": "FDTD", "subgrid": "FDTD + DGTD", "dgtd": "DGTD"}
PRESETS = ("finer", "extra_fine")


def run_pair(folder, name, repeats, gpu):
    """Measure target runs only. Keep the same method for the soil-only background."""
    options = {"cpu_precision": "double", "hide_progress_bars": True}
    model = {"method": name}
    if name in PRESETS:
        model = dict(method="dgtd", preset=name, order=4, frequency=3e9)
        if gpu is not None:
            options.update(gpu=[gpu], gpu_precision="double")
        repeats = 1
    times = []
    for target in (False, True):
        stem = folder / f"{name}_{int(target)}"
        for _ in range(repeats if target else 1):
            shot = scene(**model, target=target)
            start = perf_counter()
            g.run(scenes=[shot], outputfile=stem, **options)
            if target:
                times.append(perf_counter() - start)
    with h5py.File(stem.with_suffix(".h5")) as out:
        count = out["dgtd"].attrs["triangles"] if "dgtd" in out else 0
    return count, times


def echoes(folder):
    """Interpolate all target and background recordings over their common time span."""
    pairs = {key: [trace(folder / f"{key}_{i}.h5") for i in (1, 0)] for key in (*METHODS, *PRESETS)}
    clocks = [t for pair in pairs.values() for t, _ in pair]
    time = np.arange(max(t[0] for t in clocks), min(t[-1] for t in clocks), 0.002)
    signals = {}
    for key, (target, background) in pairs.items():
        signals[key] = np.interp(time, *target) - np.interp(time, *background)
    return time, signals


def plot(folder, time, signals, errors, results):
    """Show the echo and the cost of improving its agreement with P4."""
    colors = ["#bf5014", "#007973", "#655698"]
    ink = "#18394c"
    fig = plt.figure(figsize=(11, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.65, 1], hspace=0.13, wspace=0.08)
    echo = fig.add_subplot(grid[0, 0])
    diff = fig.add_subplot(grid[1, 0], sharex=echo)
    ref = signals["extra_fine"]
    for (key, name), color, ls in zip(METHODS.items(), colors, ["-", "--", "-."]):
        style = dict(color=color, lw=1.9, ls=ls)
        echo.plot(time, signals[key], label=name, **style)
        diff.plot(time, signals[key] - ref, **style)
    echo.plot(time, ref, color=ink, lw=1.25, label="P4 reference")
    echo.set_title("Echo after soil subtraction", color=ink, loc="left", weight="bold")
    echo.set_ylabel(r"$E_z$ (V/m)")
    echo.legend(frameon=False, fontsize=9, loc="upper right")
    diff.set_title("Difference from the reference", color=ink, loc="left", weight="bold")
    diff.set(xlabel="Time (ns)", ylabel=r"$\Delta E_z$ (V/m)", xlim=(0, 3.2))
    for ax in [echo, diff]:
        ax.set_xticks(np.arange(0, 3.21, 0.4))
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    for row, (title, values, unit) in enumerate(
        [
            (r"Relative $L^2$ error", [errors[k] for k in METHODS], "%"),
            ("CPU time per target run", [np.median(results[k][1]) for k in METHODS], " s"),
        ]
    ):
        ax = fig.add_subplot(grid[row, 1])
        bars = ax.barh(list(METHODS.values()), values, height=0.50, color=colors)
        ax.bar_label(bars, labels=[f"{v:.2f}{unit}" for v in values], color=ink, padding=5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.42 * max(values))
        ax.set_title(title, color=ink, loc="left", weight="bold")
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.savefig(folder / "comparison.png", dpi=190)
    plt.close(fig)


def compare(folder, repeats, gpu):
    folder.mkdir(parents=True, exist_ok=True)
    results = {key: run_pair(folder, key, repeats, gpu) for key in (*METHODS, *PRESETS)}
    time, signals = echoes(folder)
    reference = signals["extra_fine"]
    errors = {
        key: 100 * np.linalg.norm(x - reference) / np.linalg.norm(reference)
        for key, x in signals.items()
    }
    with (folder / "summary.csv").open("w", newline="") as handle:
        rows = csv.writer(handle, lineterminator="\n")
        rows.writerow(
            ["case", "backend", "triangles", "relative_L2_percent", "median_wall_s", "wall_times_s"]
        )
        for key, (count, times) in results.items():
            backend = "CUDA" if key in PRESETS and gpu is not None else "CPU"
            rows.writerow(
                [key, backend, count, errors[key], np.median(times), " ".join(map(str, times))]
            )
    np.savetxt(
        folder / "echoes.csv",
        np.column_stack([time, *signals.values()]),
        header="time_ns," + ",".join(f"{key}_V_per_m" for key in signals),
        delimiter=",",
        comments="",
        fmt="%.9g",
    )
    plot(folder, time, signals, errors, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("comparison"))
    parser.add_argument("--repeats", type=int, default=3, help="Timed target runs per CPU method")
    parser.add_argument("--reference-gpu", type=int, help="CUDA device for the two P4 pairs only")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    compare(args.output, args.repeats, args.reference_gpu)
