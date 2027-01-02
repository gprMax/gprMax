"""Validate the LTS-Verlet sphere cavity and display its post-pulse invariant."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from testing.dgtd.subgrid_stability.plot import check_case, energy_summary, read_trace


def collect(folder):
    m = json.loads((folder / "manifest.json").read_text())
    if m["status"] != "complete" or m["orders"] != [r["order"] for r in m["completed"]]:
        raise ValueError("Incomplete order sweep")
    frames, rows = [], []
    for r in m["completed"]:
        p, q = r["order"], r["geometry_order"]
        tag = f"p{p}_q{q}"
        path = folder / tag / f"dgtd_subgrid_p{p}.json"
        report = json.loads(path.read_text())
        if (
            report["interface_matching"] != "broadband"
            or report["host_steps_requested"] != m["steps"]
            or report["sample_interval"] != m["interval"]
            or report["lts_levels"] != 4
            or report["mesh_hash"] != r["mesh_hash"]
            or report["geometry_order"] != q
        ):
            raise ValueError(f"Unexpected run configuration in {tag}")
        check_case("sphere", report, path, "lts-verlet")
        trace = read_trace(path, report)
        row = energy_summary(tag, trace, report, path)
        np.testing.assert_allclose(
            row["max_invariant_deviation"], r["max_relative_invariant_deviation"], atol=3e-16
        )
        rows.append(row)
        trace.insert(0, "case", tag)
        frames.append(trace)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(rows)


def plot(data, summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), layout="constrained")
    for row in summary.itertuples():
        trace = data[(data.case == row.case) & (data.time_s >= 2e-9)]
        t = trace.time_s * 1e9
        for ax, name, scale in zip(
            axes, ("exclusive_leapfrog_energy_J", "modified_energy_J"), (100, 1e15)
        ):
            values = trace[name]
            variation = scale * (values / values[t <= 6].median() - 1)
            ax.plot(
                t,
                variation,
                label=f"P{row.order}/Q{row.geometry_order}",
                lw=1.1,
                color="#006c75" if len(summary) == 1 else None,
            )
    for ax, title, units in zip(
        axes, ("Field energy", "Discrete invariant"), ("Change (%)", "Relative change (×10⁻¹⁵)")
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set(xlabel="Time (ns)", ylabel=units)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    if len(summary) > 1:
        axes[0].legend(frameon=False)
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    output = args.output or args.runs or folder / "figures"
    output.mkdir(parents=True, exist_ok=True)
    source = output if args.runs else folder / "results"
    samples = source / "sphere_energy.csv"
    report = source / "sphere_summary.csv"
    if args.runs:
        traces, rows = collect(args.runs)
        traces.to_csv(samples, index=False, float_format="%.17g", lineterminator="\n")
        rows.to_csv(report, index=False, float_format="%.17g", lineterminator="\n")
    plot(
        pd.read_csv(samples, float_precision="round_trip"),
        pd.read_csv(report),
        output / "sphere_energy.png",
    )
