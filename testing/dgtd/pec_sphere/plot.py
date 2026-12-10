"""Replot PEC Mie backscatter, angular RCS error and solve time from the two published CSVs."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def case_label(solver, size_mm):
    if solver == "dg":
        return f"gprMax DGTD (P2, {size_mm:g} mm cap)"
    return f"gprMax FDTD ({size_mm:g} mm)"


def mesh_colors(tags):
    palette = {"fdtd90": ("#bc855d", "#c2611c", "#8c350c"), "dg": ("#699ec0", "#347f9f", "#004f75")}
    colors = {}
    for solver, options in palette.items():
        group = (tag for tag in tags if tag.startswith(solver + "_"))
        colors.update({tag: options[i % len(options)] for i, tag in enumerate(group)})
    return colors


def plot(folder, output, time_label="CUDA solve time (s)"):
    data = pd.read_csv(folder / "absolute_rcs.csv")
    summary = pd.read_csv(folder / "comparison.csv").set_index("case")
    back = data[(data.plane == "H-plane") & (data.angle_deg == 180)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    axes[0].plot(back.GHz, 10 * np.log10(back.Mie_m2), "k-", label="Mie theory")
    colors = mesh_colors(data.columns[4:])
    labels = {}
    for column, color in colors.items():
        solver, size, _ = column.split("_")
        mm = size.removesuffix("mm").replace("p", ".")
        label = case_label(solver, float(mm))
        labels[column] = label
        row = summary.loc[label]
        style = "o-" if solver == "dg" else "s--"
        (curve,) = axes[0].plot(back.GHz, 10 * np.log10(back[column]), style, ms=3, label=label, color=color)
        error = {}
        for frequency, rows in data.groupby("GHz"):
            error[frequency] = 100 * np.linalg.norm(rows[column] - rows.Mie_m2) / np.linalg.norm(rows.Mie_m2)
        rms = np.sqrt(np.mean(np.square(list(error.values()))))
        np.testing.assert_allclose(rms, row.band_RMS_relative_cut_RCS_percent, rtol=1e-9)
        axes[1].plot(error.keys(), error.values(), style, ms=3, color=curve.get_color())
        axes[2].plot(row.solve_s, rms, style[0], color=curve.get_color())
        axes[2].annotate(mm + " mm", (row.solve_s, rms), xytext=(4, 3), textcoords="offset points", fontsize=8)
    axes[0].set(xlabel="Frequency (GHz)", ylabel="Backscatter (dBsm)")
    axes[1].set(xlabel="Frequency (GHz)", ylabel="Relative angular RCS error (%)")
    axes[2].set(xlabel=time_label, ylabel="Band RMS angular RCS error (%)", xscale="log")
    axes[2].margins(0.22)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    fig.savefig(output / "accuracy_and_time.png", dpi=150)
    plt.close(fig)

    frequencies = sorted(data.GHz.unique())
    fig, axes = plt.subplots(
        len(frequencies), 2, squeeze=False, figsize=(11, 16), sharex=True, sharey="row", layout="constrained"
    )
    for axis_row, frequency in zip(axes, frequencies):
        for ax, plane in zip(axis_row, ("H-plane", "E-plane")):
            cut = data[(data.GHz == frequency) & (data.plane == plane)].sort_values("angle_deg")
            ax.plot(cut.angle_deg, 10 * np.log10(cut.Mie_m2), color="black", lw=1.7, label="Mie theory")
            for column, color in colors.items():
                ax.plot(
                    cut.angle_deg,
                    10 * np.log10(cut[column].clip(lower=1e-30)),
                    color=color,
                    ls="-" if column.startswith("dg_") else "--",
                    lw=1,
                    label=labels[column],
                )
            ax.grid(alpha=0.2)
            ax.set_title(f"{frequency:g} GHz · {plane}")
            if plane == "H-plane":
                ax.set_ylabel("RCS (dBsm)")
            if frequency == frequencies[-1]:
                ax.set_xlabel("Scattering angle (degrees)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    fig.savefig(output / "angular_rcs.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--runs", type=Path, help="Directory containing completed DGTD or FDTD sphere runs")
    parser.add_argument("--output", type=Path, default=Path("figures/pec_sphere"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.runs:
        from testing.dgtd.pec_sphere.extract import analyze

        analyze(args.runs, args.output)
    else:
        plot(args.data, args.output)
