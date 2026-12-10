"""Replot PEC Mie backscatter, angular RCS error and solve time from the two published CSVs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(folder, output):
    data = pd.read_csv(folder / "absolute_rcs.csv")
    summary = pd.read_csv(folder / "comparison.csv").set_index("case")
    back = data[(data.plane == "H-plane") & (data.angle_deg == 180)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    axes[0].plot(back.GHz, 10 * np.log10(back.Mie_m2), "k-", label="PEC Mie")
    for column in data.columns[4:]:
        solver, size, _ = column.split("_")
        mm = size.removesuffix("mm").replace("p", ".")
        label = ("P2 cap " if solver == "dg" else "Yee ") + mm + " mm"
        row = summary.loc[label]
        style = "o-" if solver == "dg" else "s--"
        curve, = axes[0].plot(back.GHz, 10 * np.log10(back[column]), style, ms=3, label=label)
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
    axes[2].set(xlabel="CUDA solve time (s)", ylabel="Band RMS angular RCS error (%)", xscale="log")
    axes[2].margins(.22)
    for ax in axes:
        ax.grid(alpha=.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    fig.savefig(output / "accuracy_and_time.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    plot(args.data, args.output)
