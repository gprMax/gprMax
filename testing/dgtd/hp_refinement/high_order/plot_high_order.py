"""Plot measured quarter-period error and CUDA time from compact.py --cavity."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    data = np.genfromtxt(source, names=True, delimiter=",", dtype=None, encoding="utf-8")
    ink, muted, teal, rust = "#173344", "#4c6673", "#007c71", "#b65023"
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=0.085, right=0.90, bottom=0.215, top=0.72, wspace=0.55)
    fig.text(0.055, 0.89, "Where P6 helps in a smooth field", fontsize=20, weight="bold", color=ink)
    fig.text(
        0.055,
        0.825,
        r"Graded PEC cube   /   TM$_{110}$ mode   /   one quarter period   /   FP64 RK4 on TITAN RTX",
        fontsize=11,
        color=muted,
    )
    for axis in (ax, bar):
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=muted, length=0, pad=6)
        axis.set_axisbelow(True)

    ax.set_title("Relative field error", loc="left", color=ink, weight="bold", pad=12)
    for key, label, color, marker in (
        ("small56", "P6 on smallest third", rust, "s"),
        ("large56", "P6 on largest third", teal, "o"),
        ("P6", "Uniform P6", ink, "^"),
    ):
        rows = data[data["policy"] == key]
        ax.semilogy(
            np.arange(len(rows)),
            rows["field_error"],
            label=label,
            color=color,
            marker=marker,
            lw=2.1,
            ms=6,
        )
    ax.grid(axis="y", color="#dce6e9")
    ax.set_xticks(np.arange(len(rows)), [f"{k:,}" for k in rows["tetrahedra"]])
    ax.set_xlabel("Tetrahedra", color=muted, labelpad=6)
    ax.legend(
        ncol=3,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.08, -0.42),
        labelcolor=ink,
        fontsize=9.5,
        handlelength=1.4,
        columnspacing=1.5,
    )
    finest = data[data["n"] == data["n"].max()]
    bar.set_title(
        f"Time for {finest['tetrahedra'][0]:,} tetrahedra",
        loc="left",
        color=ink,
        weight="bold",
        pad=12,
    )
    cases = ("P4", "P5", "small56", "large56", "P6")
    labels = ("Uniform P4", "Uniform P5", "P6 on smallest", "P6 on largest", "Uniform P6")
    times = [finest["loop_ms"][finest["policy"] == key][0] / 1000 for key in cases]
    bars = bar.barh(labels, times, color=["#a9bbc3", "#7895a2", rust, teal, ink], height=0.63)
    bar.bar_label(bars, fmt="%.2f s", color=ink, padding=6, fontsize=10)
    bar.invert_yaxis()
    bar.set_xlim(0, max(times) * 1.18)
    bar.grid(axis="x", color="#e7eef0")
    bar.set_xlabel("Median GPU time in seconds", color=muted, labelpad=6)
    fig.text(
        0.571, 0.052, "Both mixed cases use P5 on the remaining cells.", color=muted, fontsize=10
    )
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).parent / "results"
    parser.add_argument("--source", type=Path, default=folder / "high-order-cuda.csv")
    parser.add_argument("--output", type=Path, default=folder / "high-order.png")
    args = parser.parse_args()
    plot(args.source, args.output)
