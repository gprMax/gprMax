"""Show matched 3D accuracy and measured stepping times for four policy choices."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    rows = np.genfromtxt(source, names=True, delimiter=",", dtype=None, encoding="utf-8")
    ink, muted = "#16314b", "#496478"
    palette = [
        ("pilot-legacy26", "Legacy hp", "#ba5328", "s"),
        ("pilot-cost26", "Cost-based hp", "#00796e", "o"),
        ("P5", "Uniform P5", "#828eb2", "D"),
        ("P6", "Uniform P6", ink, "^"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.7))
    fig.subplots_adjust(left=0.074, right=0.976, bottom=0.245, top=0.73, wspace=0.35)
    fig.text(
        0.045,
        0.89,
        "Accuracy and stepping time on graded tetrahedra",
        color=ink,
        weight="bold",
        size=20,
    )
    fig.text(
        0.045,
        0.822,
        "P2–P6 with a shared P2 pilot   /   PEC cavity   /   one quarter period   /   FP64 RK4 on TITAN RTX",
        color=muted,
        size=11,
    )
    for ax, (mode, metric, title) in zip(
        axes,
        [
            ("TM110", "field_error", r"TM$_{110}$   relative field error"),
            ("TM310", "field_error", r"TM$_{310}$   relative field error"),
            ("TM110", "loop_ms", r"TM$_{110}$   CUDA time (ms)"),
        ],
    ):
        ax.set_title(title, color=ink, weight="bold", loc="left", pad=12)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, which="both", length=0, pad=6)
        ax.grid(axis="y", color="#dce6e9")
        for policy, label, color, marker in palette:
            data = rows[(rows["mode"] == mode) & (rows["policy"] == policy)]
            x = np.arange(len(data))
            ax.semilogy(
                x,
                data[metric],
                marker=marker,
                label=label,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.7,
                ms=7.5,
                lw=2,
                zorder=4 if policy == "pilot-cost26" else 2,
            )
        ax.set_xticks(x, [f"{k:,}" for k in data["tetrahedra"]])
        ax.set_xlabel("Tetrahedra", color=muted, labelpad=7)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=4,
        frameon=False,
        labelcolor=ink,
    )
    fig.text(
        0.5,
        0.035,
        "Times are medians of three runs and exclude the field pilot, solver setup and output.",
        color=muted,
        ha="center",
        size=9.5,
    )
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)
