"""Plot paired LTS cavity results and the dielectric near-source trace."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).parent / "results"
NAVY, GREEN, RUST = "#13334A", "#027768", "#B34F20"
PALE, TEXT = "#DAE4EB", "#415E72"


def _rows(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def _frame(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=TEXT, pad=6, labelsize=9.5)
    ax.set_axisbelow(True)


def comparisons():
    series = {}
    for row in _rows("optimized-lts-cuda.csv"):
        key = tuple(row[k] for k in ("mode", "floor", "n"))
        series.setdefault(key, {})[row["policy"]] = row

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    fig.subplots_adjust(left=0.16, bottom=0.22, top=0.72, right=0.97, wspace=0.18)
    fig.text(
        0.026,
        0.90,
        "Calibrated LTS-AB3 with the current hp budget",
        color=NAVY,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.026,
        0.825,
        "16 matched cavity cases   •   Ratios relative to each baseline   •   Lower is better",
        fontsize=10.5,
        color=TEXT,
    )
    panels = [
        ("loop_ms", "CUDA stepping time", [0.25, 0.5, 1, 2], (0.16, 3.1)),
        ("field_error", "Relative L² field error", [0.5, 1, 2, 5, 10, 25, 50], (0.25, 75)),
    ]
    for ax, (metric, label, ticks, bounds) in zip(axes, panels):
        _frame(ax)
        ax.set_xscale("log")
        ax.set_xlim(*bounds)
        ax.set_ylim(-0.48, 2.56)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{v:g}×" for v in ticks])
        ax.grid(axis="x", color=PALE)
        ax.axvline(1, color=NAVY, lw=1.2)
        ax.set_title(label, color=NAVY, fontsize=11, loc="left", weight="bold", pad=8)
        for i, base in enumerate(("P6", "P5", "current")):
            ratios = np.array(
                [float(s["guarded"][metric]) / float(s[base][metric]) for s in series.values()]
            )
            mid = np.median(ratios)
            ax.plot([ratios.min(), ratios.max()], [i, i], color="#A7BCCB", lw=2, zorder=1)
            ax.scatter(ratios, np.full_like(ratios, i), s=21, color="#87A7BA", zorder=2)
            color = GREEN if mid < 1 else (RUST if mid > 1 else NAVY)
            ax.scatter(mid, i, s=80, marker="D", color=color, edgecolor="white", zorder=3)
            ax.annotate(
                f"{mid:.3f}×",
                (mid, i),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
                fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
            )
    axes[0].set_yticks([0, 1, 2], ["vs uniform P6", "vs uniform P5", "vs current hp"])
    fig.text(
        0.026,
        0.046,
        "Diamonds show paired medians. Dots show individual cases. CUDA timings include RK startup and exclude setup.",
        fontsize=9.5,
        color=TEXT,
    )
    fig.savefig(ROOT / "calibrated-lts.png", dpi=180)
    plt.close(fig)


def receiver():
    rows = _rows("lts-traces.csv")
    time = np.array([float(r["time_s"]) for r in rows]) * 1e9

    def signal(label):
        return np.array([float(r[label + "_near"]) for r in rows]) / 1e3

    reference = signal("P6-half")
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 5.55), sharex=True, height_ratios=(1.7, 1))
    fig.subplots_adjust(left=0.114, bottom=0.135, top=0.745, right=0.967, hspace=0.13)
    fig.text(
        0.026,
        0.922,
        "Holding P6 near the source and first receiver",
        color=NAVY,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.026,
        0.857,
        "2.2 GHz dipole   •   Receiver 26.5 mm away   •   Guarded hp on 1,207 tetrahedra",
        fontsize=10.5,
        color=TEXT,
    )
    for ax in axes:
        _frame(ax)
        ax.set_xlim(0, 1.4)
        ax.set_xticks(np.linspace(0, 1.4, 8))
        ax.grid(color=PALE, lw=0.8)
        ax.axhline(0, color="#A6BCC6", lw=1)
    for key, label, color in [
        ("guarded-2", "Unprotected", RUST),
        ("guarded-2-12mm", "5 protected", "#BC902E"),
        ("guarded-2-25mm", "47 protected", GREEN),
    ]:
        value = signal(key)
        error = np.linalg.norm(value - reference) / np.linalg.norm(reference)
        axes[0].plot(time, value, lw=2, color=color, label=f"{label} ({error:.2%})")
        axes[1].plot(time, value - reference, lw=1.9, color=color)
    axes[0].plot(time, reference, color=NAVY, lw=1.5, ls="--", label="P6, half step")
    axes[0].set_ylabel("Ez (kV/m)", color=TEXT)
    axes[1].set_ylabel("Difference\n(kV/m)", color=TEXT)
    axes[1].set_xlabel("Time (ns)", color=TEXT)
    axes[0].legend(
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 1),
        frameon=False,
        fontsize=9.2,
        labelcolor=TEXT,
        columnspacing=1.5,
    )
    fig.savefig(ROOT / "lts-receiver.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    comparisons()
    receiver()
