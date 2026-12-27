"""Plot same-case error and stepping-time ratios from the hp comparison runs."""

import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).parent / "results"


def comparisons(path, keys, candidate, controls, metrics):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {(tuple(r[k] for k in keys), r["policy"]): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate comparison keys in {path}")
    cases = sorted({case for case, _ in indexed})
    for control in controls:
        yield [
            median(
                float(indexed[case, candidate][key]) / float(indexed[case, control][key])
                for case in cases
            )
            for key in metrics
        ]


def main():
    volume = comparisons(
        ROOT / "optimized-guard.csv",
        ("mode", "n", "floor"),
        "guarded",
        ("current", "P5", "P6"),
        ("field_error", "loop_ms"),
    )
    planar = comparisons(
        ROOT / "neighbors-planar.csv",
        ("case", "method", "n"),
        "receiver_faces1",
        ("cost", "P5", "P6"),
        ("relative_l2", "loop_seconds"),
    )
    data = list(volume) + list(planar)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True)
    fig.subplots_adjust(left=0.206, bottom=0.17, top=0.74, right=0.975, wspace=0.15)
    navy = "#13334A"
    fig.text(
        0.025,
        0.91,
        "Measured hp performance against three baselines",
        color=navy,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.025,
        0.85,
        "Median of paired ratios   •   1 = same as baseline   •   Lower is better",
        fontsize=10.5,
        color="#425D72",
    )
    groups = [(0.3, 12, [0.5, 1, 2, 4, 8]), (0.3, 2.1, [0.4, 0.6, 0.8, 1, 1.5, 2])]
    y = [6, 5, 4, 2.5, 1.5, 0.5]
    for col, (ax, (low, high, ticks)) in enumerate(zip(axes, groups)):
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(-0.1, 6.6)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{v:g}×" for v in ticks])
        ax.grid(axis="x", color="#DEE7EC", linewidth=0.8)
        ax.axvline(1, color=navy, linewidth=1.1)
        ax.axhline(3.25, color="#C8D6DF", linewidth=0.8)
        ax.tick_params(length=0, labelcolor=navy, pad=6, labelsize=9.5)
        ax.spines[:].set_visible(False)
        ax.set_title(
            ["Relative L² field error", "Time stepping"][col],
            loc="left",
            weight="bold",
            color=navy,
            pad=8,
            fontsize=11,
        )
        for pos, point in zip(y, data):
            value = point[col]
            color = "#08776D" if value <= 1 else "#A34419"
            ax.plot([1, value], [pos, pos], color=color, lw=3, solid_capstyle="round")
            ax.scatter([value], [pos], color=color, s=45, zorder=3)
            ax.annotate(
                f"{value:.3f}×",
                (value, pos),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=navy,
                fontsize=9.5,
                weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.95),
            )
    axes[0].set_yticks(
        y,
        [
            f"{domain} vs {base}"
            for domain in ("3D", "2D")
            for base in ("current hp", "uniform P5", "uniform P6")
        ],
    )
    fig.text(
        0.025,
        0.036,
        "3D   Calibrated + neighbours with fallback, 16 CUDA cases      "
        "2D   Receiver + neighbours, 22 CPU cases",
        fontsize=9.5,
        color="#425D72",
    )
    fig.savefig(ROOT / "optimized.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
