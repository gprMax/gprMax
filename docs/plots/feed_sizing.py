"""Plot the cavity accuracy and local stepping study from the retained probe data."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    root = Path(__file__).resolve().parents[2]
    with (root / "testing/validation/feed_sizing.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["promote"] == "none"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.05), layout="constrained")
    ink = "#233746"
    for ax, title, scale in zip(
        axes,
        ("Exterior magnetic field", "Input reflection", "Time-stepping work"),
        ("Relative error on 144 probes", r"Absolute error in $S_{11}$", "Million cell updates per ns"),
    ):
        ax.set_title(title, color=ink, weight="bold", loc="left", pad=10, fontsize=11.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#82909c")
        ax.set_axisbelow(True)
        ax.grid(axis="y", which="major", color="#d7e1e6")
        ax.tick_params(colors=ink, labelsize=9)
        ax.set_yscale("log")
        ax.set(xlim=(3.65, 0.65), xticks=(3.5, 2.75, 2.25, 1.75, 1.25, 0.8))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
        ax.set_xlabel("Feed mesh target (mm)", color=ink)
        ax.set_ylabel(scale, color=ink)
    for p, local, label, color, marker in (
        (1, False, "P1 uniform", "#b6571a", "s"),
        (1, True, "P1 local", "#2464ac", "o"),
        (2, True, "P2 local", "#007969", "^"),
    ):
        groups = {}
        for row in rows:
            if int(row["base_order"]) != p:
                continue
            h = float(row["feed_h_mm"])
            if float(row["h_mm"]) == (3.5 if local else h):
                groups.setdefault(h, []).append(row)
        size = sorted(groups, reverse=True)
        for ax, key, factor in zip(axes, ("ring_norm", "S11_error", "updates_per_ns"), (100, 1, 1e-6)):
            values = [max(float(r[key]) for r in groups[h]) * factor for h in size]
            ax.plot(size, values, label=label, marker=marker, color=color,
                    lw=1.9, ms=5, markeredgewidth=1.3, mfc=color if local else "white")
    axes[0].set_yticks([0.1, 0.3, 1, 3, 10])
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=ink)
    axes[2].set_yticks([4, 10, 30, 100, 300])
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    fig.savefig(root / "images_shared/dgtd_feed_sizing.png", dpi=160)


if __name__ == "__main__":
    main()
