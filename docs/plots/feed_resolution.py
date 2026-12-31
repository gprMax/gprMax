"""Rebuild the magnetic feed resolution figure with python -m docs.plots.feed_resolution."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


def main():
    root = Path(__file__).resolve().parents[2]
    with (root / "testing/validation/feed_polynomial.csv").open() as f:
        data = [row for row in csv.DictReader(f) if row["region"] == "outside"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 4.35), layout="constrained")
    ink, blue, amber, teal, purple = "#243548", "#2464ac", "#b65819", "#007969", "#8054a1"
    for pane in (ax, bx):
        pane.spines[["top", "right"]].set_visible(False)
        pane.spines[["bottom", "left"]].set_color("#8894a2")
        pane.tick_params(colors=ink, labelsize=9)
        pane.set_yscale("log")
        pane.grid(axis="y", color="#dde4eb", linewidth=0.85)
        pane.set_axisbelow(True)
        pane.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
    ax.set_title("Radial fit outside a circular feed", color=ink, loc="left", pad=12, weight="bold")
    span = np.linspace(0.04, 3, 350)
    for degree, color in enumerate((amber, blue, teal, purple), 1):
        error = 100 / np.cosh((degree + 1) * np.arccosh(1 + 2 / span))
        ax.plot(span, error, color=color, linewidth=2.2)
        ax.text(3.06, error[-1], f"P{degree}", color=color, weight="bold", va="center")
    ax.axhline(1, color=ink, linestyle="--", linewidth=0.9)
    ax.set(xlim=(0, 3.32), ylim=(0.01, 50), xticks=np.arange(0, 3.1, 0.5),
           xlabel=r"Radial span / radius  $h_r/a$", ylabel="Smallest peak relative error")

    bx.set_title("First layer of tetrahedra", color=ink, loc="left", pad=12, weight="bold")
    for shape, label, color in (("round", "16 sides", teal), ("square", "Square", amber)):
        for small, style in ((True, "-"), (False, "--")):
            rows = [row for row in data if row["shape"] == shape
                    and (float(row["area_mm2"]) < 4) == small]
            area = float(rows[0]["area_mm2"])
            bx.plot([int(row["order"]) for row in rows],
                    [100 * float(row["relative_L2"]) for row in rows],
                    marker="o" if small else "s", ms=5.0, mfc=color if small else "white",
                    linestyle=style, color=color, linewidth=1.8, label=f"{label}, {area:.2f} mm²")
    bx.set(xticks=range(1, 7), xticklabels=[f"P{i}" for i in range(1, 7)],
           ylim=(0.01, 12), xlabel="Field order", ylabel=r"Relative $L^2$ projection error")
    bx.legend(frameon=False, fontsize=8.6, loc="upper right", labelcolor=ink)
    fig.savefig(root / "images_shared/dgtd_feed_resolution.png", dpi=175)


if __name__ == "__main__":
    main()
