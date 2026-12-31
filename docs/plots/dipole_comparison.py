"""Compare the same dipole with line, sheet and volume excitations."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator


def main():
    root = Path(__file__).resolve().parents[2]
    path = root / "testing/other_codes/cst/dgtd/dipole_comparison.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))

    def get(solver, feed):
        group = [r for r in rows if r["solver"] == solver and r["feed"] == feed]
        if solver == "CST FEM":
            limit = min(float(r["CST_delta_limit"]) for r in group)
            group = [r for r in group if float(r["CST_delta_limit"]) == limit]
        finest = min(float(r["mesh_mm"] or 0) for r in group)
        data = [r for r in group if float(r["mesh_mm"] or 0) == finest]
        return np.array(
            [[float(r[key]) for r in data] for key in ("frequency_GHz", "S11_dB", "Zin_imag_ohm")]
        )

    ink, gray = "#142e44", "#455d70"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.45))
    fig.subplots_adjust(left=0.073, right=0.98, bottom=0.225, top=0.73, wspace=0.23)
    styles = (
        ("CST FEM", "line", "CST · line*", "#994B1B", "o", "--"),
        ("CST FEM", "face", "CST · face", "#994B1B", "s", "-"),
        ("FDTD", "line", "FDTD · line", "#1869A5", "o", "--"),
        ("FDTD", "sheet", "FDTD · sheet", "#1869A5", "s", ":"),
        ("FDTD", "volume", "FDTD · volume", "#1869A5", "D", "-"),
        ("DGTD P2", "volume", "DGTD P2 · volume", "#03805D", "x", "-"),
    )
    for solver, feed, label, color, marker, ls in styles:
        freq, db, reactance = get(solver, feed)
        for ax, curve in zip(axes, (db, reactance)):
            ax.plot(
                freq,
                curve,
                label=label,
                color=color,
                marker=marker,
                ls=ls,
                linewidth=1.9,
                markersize=6,
                markeredgewidth=1.6,
                markerfacecolor="white",
                clip_on=False,
            )
    for ax, name in zip(axes, ("Reflection   |S₁₁|  (dB)", "Input reactance   Im Zᵢₙ  (Ω)")):
        ax.set_title(name, loc="left", fontsize=12, weight="bold", color=ink, pad=11)
        ax.set_xlabel("Frequency (GHz)", fontsize=10, color=gray, labelpad=8)
        ax.tick_params(colors=gray, labelsize=9.5, length=0, pad=7)
        ax.set_xticks(freq)
        ax.set_xlim(1.96, 3.04)
        ax.grid(axis="y", color="#dce5ea", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    axes[0].yaxis.set_major_locator(MultipleLocator(5))
    axes[0].set_ylim(min(axes[0].get_ylim()[0], -28), 0)
    axes[1].axhline(0, color=gray, lw=0.9, zorder=0)
    fig.text(
        0.05, 0.944, "How the feed changes a 50 mm dipole", fontsize=17, color=ink, weight="bold"
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=6,
        loc="upper left",
        bbox_to_anchor=(0.039, 0.916),
        frameon=False,
        fontsize=9.2,
        labelcolor=ink,
        handlelength=2.1,
        columnspacing=1.65,
    )
    fig.text(
        0.05,
        0.072,
        "4 mm gap   ·   50 Ω reference   ·   1.771 mm contact width for the face, "
        "sheet and volume runs   ·   Five frequencies",
        color=gray,
        fontsize=9.5,
    )
    fig.text(
        0.05,
        0.026,
        "* The CST line missed its target at four frequencies. FDTD sheet and volume "
        "use distributed current sources.",
        color=gray,
        fontsize=9.5,
    )
    fig.savefig(root / "images_shared/dipole_feed_comparison.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
