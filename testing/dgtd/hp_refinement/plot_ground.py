"""Draw the actual mixed mesh and subtracted echo from the buried-pipe benchmark."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, Patch


def plot(mesh, echoes, path):
    with h5py.File(mesh) as h:
        dg = h["dgtd"]
        cells = dg["vertices"][:, :2][dg["tri"][:]] * 1000
        degrees = dg["hp/orders"][:]
        pinned = dg["hp/protected"][:]
        targets = 1000 * dg["mesh_refinement/pass_1/targets"][:, :2]
    data = np.genfromtxt(echoes, names=True, delimiter=",")
    time = data["time_s"] * 1e9
    gate = (time >= 1.60) & (time <= 2.50)
    ref = data["reference_V_per_m"][gate]
    ink, muted, accent = "#183442", "#47606a", "#b7471c"
    colors = ["#e0e7eb", "#b9e0d5", "#1b897a"]
    labels = ["Protected P3", "P2", "P3"]
    group = np.where(pinned, 0, degrees - 1)
    fig = plt.figure(figsize=(12, 6), facecolor="white")
    fig.text(
        0.056,
        0.91,
        "Local polynomial order and the buried-pipe echo",
        fontsize=20,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.056,
        0.855,
        "Buried PEC pipe   /   1.5 GHz TM pulse   /   2.6 ns record",
        fontsize=11,
        color=muted,
    )
    ax = fig.add_axes([0.055, 0.205, 0.415, 0.535])
    ax.set_title("Accepted mesh", loc="left", pad=12, weight="bold", color=ink)
    ax.add_collection(
        PolyCollection(
            cells, facecolors=np.array(colors)[group], edgecolors="#34515b80", linewidth=0.35
        )
    )
    ax.add_patch(Circle((180, 80), 16, facecolor="white", edgecolor=ink, lw=1))
    ax.scatter(targets[:, 0], targets[:, 1], s=30, c=accent, edgecolors="white", zorder=4)
    ax.axhline(160, ls="--", lw=1.2, color=ink)
    for name, x in [("Tx", 150), ("Rx", 210)]:
        ax.scatter(x, 180, s=36, facecolor=ink, edgecolor="white", zorder=4)
        ax.text(
            x,
            190,
            name,
            ha="center",
            color=ink,
            weight="bold",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=.12", fc="white", ec="none"),
        )
    for label, y in [("Air", 170), ("Soil", 138)]:
        ax.text(8, y, label, color=ink, fontsize=9, weight="bold")
    ax.set(
        xlim=(0, 360), ylim=(0, 300), aspect="equal", xlabel="Distance (mm)", ylabel="Height (mm)"
    )
    ax.set_xticks(np.arange(0, 361, 60))
    handles = [Patch(color=c, label=l) for c, l in zip(colors, labels)]
    handles.append(plt.Line2D([], [], ls="", marker="o", color=accent, label="Size target"))
    ax.legend(
        handles=handles,
        ncol=4,
        fontsize=8,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        columnspacing=0.8,
        handlelength=1.3,
    )
    right = fig.add_axes([0.555, 0.205, 0.395, 0.535])
    right.set_title(
        "Pipe echo after background subtraction", loc="left", pad=12, weight="bold", color=ink
    )
    right.axhline(0, color="#c5d1d5", lw=1)
    right.plot(time[gate], ref, lw=3.1, color=ink, label="P4 reference")
    for case, name, color, ls in [
        ("hp_wide", "P1–P3", accent, "-"),
        ("hp_floor", "P2–P3", colors[2], "--"),
    ]:
        curve = data[case + "_V_per_m"][gate]
        error = np.linalg.norm(curve - ref) / np.linalg.norm(ref)
        right.plot(
            time[gate], curve, color=color, ls=ls, lw=2, label=f"{name}    {error:.2%} error"
        )
    right.set(xlim=(1.6, 2.5), xlabel="Time (ns)", ylabel="Electric field (V/m)")
    right.grid(axis="y", alpha=0.2)
    right.legend(frameon=False, fontsize=9, loc="upper right")
    for axis in [ax, right]:
        axis.spines[["right", "top"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color(muted)
        axis.tick_params(colors=muted, labelsize=9)
        axis.xaxis.label.set_color(ink)
        axis.yaxis.label.set_color(ink)
    fig.text(0.555, 0.064, "Errors use the full 1.60 to 2.50 ns gate.", fontsize=10, color=muted)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Path to hp_floor_present.h5 from ground.py")
    parser.add_argument("--output", type=Path, default=Path("ground.png"))
    args = parser.parse_args()
    plot(args.mesh, Path(__file__).parent / "results/ground/echoes.csv", args.output)
