"""Plot the final quadratic mesh and total field from either introductory A-scan."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch, Rectangle

INK = "#18394c"
TEAL = "#006f71"
ORANGE = "#b54c10"
SOIL = "#f9e8c9"
AIR = "#e3f4fb"
PML = "#8393a5"
MARK = "#933277"


def trace(path):
    """Return the sampled electric field with its physical time in nanoseconds."""
    with h5py.File(path) as out:
        ez = out["rxs/rx1/Ez"]
        t = ez.attrs["TimeSampleOffset"] + ez.attrs["SampleInterval"] * np.arange(ez.size)
        return 1e9 * t, ez[:]


def mesh_panel(ax, out, detail):
    dg = out["dgtd"]
    coupled = "yee_storage" in dg
    points = 1000 * dg["vertices"][:, :2]
    lo, hi = points.min(axis=0), points.max(axis=0)
    if coupled:
        # The fitted patch covers the interior part of the Yee lattice.
        step = 1000 * out.attrs["dx_dy_dz"][:2]
        nx, ny = out.attrs["nx_ny_nz"][:2]
        ax.axhspan(0, 180, color=SOIL)
        ax.axhspan(180, 360, color=AIR)
        ax.vlines(np.arange(nx + 1) * step[0], 0, 360, color="#859aa7", lw=0.36)
        ax.hlines(np.arange(ny + 1) * step[1], 0, 360, color="#859aa7", lw=0.36)

    # PEC is a hole in the mesh. Visit each quadratic edge's midside node
    # when drawing the boundaries of triangles, including those on the void.
    ax.add_patch(Rectangle(lo, *(hi - lo), fc=INK, zorder=2))
    cells = dg["tri6"][:][:, [0, 3, 1, 4, 2, 5]]
    names = dg["tri_names"].asstr()[:][dg["tri_group"][:]]
    ax.add_collection(
        PolyCollection(
            points[cells],
            fc=np.where(names == "soil", SOIL, AIR),
            ec="#418986",
            lw=0.5 if detail else 0.32,
            zorder=3,
        )
    )
    if coupled:
        ax.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec=ORANGE, lw=1.8, zorder=5))
    for x, y, w, h in [(0, 0, 360, 40), (0, 320, 360, 40), (0, 40, 40, 280), (320, 40, 40, 280)]:
        ax.add_patch(Rectangle((x, y), w, h, fc=PML, alpha=0.55, zorder=4))
    ax.axhline(180, color=INK, lw=1, zorder=4)

    def label(x, y, text, color=INK):
        ax.text(
            x,
            y,
            text,
            color=color,
            ha="center",
            va="center",
            weight="bold",
            fontsize=10,
            bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.94),
            zorder=8,
        )

    for x, text, color, marker in [(160, "Tx", ORANGE, "^"), (200, "Rx", INK, "o")]:
        ax.plot(x, 200, marker, color=color, ms=9, mec="white", mew=1.2, zorder=7)
        label(x - 9 if detail and text == "Tx" else x, 219 if detail else 224, text, color)
    if detail:
        targets = 1000 * dg["mesh_refinement/pass_1/targets"][:, :2]
        ax.scatter(*targets.T, marker="x", color=MARK, linewidths=1.8, s=40, zorder=6)
        if coupled:
            ax.set(xlim=(80, 280), ylim=(30, 230))
            label(210, 90, "Air")
        else:
            ax.set(xlim=(100, 260), ylim=(70, 230))
        x, y = (150, 110) if coupled else (180, 100)
        ax.text(x, y, "PEC", color="white", weight="bold", ha="center", va="center", zorder=6)
    else:
        ax.set(
            xlim=(0, 360), ylim=(0, 360), xticks=np.arange(0, 361, 60), yticks=np.arange(0, 361, 60)
        )
        label(180, 277, "Air")
        label(62, 112, "Soil")
        label(180, 340, "PML")
    ax.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
    ax.tick_params(colors=INK, labelsize=10)


def plot_mesh(path):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.9))
    with h5py.File(path) as out:
        coupled = "yee_storage" in out["dgtd"]
        for ax, detail in zip(axes, (False, True)):
            mesh_panel(ax, out, detail)
    titles = (
        ("Yee grid with a DGTD patch", "Two targets in one patch")
        if coupled
        else ("Standalone DGTD", "Local refinement near the source")
    )
    for ax, title in zip(axes, titles):
        ax.set_title(title, color=INK, weight="bold", pad=12, fontsize=14)
    handles = [
        Patch(fc=AIR, ec="#6194a7", label="Air"),
        Patch(fc=SOIL, ec="#af8650", label="Soil"),
        Patch(fc=INK, label="PEC"),
        Patch(fc=PML, label="PML"),
        plt.Line2D([], [], marker="x", color=MARK, lw=0, mew=2, ms=7, label="Refinement target"),
    ]
    if coupled:
        handles.append(plt.Line2D([], [], color=ORANGE, lw=2, label="Patch boundary"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=11)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(path.with_name(path.stem + "_mesh.png"), dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_trace(path):
    t, ez = trace(path)
    fig, ax = plt.subplots(figsize=(10.8, 3.25))
    ax.axhline(0, color=INK, lw=0.7)
    ax.plot(t, ez, color=TEAL, lw=2.3)
    for low, high, name, sign, offset in [
        (0.5, 1.3, "Early minimum", -1, (-0.52, 320)),
        (1.5, 2.0, "Return crest", 1, (0.49, 300)),
    ]:
        index = np.argmax(np.where((t >= low) & (t <= high), sign * ez, -np.inf))
        x, y = t[index], ez[index]
        ax.plot(x, y, "o", color=ORANGE, mec="white", ms=8)
        ax.annotate(
            f"{name}  ·  {x:.2f} ns",
            xy=(x, y),
            xytext=(x + offset[0], y + offset[1]),
            ha="center",
            va="center",
            weight="bold",
            color=INK,
            fontsize=11,
            arrowprops=dict(arrowstyle="-", color=ORANGE, shrinkB=5),
        )
    ax.set(xlim=(0, 3.2), xlabel="Time (ns)", ylabel=r"Receiver $E_z$ (V/m)")
    ax.set_xticks(np.arange(0, 3.21, 0.4))
    ax.grid(alpha=0.23)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path.with_name(path.stem + "_ascan.png"), dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="cylinder.h5 or targets.h5")
    args = parser.parse_args()
    plot_mesh(args.file)
    plot_trace(args.file)
