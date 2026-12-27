"""Draw the three geometry previews from the solver selection tutorial.

Run this file in the directory containing cells.vtkhdf, dgtd.dgtd.vtkhdf
and coupled.dgtd.vtkhdf. Copy the two PNG files into images_shared/.
"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, Rectangle

WALL = "#183b52"
HOST = "#486786"
MESH = "#13736f"
SEAM = "#bf4a14"


def draw_cells(ax):
    with h5py.File("cells.vtkhdf") as file:
        grid = file["VTKHDF"]
        cells = grid["CellData/Material"][0]
        dx, dy = 1000 * grid.attrs["Spacing"][:2]
    # In this two-material Yee model the built-in PEC has material ID 0.
    for j, i in np.argwhere(cells == 0):
        ax.add_patch(Rectangle((i * dx, j * dy), dx, dy, fc=WALL, ec=WALL, lw=0.4))
    x = np.arange(cells.shape[1] + 1) * dx
    y = np.arange(cells.shape[0] + 1) * dy
    ax.vlines(x, 0, y[-1], colors=HOST, lw=0.5)
    ax.hlines(y, 0, x[-1], colors=HOST, lw=0.5)


def draw_triangles(ax, name):
    with h5py.File(Path(name + ".dgtd.vtkhdf")) as file:
        grid = file["VTKHDF"]
        points = grid["Points"][:, :2] * 1000
        offsets = grid["Offsets"][:]
        starts = offsets[:-1][grid["CellData/CellDimension"][:] == 2]
        triangles = grid["Connectivity"][:][starts[:, None] + np.arange(3)]
        if name == "coupled":
            data = grid["FieldData"]
            spacing = 1000 * data["yee_grid_spacing"][:2]
            lo = data["yee_subgrid_lower"][:2] * spacing
            hi = data["yee_subgrid_upper"][:2] * spacing
            ax.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec=SEAM, lw=2.3, zorder=4))
    # This model excludes the conductor from the field mesh. Its outline is
    # the hole left after drawing the air triangles over the background.
    lo = points.min(axis=0)
    ax.add_patch(Rectangle(lo, *(points.max(axis=0) - lo), fc=WALL, zorder=2))
    ax.add_collection(PolyCollection(points[triangles], fc="#ecf8f6", ec=MESH, lw=0.55, zorder=3))


def render(detail):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8 if not detail else 3.55))
    for ax, (name, title) in zip(axes, [
        ("fdtd", "FDTD"), ("dgtd", "DGTD"), ("coupled", "FDTD with a DGTD subgrid")
    ]):
        ax.set_aspect("equal")
        ax.set_facecolor("#f2f6fb")
        ax.set_title(title, fontsize=14, weight="bold", color=WALL, pad=10)
        if name != "dgtd":
            draw_cells(ax)
        if name != "fdtd":
            draw_triangles(ax, name)
        if detail:
            ax.set(xlim=(40, 120), ylim=(33, 87))
            ax.add_patch(Circle((80, 60), 18, ec="#e59b14", lw=1.9, ls="--", fill=False, zorder=5))
            ax.set_xticks([48, 64, 80, 96, 112])
        else:
            ax.set(xlim=(0, 160), ylim=(0, 120))
            ax.set_xticks([0, 40, 80, 120, 160])
            for x, label in [(28, "Tx"), (132, "Rx")]:
                ax.plot(x, 60, "o", color=WALL, mec="white", ms=8, zorder=5)
                ax.text(x, 70, label, ha="center", color=WALL, weight="bold", zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.set_xlabel("x (mm)")
        ax.tick_params(labelsize=10, length=3)
        for spine in ax.spines.values():
            spine.set_color(WALL)
    axes[0].set_ylabel("y (mm)")
    fig.tight_layout(pad=0.6, w_pad=1.2)
    fig.savefig("solver_mesh_detail.png" if detail else "solver_meshes.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    render(detail=False)
    render(detail=True)
