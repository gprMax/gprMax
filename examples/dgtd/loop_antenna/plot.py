"""Plot the loop antenna reflection, radiation patterns and feed mesh."""

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.dgtd._shared.plot_antenna_comparison import draw_patterns, draw_sweeps

DATA = Path(__file__).resolve().parent / "results" / "comparison.npz"
INK = "#112f47"
TEXT = "#38576b"
BLUE = "#146291"
ORANGE = "#c85423"
FAINT = "#cad8e1"
names = ["initial", "pass_1", "pass_2"]
labels = ["Before refinement", "After pass 1", "After pass 2"]
rad = 16.56
wire = 1.38
dy = 1.656
center = np.array([rad, 0, 0])


def curve(q, n=10):
    """Interpolate each Q2 face edge through its two corners and midpoint."""
    t = np.arange(n) / n
    weights = np.vstack(((1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1))).T
    return np.concatenate(
        [weights @ q[:, idx, :] for idx in ([0, 1, 3], [3, 4, 5], [5, 2, 0])], axis=1
    )


def overview(ax, triangles):
    """View from −z with +y to the right and +x upwards."""
    ax.add_collection(
        PolyCollection(triangles, facecolors="#b0d7e7", edgecolors=INK, linewidths=0.14)
    )
    ax.add_patch(Rectangle((-3, rad - 2), 6, 4, fill=False, edgecolor=ORANGE, lw=1.7))
    ax.set(xlim=(-20, 20), ylim=(-20, 20), aspect="equal")
    ax.axis("off")


def surface(ax, q):
    """Show the curved wire mesh with one contact facing the viewer."""
    c = q[:, [0, 3, 5]].mean(axis=1)
    n = np.cross(q[:, 3] - q[:, 0], q[:, 5] - q[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    caps = np.isclose(abs(q[:, :, 1]), dy, rtol=0, atol=1e-7).all(axis=1)
    radial = c.copy()
    radial[:, :2] *= (1 - rad / np.linalg.norm(c[:, :2], axis=1))[:, None]
    radial[caps] = [0, 1, 0]
    radial[caps, 1] = -np.sign(c[caps, 1])
    n[(n * radial).sum(axis=1) < 0] *= -1
    view = np.array([0.71, 0.51, 0.52])
    view /= np.linalg.norm(view)
    right = np.cross([0, 0, 1], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    depth = (c - center) @ view
    visible = n @ view > 0
    order = np.argsort(depth)
    order = order[visible[order]]
    xy = (curve(q, 10) - center) @ np.stack([right, up], axis=1)
    light = np.array([0.55, -0.22, 0.81])
    fac = (0.26 + 0.27 * (n @ view) + 0.45 * (n @ light)).clip(0, 1)
    col = np.array([0.19, 0.5, 0.67]) + fac[:, None] * np.array([0.66, 0.42, 0.32])
    col[caps] = [1.0, 0.783, 0.542]
    ax.add_collection(
        PolyCollection(
            xy[order],
            facecolors=col[order],
            edgecolors=INK,
            linewidths=0.54,
            closed=True,
            joinstyle="round",
        )
    )
    ax.set(xlim=(-3.42, 3.42), ylim=(-2.55, 2.24))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#f2f7fa")
    for s in ax.spines.values():
        s.set_visible(False)


def section(ax, segments):
    """Draw intersections of the original Q2 tetrahedral faces with z = 0."""
    ax.set_facecolor("#f4f9fb")
    for sign in [-1, 1]:
        y = np.linspace(dy, 3.6, 112) * sign
        x1 = np.sqrt((rad - wire) ** 2 - y**2)
        x2 = np.sqrt((rad + wire) ** 2 - y**2)
        pts = np.column_stack([np.r_[y, y[::-1]], np.r_[x1, x2[::-1]]])
        ax.add_patch(
            Polygon(
                pts,
                closed=True,
                facecolor="#ffdbb4",
                edgecolor="#af5323",
                lw=0.9,
                zorder=3,
            )
        )
    ax.add_collection(
        LineCollection(segments, colors="#234d68", linewidths=0.55, capstyle="round")
    )
    ax.set(
        xlim=(-3, 3),
        ylim=(rad - 2, rad + 2),
        xticks=[-3, -2, -1, 0, 1, 2, 3],
        yticks=[15, 16, 17, 18],
    )
    ax.set_aspect("equal")
    ax.tick_params(axis="both", length=2, color=TEXT, labelsize=8.5, labelcolor=TEXT)
    for s in ax.spines.values():
        s.set_color("#a0b5c3")
    ax.set_xlabel("y (mm)", labelpad=2, color=TEXT, fontsize=9)


def draw_mesh(data):
    """Use the same scale and view for all three production meshes."""
    fig = Figure(figsize=(15.2, 8.4), facecolor="white")

    def txt(x, y, s, size=11, col=INK, bold=False, ha="left", **kw):
        return fig.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=size,
            color=col,
            weight="bold" if bold else "normal",
            **kw,
        )

    def rule(x0, x1, y):
        fig.add_artist(
            Line2D([x0, x1], [y, y], color=FAINT, lw=0.85, transform=fig.transFigure)
        )

    txt(0.028, 0.944, "Loop antenna  ·  Mesh refinement at the feed", 21, INK, True)
    txt(0.972, 0.944, "Q2 geometry    /    P2 fields", 12, TEXT, False, "right")
    rule(0.028, 0.972, 0.9)
    cols = [0.32, 0.578, 0.836]
    width = 0.228
    txt(0.028, 0.838, "Feed location", 13, INK, True)
    txt(0.028, 0.793, "3.312 mm gap", 10, TEXT)
    txt(0.028, 0.474, "Wire surface", 12, INK, True)
    txt(
        0.028,
        0.43,
        "One contact face is\nvisible in orange.",
        10,
        TEXT,
        linespacing=1.5,
    )
    txt(0.028, 0.322, "Air mesh", 12, INK, True)
    txt(0.028, 0.27, "Section at z = 0\nthrough the feed.", 10, TEXT, linespacing=1.5)
    txt(
        0.028,
        0.175,
        "The shaded regions\nare the wire ends.",
        10,
        TEXT,
        linespacing=1.5,
    )
    for j, (name, label, x) in enumerate(zip(names, labels, cols)):
        s = data["mesh_counts"][j]
        if j == 0:
            overview(fig.add_axes([0.024, 0.502, 0.155, 0.272]), data["overview_mm"])
        txt(x, 0.84, label, 14, INK, True, "center")
        txt(
            x,
            0.794,
            f"{s['tetrahedra']:,} tetrahedra in the domain",
            10.5,
            TEXT,
            False,
            "center",
        )
        ax = fig.add_axes([x - width / 2, 0.48, width, 0.29])
        surface(ax, data[name + "_surface_mm"])
        txt(
            x,
            0.451,
            f"{s['contact_triangles']} triangles on the contact face",
            10.5,
            BLUE,
            True,
            "center",
        )
        ax = fig.add_axes([x - width / 2, 0.148, width, 0.273])
        section(ax, data[name + "_section_mm"])
        if j == 0:
            ax.set_ylabel("x (mm)", labelpad=3, color=TEXT, fontsize=9)
        txt(
            x,
            0.067,
            f"{s['local_tetrahedra']:,} tetrahedra near the feed",
            10.5,
            BLUE,
            True,
            "center",
        )
    rule(0.028, 0.972, 0.044)
    txt(
        0.028,
        0.021,
        "Local counts use tetrahedron centres within a 4 × 6 × 4 mm box centred at (16.56, 0, 0) mm. Each row uses the same scale across all stages.",
        9.4,
        TEXT,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/loop_antenna"))
    parser.add_argument(
        "--dgtd",
        type=Path,
        help="Directory containing a new reflection.csv and cuts.csv",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reflection = None if args.dgtd is None else args.dgtd / "reflection.csv"
    cuts = None if args.dgtd is None else args.dgtd / "cuts.csv"
    draw_sweeps("loop_antenna", reflection).savefig(
        args.output / "reflection.png", dpi=175
    )
    draw_patterns("loop_antenna", cuts).savefig(args.output / "patterns.png", dpi=175)
    # A replacement sweep has no mesh history. Keep its plots separate from the saved mesh.
    if args.dgtd is None:
        with np.load(DATA, allow_pickle=False) as data:
            draw_mesh(data).savefig(args.output / "mesh.png", dpi=182)


if __name__ == "__main__":
    main()
