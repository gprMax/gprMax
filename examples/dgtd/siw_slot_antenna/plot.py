"""Compare the SIW slot antenna reflection and directivity in DGTD and CST."""

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.dgtd._shared.plot_antenna_comparison import draw_patterns, draw_sweeps


def edges(cells):
    # Each Q2 triangle has three corner points and three midside nodes.
    points = cells[:, [[0, 1, 3], [3, 4, 5], [5, 2, 0]]]
    u = np.linspace(0, 1, 8)
    w = np.column_stack(((1 - u) * (1 - 2 * u), 4 * u * (1 - u), u * (2 * u - 1)))
    return w @ points


def draw_mesh(data, *, history=True):
    """Compare the recorded Q2 meshes at a fixed scale on the top conductor."""
    navy, mesh = "#112f47", "#365d73"
    blue, rust = "#1c64ac", "#bc4d18"
    stats = {row["stage"]: row for row in data["mesh_stats"]}
    if history:
        title = "Two refinement passes"
        subtitle = "9.84 mm taper   ·   Q2 surface mesh   ·   Each pilot adds local size constraints before remeshing the antenna"
        cases = [
            ("initial", "Before refinement"),
            ("pass_1", "After pass 1"),
            ("pass_2", "After pass 2"),
        ]
    else:
        title = "Local edge targets"
        subtitle = "9.84 mm taper   ·   Final Q2 surface meshes after two passes   ·   All three P2 runs start from the same mesh"
        cases = [
            ("edge_045", "0.45 mm target"),
            ("pass_2", "0.15 mm target"),
            ("edge_010", "0.10 mm target"),
        ]
    f = Figure(figsize=(12.4, 8.3), facecolor="white")
    f.text(
        0.065,
        0.946,
        "SIW slot antenna    /    " + title,
        color=navy,
        fontsize=19,
        weight="bold",
    )
    f.text(0.065, 0.909, subtitle, color=mesh, fontsize=11)
    views = [
        ((-16.95, -12.55), (-0.07, 2.55), blue, "A    Start of the taper"),
        ((-0.28, 4.12), (0.16, 2.78), rust, "B    Start of the slot"),
    ]
    overview = f.add_axes([0.064, 0.661, 0.418, 0.212])
    overview.set_aspect("equal")
    overview.set(xlim=(-19.3, 10.7), ylim=(-5.65, 5.65))
    overview.add_patch(
        Rectangle((-18.86, -5.33), 29.11, 10.66, fc="#f3f6f8", ec="#b2c4cf", lw=0.95)
    )
    tri = edges(data["mesh_pass_2_mm"])
    overview.add_collection(
        PolyCollection(
            tri.reshape(-1, 24, 2),
            facecolors="#bed1de",
            edgecolor="#bed1de",
            linewidths=0.45,
        )
    )
    overview.add_collection(
        LineCollection(tri.reshape(-1, 8, 2), linewidths=0.16, colors=mesh, alpha=0.72)
    )
    overview.set_axis_off()
    for i, (xlim, ylim, color, title) in enumerate(views):
        overview.add_patch(
            Rectangle(
                (xlim[0], ylim[0]),
                np.ptp(xlim),
                np.ptp(ylim),
                fc="#ffffff6b",
                ec=color,
                lw=1.65,
            )
        )
        overview.text(
            np.mean(xlim),
            ylim[1] + 0.47,
            title[0],
            color=color,
            ha="center",
            va="bottom",
            weight="bold",
            size=10,
        )
        f.text(
            0.505, 0.827 - i * 0.057, title, color=color, weight="bold", fontsize=12.5
        )
        f.text(
            0.723,
            0.827 - i * 0.057,
            ["From the straight strip to the taper", "From the lid to the open slot"][
                i
            ],
            color=navy,
            fontsize=10.3,
        )
    f.text(
        0.505,
        0.709,
        "Each window shows 4.40 × 2.62 mm of the top conductor.",
        color=mesh,
        fontsize=10.7,
    )
    f.text(
        0.505,
        0.675,
        "Both pilots use P1 fields and the same 0.15 mm target."
        if history
        else "The 0.15 mm mesh is identical for P2 and P3.",
        color=mesh,
        fontsize=10.7,
    )
    f.add_artist(
        Line2D(
            [0.065, 0.965],
            [0.639, 0.639],
            color="#cedfe8",
            lw=1.15,
            transform=f.transFigure,
        )
    )
    for i, (key, label) in enumerate(cases):
        cells = data[f"mesh_{key}_mm"]
        row_stats = stats[key]
        left = 0.076 + i * 0.305
        f.text(left, 0.595, label, weight="bold", color=navy, fontsize=14)
        f.text(
            left,
            0.56,
            f"{row_stats['tetrahedra']:,} tetrahedra",
            color=mesh,
            fontsize=10.5,
        )
        for row, (xlim, ylim, color, title) in enumerate(views):
            ax = f.add_axes([left, 0.328 - row * 0.263, 0.274, 0.228])
            ax.set_aspect("equal")
            ax.set(xlim=xlim, ylim=ylim)
            ax.set_facecolor("#fafbfd")
            keep = (
                (cells.max(axis=1) >= [xlim[0], ylim[0]])
                & (cells.min(axis=1) <= [xlim[1], ylim[1]])
            ).all(axis=1)
            tri = edges(cells[keep])
            ax.add_collection(
                PolyCollection(
                    tri.reshape(-1, 24, 2), facecolors="#e3eef5", edgecolor="none"
                )
            )
            ax.add_collection(
                LineCollection(
                    tri.reshape(-1, 8, 2), linewidths=0.50, colors=mesh, alpha=0.88
                )
            )
            if row == 0:
                ax.plot(
                    [xlim[0], -14.76, xlim[1]],
                    [1.23, 1.23, 1.23 + 1.066 * (xlim[1] + 14.76) / 9.84],
                    lw=1.6,
                    c=color,
                )
            else:
                ax.plot(
                    [xlim[1], 0.82, 0.82, xlim[1]],
                    [1.066, 1.066, 1.886, 1.886],
                    lw=1.6,
                    c=color,
                )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#c0d1dc")
            if i == 0:
                ax.text(
                    -0.089,
                    0.5,
                    title[0],
                    color=color,
                    fontsize=14,
                    weight="bold",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
        f.text(
            left,
            0.036,
            f"{row_stats['slot_edges']} slot edges   ·   median {row_stats['median_mm']:.3f} mm",
            color=navy,
            fontsize=10.3,
        )
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/siw_slot_antenna"))
    for solver in ("dgtd", "cst"):
        parser.add_argument(
            f"--{solver}",
            type=Path,
            help=f"Directory containing {solver.upper()} reflection.csv and cuts.csv",
        )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for plot, source, output in (
        (draw_sweeps, "reflection.csv", "reflection.png"),
        (draw_patterns, "cuts.csv", "patterns.png"),
    ):
        dgtd = None if args.dgtd is None else args.dgtd / source
        cst = None if args.cst is None else args.cst / source
        figure = plot("siw_slot_antenna", dgtd, cst=cst)
        figure.savefig(args.output / output, dpi=175)

    # Custom DGTD exports may use a different mesh.
    if args.dgtd is None:
        path = Path(__file__).resolve().parent / "results" / "comparison.npz"
        with np.load(path, allow_pickle=False) as data:
            for name, history in (("mesh", True), ("edges", False)):
                draw_mesh(data, history=history).savefig(
                    args.output / f"{name}.png", dpi=160
                )


if __name__ == "__main__":
    main()
