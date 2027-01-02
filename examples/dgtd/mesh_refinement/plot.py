"""Show the actual P1 marks, P2 meshes and reflection of an inset-fed patch."""

import argparse
import sys
import warnings
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon, Rectangle

from examples.dgtd.mesh_refinement.inset import FREQUENCIES, metrics

RESULTS = Path(__file__).parent / "results"
INK, MUTED = "#132e49", "#47617c"
BLUE, ORANGE, GREEN = "#1e649e", "#c94606", "#00786c"
METAL, BOARD = "#c5dcec", "#fff6e6"
OUTLINE = np.array(
    [
        [-12, 14],
        [12, 14],
        [12, -5.5],
        [3.6, -5.5],
        [3.6, 1],
        [2.4, 1],
        [2.4, -20],
        [-2.4, -20],
        [-2.4, 1],
        [-3.6, 1],
        [-3.6, -5.5],
        [-12, -5.5],
    ]
)


def near_slots(points):
    """A fixed physical counting box for each slot, used only after the solve."""
    x, y, z = points.T
    return (abs(abs(x) - 3) < 1.8) & (abs(z - 1.6) < 2) & (y >= -7.5) & (y <= 3)


def extract(runs):
    data = {}
    for name in ("base", "refined"):
        with h5py.File(runs / (name + ".h5")) as f:
            dg = f["dgtd"]
            if (
                dg.attrs["order"] != 2
                or dg.attrs["time_integrator"] != "lts-ab3"
                or dg.attrs["lts_levels"] != 4
            ):
                raise ValueError("Expected the P2 inset example with four-level LTS-AB3")
            if name == "base":
                baseline = dg.attrs["mesh_sha256"]
            else:
                report = dg["mesh_refinement"]
                if report.attrs["base_mesh_sha256"] != baseline:
                    raise ValueError("The refined and original runs must share a baseline mesh")
                step = report["pass_1"]
                if not step.attrs["accepted"]:
                    raise ValueError(f"Pilot skipped refinement: {step.attrs['reason']}")
                data.update(
                    marks=step["marked_centers"][:] * 1e3,
                    targets=step["targets"][:] * 1e3,
                    eligible=step.attrs["eligible"],
                    pilot_cells=step.attrs["pilot_tetrahedra"],
                    duration_ns=(step.attrs["pilot_steps"] - 1) * step.attrs["pilot_dt"] * 1e9,
                )
            # Faces of tetrahedra on the substrate include both sides of a PEC sheet.
            vertices, tet = dg["vertices"][:] * 1e3, dg["tet"][:]
            top = np.isclose(vertices[:, 2], 1.6, atol=1e-8, rtol=0)
            adjacent = tet[top[tet].sum(axis=1) == 3]
            ids = np.unique(np.sort(adjacent[top[adjacent]].reshape(-1, 3), axis=1), axis=0)
            xy = vertices[ids, :2]
            crop = (xy.min(axis=1) < [8, 4]).all(axis=1) & (xy.max(axis=1) > [-8, -9]).all(axis=1)
            tags = dg["tri_names"].asstr()[:][dg["tri_group"][:]]
            metal = set(map(tuple, np.sort(dg["tri"][:][tags == "pec"], axis=1)))
            data[name + "_faces"] = xy[crop]
            data[name + "_pec"] = np.array([tuple(face) in metal for face in ids[crop]])
            data[name + "_slots"] = near_slots(vertices[tet].mean(axis=1)).sum()
            data[name + "_cells"] = len(tet)
            row = metrics(f)
            if not row["valid_band"]:
                warnings.warn(
                    f"{name} has a coarse mesh above {row['mesh_limit_GHz']:.3f} GHz. "
                    "Check the reflection on a finer mesh.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            data[name + "_s11"] = np.array(row["s11_real"]) + 1j * np.array(row["s11_imag"])
    return data


def panels(title, subtitle, size=(11, 5.4), count=2):
    fig, ax = plt.subplots(1, count, figsize=size)
    fig.subplots_adjust(top=0.75, bottom=0.17, left=0.066, right=0.976, wspace=0.18)
    fig.text(0.05, 0.905, title, size=18, weight="bold", color=INK)
    fig.text(0.05, 0.835, subtitle, size=11, color=MUTED)
    for panel in np.atleast_1d(ax):
        panel.tick_params(colors=INK, labelsize=9)
        panel.spines[:].set_color("#bbcad7")
    return fig, ax


def sheet(ax):
    ax.set_aspect("equal")
    ax.add_patch(Polygon(OUTLINE, facecolor=METAL, edgecolor=INK, lw=1.05))
    ax.add_patch(Rectangle((-2.4, -20), 4.8, 1.5, fc=GREEN))
    ax.set_xlabel("x (mm)", color=INK)


def draw_pilot(data, path):
    xyz = data["marks"]
    hits = near_slots(xyz)
    fig, (device, marks, edges) = panels(
        "Where does the pilot ask for refinement?",
        f"Inset-fed patch   /   P1 pilot with {data['pilot_cells']:,} tetrahedra   /   "
        f"{data['duration_ns']:.2f} ns   /   Top 1% by magnetic divergence",
        (12, 5.8),
        3,
    )
    for panel in (device, marks, edges):
        sheet(panel)
    device.set(xlim=(-22, 22), ylim=(-24, 24), ylabel="y (mm)")
    device.add_patch(Rectangle((-20, -22), 40, 44, fc=BOARD, ec="#b5a386", zorder=0))
    device.text(0, 5, "PEC patch", ha="center", color=INK, weight="bold")
    device.annotate(
        "50 Ω feed",
        xy=(1, -19.2),
        xytext=(7, -15.5),
        color=GREEN,
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color=GREEN),
    )
    device.add_patch(Rectangle((-7, -9), 14, 13, ls="--", ec=ORANGE, fill=False, lw=1.2))
    marks.set(xlim=(-14, 14), ylim=(-21, 8))
    for x in (-4.8, 1.2):
        marks.add_patch(Rectangle((x, -7.5), 3.6, 10.5, ec=ORANGE, ls="--", fill=False))
    marks.scatter(
        *xyz[:, :2].T, c=np.where(hits, ORANGE, BLUE), s=31, edgecolors="white", lw=0.55, zorder=4
    )
    marks.text(
        0, 5, f"{hits.sum()} of {len(xyz)} near slots", ha="center", color=INK, weight="bold"
    )
    edges.set(xlim=(-7, 7), ylim=(-9, 4))
    pts = data["targets"]
    edges.scatter(*pts[:, :2].T, s=19, c=ORANGE, edgecolors="white", lw=0.45, zorder=4)
    edges.text(0, 2.3, f"{pts[0,3]:.2f} mm target", color=INK, ha="center", weight="bold")
    for ax, title in zip(
        (device, marks, edges), ("Antenna and board", "Marked cell centres", "Selected edge points")
    ):
        ax.set_title(title, pad=9, color=INK, weight="bold", size=12)
    fig.text(
        0.05,
        0.04,
        "Plan view at the top of the board. The dashed boxes are drawn after the solve. "
        "The pilot receives no slot coordinates.",
        color=MUTED,
        size=10,
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


def draw_mesh(data, path):
    fig, axes = panels(
        "How the mesh changes around the inset",
        "P2 fine mesh   /   Same view of the board surface in both runs   /   Orange outlines the 1.2 mm slots",
        (11, 6.1),
    )
    for panel, name, title in zip(axes, ("base", "refined"), ("Original", "Refined")):
        colors = np.where(data[name + "_pec"], METAL, BOARD)
        panel.add_collection(
            PolyCollection(
                data[name + "_faces"], facecolors=colors, edgecolors="#375875", linewidth=0.42
            )
        )
        for x in (-3.6, 2.4):
            panel.plot([x, x, x + 1.2, x + 1.2], [-5.5, 1, 1, -5.5], c=ORANGE, lw=1.4)
        panel.set(xlim=(-8, 8), ylim=(-9, 4), xlabel="x (mm)", aspect="equal")
        panel.set_title(
            f"{title}    /    {data[name+'_slots']:,} tetrahedra near slots",
            pad=10,
            color=INK,
            weight="bold",
            size=12,
        )
    axes[0].set_ylabel("y (mm)")
    fig.text(
        0.05,
        0.035,
        f"Blue marks the conductor. Counts include both sides of the sheet. "
        f"Total tetrahedra increased from {data['base_cells']:,} to {data['refined_cells']:,}.",
        color=MUTED,
        size=10,
    )
    fig.savefig(path, dpi=165)
    plt.close(fig)


def reference_traces():
    """Return the 0.4 mm and 0.6 mm manual slot calculations on the example grid."""
    samples = np.genfromtxt(RESULTS / "reference_s11.csv", delimiter=",", names=True)
    if not np.allclose(samples["frequency_GHz"], FREQUENCIES * 1e-9):
        raise ValueError("The reference and example frequency grids differ")
    return (
        samples["reference_real"] + 1j * samples["reference_imag"],
        samples["check_real"] + 1j * samples["check_imag"],
    )


def draw_reflection(data, path):
    ref, check = reference_traces()
    freq = FREQUENCIES * 1e-9
    fig, (mag, error) = panels(
        "Reflection at the 50 Ω feed",
        "4 ns P2 records   /   The reference is a separate DGTD solve with 0.4 mm sizing on the slot edges",
        (11, 5.2),
    )
    fig.subplots_adjust(wspace=0.26, left=0.085, bottom=0.24)
    for key, label, color in (("base", "Original", BLUE), ("refined", "Refined", ORANGE)):
        s = data[key + "_s11"]
        mag.plot(freq, 20 * np.log10(abs(s)), color=color, lw=2, label=label)
        error.plot(freq, abs(s - ref), color=color, lw=2)
        for size, trace in ((0.4, ref), (0.6, check)):
            rms = np.sqrt(np.mean(abs(s - trace) ** 2))
            print(f"{label} complex S11 RMS difference to {size} mm trace: {rms:.6f}")
    mag.plot(freq, 20 * np.log10(abs(ref)), "--", color=INK, lw=1.7, label="0.4 mm reference")
    mag.set_ylabel("|S₁₁| (dB)")
    error.set_ylabel("|S₁₁ − reference|")
    error.set_ylim(bottom=0)
    for ax in (mag, error):
        ax.grid(color="#dde5eb", lw=0.7)
        ax.set(xlim=(freq.min(), freq.max()), xlabel="Frequency (GHz)")
    fig.legend(loc="lower center", ncol=3, frameon=False)
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Folder containing base.h5 and refined.h5")
    parser.add_argument("--output", type=Path, help="Override the output directory")
    args = parser.parse_args()
    if args.output is None:
        args.output = args.runs / "comparison" if args.runs else Path("figures/mesh_refinement")
    args.output.mkdir(exist_ok=True, parents=True)
    if args.runs:
        data = extract(args.runs)
        np.savez_compressed(args.output / "comparison.npz", **data)
    else:
        with np.load(RESULTS / "comparison.npz", allow_pickle=False) as archive:
            data = dict(archive)
    draw_pilot(data, args.output / "pilot.png")
    draw_mesh(data, args.output / "mesh.png")
    draw_reflection(data, args.output / "reflection.png")
