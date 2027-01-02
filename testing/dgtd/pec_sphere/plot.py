"""Plot the fixed-spacing P1/P2 and Yee study. For adaptive runs use plot_orders."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def case_label(solver, size_mm):
    if solver.startswith("dg"):
        order = 2 if solver == "dg" else int(solver.removeprefix("dg_p"))
        return f"gprMax DGTD (P{order}, {size_mm:g} mm cap)"
    return f"gprMax FDTD ({size_mm:g} mm)"


def mesh_colors(tags):
    palettes = {"fdtd90": ("#bc855d", "#c2611c", "#8c350c"),
                "dg_p1": ("#5eaf9c", "#158674", "#005f4f"),
                "dg_p2": ("#699ec0", "#386faa", "#183e82")}
    palettes["dg"] = palettes["dg_p2"]
    used = {}
    colors = {}
    for tag in tags:
        family = tag.rsplit("_", 2)[0]
        index = used.get(family, 0)
        colors[tag] = palettes[family][index % len(palettes[family])]
        used[family] = index + 1
    return colors


def plot(folder, output):
    data = pd.read_csv(folder / "absolute_rcs.csv")
    summary = pd.read_csv(folder / "comparison.csv").set_index("case")
    back = data[(data.plane == "H-plane") & (data.angle_deg == 180)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    axes[0].plot(back.GHz, 10 * np.log10(back.Mie_m2), "k-", label="Mie theory")
    colors = mesh_colors(data.columns[4:])
    labels = {}
    for column, color in colors.items():
        solver, size, _ = column.rsplit("_", 2)
        mm = size.removesuffix("mm").replace("p", ".")
        label = case_label(solver, float(mm))
        labels[column] = label
        row = summary.loc[label]
        style = "s--" if solver == "fdtd90" else ("^:" if solver == "dg_p1" else "o-")
        (curve,) = axes[0].plot(back.GHz, 10 * np.log10(back[column]), style, ms=3, label=label, color=color)
        error = {}
        for frequency, rows in data.groupby("GHz"):
            error[frequency] = 100 * np.linalg.norm(rows[column] - rows.Mie_m2) / np.linalg.norm(rows.Mie_m2)
        rms = np.sqrt(np.mean(np.square(list(error.values()))))
        np.testing.assert_allclose(rms, row.band_RMS_relative_cut_RCS_percent, rtol=1e-9)
        axes[1].plot(error.keys(), error.values(), style, ms=3, color=curve.get_color())
        axes[2].plot(row.solve_s, rms, style[0], color=curve.get_color())
    axes[0].set(xlabel="Frequency (GHz)", ylabel="Backscatter (dBsm)")
    axes[1].set(xlabel="Frequency (GHz)", ylabel="Relative angular RCS error (%)", yscale="log")
    axes[2].set(xlabel="Stepping time (s)", ylabel="Band RMS angular RCS error (%)", xscale="log", yscale="log")
    axes[2].margins(0.22)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    fig.savefig(output / "accuracy_and_time.png", dpi=150)
    plt.close(fig)

    frequencies = sorted(data.GHz.unique())
    fig, axes = plt.subplots(
        len(frequencies), 2, squeeze=False, figsize=(11, 16), sharex=True, sharey="row", layout="constrained"
    )
    for axis_row, frequency in zip(axes, frequencies):
        for ax, plane in zip(axis_row, ("H-plane", "E-plane")):
            cut = data[(data.GHz == frequency) & (data.plane == plane)].sort_values("angle_deg")
            ax.plot(cut.angle_deg, 10 * np.log10(cut.Mie_m2), color="black", lw=1.7, label="Mie theory")
            for column, color in colors.items():
                ax.plot(
                    cut.angle_deg,
                    10 * np.log10(cut[column].clip(lower=1e-30)),
                    color=color,
                    ls="--" if column.startswith("fdtd90_") else (":" if column.startswith("dg_p1_") else "-"),
                    lw=1,
                    label=labels[column],
                )
            ax.grid(alpha=0.2)
            ax.set_title(f"{frequency:g} GHz · {plane}")
            if plane == "H-plane":
                ax.set_ylabel("RCS (dBsm)")
            if frequency == frequencies[-1]:
                ax.set_xlabel("Scattering angle (degrees)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    fig.savefig(output / "angular_rcs.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--runs", type=Path, help="Directory containing completed DGTD or FDTD sphere runs")
    parser.add_argument("--output", type=Path, help="Defaults to --runs or figures/pec_sphere")
    args = parser.parse_args()
    output = args.output or args.runs or Path("figures/pec_sphere")
    output.mkdir(exist_ok=True, parents=True)
    if args.runs:
        from testing.dgtd.pec_sphere.extract import analyze

        analyze(args.runs, output)
    else:
        plot(args.data, output)
