"""Plot the finite-box error on the same probes for each matching method."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STYLES = {
    "none": ("Whitney (none)", "#475569", "o--"),
    "compact": ("Compact", "#ca6507", "s-"),
    "broadband": ("Broadband (auto)", "#1566b0", "^-"),
    "broadband-phase": ("Broadband-phase", "#08795f", "D-"),
}


def plot(source, output):
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.1), sharex=True, sharey="row")
    for j, angle in enumerate((0, 45)):
        axes[0, j].set_title(f"{angle}° incidence", weight="bold", loc="left")
        for profile, (label, color, style) in STYLES.items():
            records = sorted(
                (float(r["cells_per_wavelength"]), float(r["upstream_residual"]),
                 float(r["phase_deg"]), float(r["transmitted_amplitude"]))
                for r in rows if r["requested"] == profile and int(r["azimuth_deg"]) == angle
            )
            n, upstream, phase, amplitude = np.array(records).T
            for axis, y in zip(axes[:, j], (100 * upstream, phase)):
                axis.plot(n, y, style, color=color, label=label, lw=1.7, ms=5, mfc="white", mew=1.4)
            rms = np.sqrt(np.mean(np.square([100 * upstream, phase, 100 * (amplitude - 1)]), axis=1))
            print(f"{angle:2} {profile:16} RMS residual (%), phase (deg), amplitude (%): {rms.round(4)}")
        axes[0, j].set_yscale("log")
        ticks = [0.3, 0.5, 1, 2, 5, 10, 20]
        axes[0, j].set_yticks(ticks, labels=[str(t) for t in ticks])
        axes[1, j].axhline(0, lw=0.7, color="#64748b")
        axes[1, j].set_xlabel("Yee cells per wavelength")
        for axis in axes[:, j]:
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.24)
            axis.set_xticks(n)
    axes[0, 0].set_ylabel("Upstream field residual (%)")
    axes[1, 0].set_ylabel("Transmission phase error (°)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False, ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.runs or folder / "results"
    output = args.output or args.runs or folder / "figures"
    output.mkdir(exist_ok=True, parents=True)
    plot(source / "comparison.csv", output / "comparison.png")
