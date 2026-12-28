"""Plot reflection and transmission for the matched two-port guide."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


STYLES = {
    "pmc": ("○  PMC", "#006a77", "o"),
    "resistive": ("□  5 Ω", "#ba401d", "s"),
    "foster": ("△  Foster fit", "#67429c", "^"),
    "copper": ("×  Copper", "#996207", "x"),
}


def read_port(port):
    """Keep invalid bins as gaps. The single driven channel is port 1, mode 1."""
    s = port["S"][0]
    valid = port["coefficient_valid_S"][0].astype(bool)
    valid &= port["power_wave_valid_S"][0].astype(bool) & np.isfinite(s)
    if not np.any(valid):
        raise ValueError(f"No valid power waves in {port.name}")
    return 20 * np.log10(np.abs(np.where(valid, s, np.nan)))


def draw_guide(ax):
    """Show the device and the PML on the main grid at the same scale."""
    ax.set_facecolor("#e1ebf4")
    ax.add_patch(Rectangle((8, 8), 104, 36, color="white"))
    for y in (13, 34):
        ax.add_patch(Rectangle((20, y), 80, 5, color="#435264"))
        ax.text(60, y + 2.5, "Impedance wall", ha="center", va="center", color="white", size=9)
    for x, sign, label in ((20, 1, "1"), (100, -1, "2")):
        ax.plot([x, x], [14, 38], color="#bf3814", lw=2.6)
        ax.text(x - sign * 6, 26, label, color="#bf3814", va="center", ha="center", weight="bold")
    ax.annotate("", xy=(47, 26), xytext=(23, 26), arrowprops=dict(arrowstyle="->", color="#bf3814"))
    ax.plot(60, 23, "o", color="#163e6c", ms=4)
    ax.text(60, 26, "Probe", ha="center", size=9)
    ax.text(60, 48, "Main-grid PML", ha="center", va="center", size=9)
    ax.set(xlim=(0, 120), ylim=(0, 52), aspect="equal", xlabel="x (mm)", ylabel="y (mm)")


def plot(directory, mode="TM"):
    fig, ((guide, summary), (transmission, reflection)) = plt.subplots(
        2, 2, figsize=(11, 6.6), layout="constrained"
    )
    fig.suptitle(f"{mode} guide   ·   80 mm between matched ports", weight="bold", size=15)
    draw_guide(guide)
    rows, colors = [], []
    for wall, (label, color, marker) in STYLES.items():
        path = directory / f"{mode}_{wall}.h5"
        if not path.is_file():
            continue
        with h5py.File(path) as result:
            source = result["eigenmode_ports/port1"]
            freq = source["frequency"][:] * 1e-9
            s11 = read_port(source)
            s21 = read_port(result["eigenmode_ports/port2"])
            anchors = len(source.attrs["AnchorFrequencies"])
        mid = len(freq) // 2
        rows.append((label, anchors, f"{s21[mid]:.4f}", f"{s11[mid]:.1f}"))
        colors.append(color)
        for ax, values in ((transmission, s21), (reflection, s11)):
            ax.plot(freq, values, marker=marker, color=color, ms=5, mfc="none", lw=1.6)
    if not rows:
        raise FileNotFoundError(f"No {mode} guide results in {directory}")

    summary.axis("off")
    summary.set_title(f"Fundamental mode at {freq[mid]:g} GHz", weight="bold")
    table = summary.table(
        cellText=rows, colLabels=("Wall", "Anchors", "S₂₁ (dB)", "S₁₁ (dB)"),
        cellLoc="center", bbox=(0, 0.1, 1, 0.83)
    )
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#deebf4" if row == 0 else "#f2f6fa")
        if row == 0 or col == 0:
            cell.get_text().set_weight("bold")
        if row and col == 0:
            cell.get_text().set_color(colors[row - 1])

    for ax, title, ylabel in (
        (transmission, "Transmission", "S₂₁ (dB)"),
        (reflection, "Reflection", "S₁₁ (dB)"),
    ):
        ax.set_title(title, weight="bold")
        ax.set(xlabel="Frequency (GHz)", ylabel=ylabel)
        ax.grid(alpha=0.2)
    destination = directory / ("traces.png" if mode == "TM" else "TE_traces.png")
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/matched_port_2d"))
    parser.add_argument("--mode", choices=("TE", "TM"), default="TM")
    args = parser.parse_args()
    plot(args.directory, args.mode)
