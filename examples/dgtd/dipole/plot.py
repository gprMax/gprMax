"""Compare line and cylindrical feeds on a 50 mm dipole in DGTD, FDTD and COMSOL RF."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(path):
    values = np.loadtxt(path, delimiter=",", skiprows=1)
    f, r, x, real, imag = values.T
    z, s = r + 1j * x, real + 1j * imag
    if not np.isfinite(values).all() or not np.all(np.diff(f) > 0):
        raise ValueError(f"Expected finite samples in increasing frequency order in {path}")
    np.testing.assert_allclose(s, (z - 50) / (z + 50))
    return f / 1e9, z, s


def compare(line, volume, fdtd, comsol, output):
    f, z, s = load(comsol)
    if not np.array_equal(f, np.linspace(2, 3, 9)):
        raise ValueError("Expected nine COMSOL samples from 2 to 3 GHz at 125 MHz intervals.")
    ink, blue, orange, green = "#162e42", "#1264aa", "#c35a0a", "#007763"
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.35), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.11, top=0.76, hspace=0.39, wspace=0.25)
    fig.text(0.05, 0.928, "Feed models for a 50 mm dipole", color=ink, size=17, weight="bold")
    fig.text(
        0.05,
        0.875,
        "4 mm vacuum gap    /    0.5 mm radius    /    50 Ω reference",
        color=ink,
        size=11,
    )
    for path, solver, feed, colour, style, marker, order in [
        (line, "DGTD", "regularized line", blue, "--", "^", 3),
        (volume, "DGTD", "cylinder", orange, "-", "s", 2),
        (fdtd, "FDTD", "voxelized cylinder", "#833e9c", ":", "D", 4),
    ]:
        fd, zd, sd = load(path)
        band = (fd >= f[0]) & (fd <= f[-1])
        fd, zd, sd = fd[band], zd[band], sd[band]
        shared = np.isin(fd, f)
        if not np.array_equal(fd[shared], f):
            raise ValueError(f"{path} must include every COMSOL frequency.")
        dz, ds = abs(zd[shared] / z - 1), abs(sd[shared] - s)
        print(
            f"{solver} {feed} vs COMSOL, max relative difference in Z {dz.max():.3%} "
            f"at {f[dz.argmax()]} GHz, max absolute difference in S11 {ds.max():.6f} "
            f"at {f[ds.argmax()]} GHz"
        )
        label = f"{solver} · {feed}"
        for ax, y in zip(axes.flat, (zd.real, zd.imag, 20 * np.log10(abs(sd)))):
            ax.plot(fd, y, style, color=colour, label=label, lw=2, zorder=order)
        axes[1, 1].plot(f, ds, style, marker=marker, color=colour, lw=1.7, ms=5, mfc="white")
    for ax, y in zip(axes.flat, (z.real, z.imag, 20 * np.log10(abs(s)))):
        ax.plot(f, y, "o", color=green, label="COMSOL · cylinder", ms=7, mew=1.6, mfc="none", zorder=5)
    axes[1, 1].set_ylim(bottom=0)
    for ax, title in zip(
        axes.flat,
        (
            "Resistance (Ω)",
            "Reactance (Ω)",
            "Reflection |S₁₁| (dB)",
            r"Difference $|S_{11} - S_{11}^{\mathrm{COMSOL}}|$",
        ),
    ):
        ax.set_title(title, loc="left", color=ink, size=11, weight="bold", pad=7)
        ax.grid(axis="y", color="#d6e1e9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b9cdd8")
        ax.tick_params(colors=ink)
        ax.set_xticks(f[::2])
    for ax in axes[1]:
        ax.set_xlabel("Frequency (GHz)", color=ink)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(0.98, 0.99), frameon=False)
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(__file__).parent / "results"
    parser.add_argument("--line", type=Path, default=data / "line.csv")
    parser.add_argument("--volume", type=Path, default=data / "volume.csv")
    parser.add_argument("--fdtd", type=Path, default=data / "fdtd.csv")
    parser.add_argument("--comsol", type=Path, default=data / "comsol_1.csv")
    parser.add_argument("--output", type=Path, default=Path("dipole.png"))
    args = parser.parse_args()
    compare(args.line, args.volume, args.fdtd, args.comsol, args.output)
