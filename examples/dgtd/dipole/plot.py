"""Plot impedance and reflection from two runs of the radiating dipole."""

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


def compare(line, volume, output):
    f, zl, sl = load(line)
    other, zv, sv = load(volume)
    # The mesh validity limit may shorten one record on a coarse mesh.
    f, il, iv = np.intersect1d(f, other, return_indices=True)
    if not f.size or f[0] > 2 or f[-1] < 3:
        raise ValueError("Both records must cover the 2–3 GHz comparison band.")
    zl, sl = zl[il], sl[il]
    zv, sv = zv[iv], sv[iv]
    band = (f >= 2) & (f <= 3)
    print(
        "Largest relative impedance difference over 2–3 GHz (%)",
        100 * max(abs(zl[band] / zv[band] - 1)),
    )
    print("Largest complex S11 difference over 2–3 GHz", max(abs(sl[band] - sv[band])))

    ink, blue, orange, green = "#162e42", "#1264aa", "#c35a0a", "#007763"
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.35), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.11, top=0.76, hspace=0.39, wspace=0.25)
    fig.text(0.05, 0.928, "Discrete feed on a 50 mm dipole", color=ink, size=17, weight="bold")
    fig.text(
        0.05,
        0.875,
        "4 mm vacuum gap    /    0.5 mm radius    /    50 Ω reference",
        color=ink,
        size=11,
    )
    for z, s, label, colour, style in [
        (zv, sv, "Meshed cylinder", orange, "-"),
        (zl, sl, "Regularized line", blue, "--"),
    ]:
        for ax, y in zip(axes.flat, (z.real, z.imag, 20 * np.log10(abs(s)))):
            ax.plot(f, y, style, color=colour, label=label, lw=2.1)
    axes[1, 1].plot(f, abs(sl - sv), color=green, lw=2.0)
    for ax, title in zip(
        axes.flat,
        ("Resistance (Ω)", "Reactance (Ω)", "Reflection |S₁₁| (dB)", "Complex difference |ΔS₁₁|"),
    ):
        ax.set_title(title, loc="left", color=ink, size=11, weight="bold", pad=7)
        ax.grid(axis="y", color="#d6e1e9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b9cdd8")
        ax.tick_params(colors=ink)
        ax.set_xlim(f[0], f[-1])
        ax.axvspan(2, 3, color=green, alpha=0.065, lw=0)
    for ax in axes[1]:
        ax.set_xlabel("Frequency (GHz)", color=ink)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(0.98, 0.97), frameon=False)
    fig.text(0.965, 0.87, "Shaded band   2–3 GHz", ha="right", color=green, size=10)
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("line", type=Path)
    parser.add_argument("volume", type=Path)
    parser.add_argument("--output", type=Path, default=Path("dipole.png"))
    args = parser.parse_args()
    compare(args.line, args.volume, args.output)
