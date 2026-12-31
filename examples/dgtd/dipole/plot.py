"""Compare line and cylindrical feeds on a 50 mm dipole in DGTD, FDTD, COMSOL RF and CST."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


DATA = Path(__file__).parent / "results"


def load(path):
    values = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(5), ndmin=2)
    f, r, x, real, imag = values.T
    z, s = r + 1j * x, real + 1j * imag
    if not np.isfinite(values).all() or not np.all(np.diff(f) > 0):
        raise ValueError(f"Expected finite samples in increasing frequency order in {path}")
    np.testing.assert_allclose(s, (z - 50) / (z + 50))
    return f / 1e9, z, s


def load_cst(path):
    """Read the broadband curve and the flag for each directly solved frequency."""
    spectrum = load(path)
    solved = np.loadtxt(path, delimiter=",", skiprows=1, usecols=5)
    if not np.isin(solved, [0, 1]).all() or not solved.any():
        raise ValueError(f"Expected CST solver sample flags in {path}")
    return spectrum, np.flatnonzero(solved)


def compare(line, volume, fdtd, comsol, output, *, cst=DATA / "cst.csv"):
    f, z, s = load(comsol)
    if not np.array_equal(f, np.linspace(2, 3, 9)):
        raise ValueError("Expected nine COMSOL samples from 2 to 3 GHz at 125 MHz intervals.")
    sweep, samples = load_cst(cst)
    spectra = {"CST": sweep, "comsol": (f, z, s)}
    for key, path, solver, feed in [
        ("line", line, "DGTD", "regularized line"),
        ("volume", volume, "DGTD", "cylinder"),
        ("fdtd", fdtd, "FDTD", "voxelized cylinder"),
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
        spectra[key] = fd, zd, sd
    draw(spectra, samples, output)


def table(ax, spectra, styles):
    """List the port values at the centre of the comparison band."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Port response at 2.5 GHz", loc="left", fontsize=12, pad=8)
    xcols = [0.025, 0.595, 0.765, 0.978]
    for col, label in enumerate(["Solver and feed", "R (Ω)", "X (Ω)", "|S₁₁| (dB)"]):
        ax.text(
            xcols[col],
            0.893,
            label,
            fontsize=10.2,
            color=MUTED,
            fontweight="bold",
            ha="right" if col else "left",
        )
    for i, (key, (name, col, *_)) in enumerate(styles.items()):
        freq, imp, refl = spectra[key]
        centre = np.flatnonzero(freq == 2.5)
        if centre.size != 1:
            raise ValueError(f"Missing 2.5 GHz sample for {name}")
        j = centre[0]
        y = 0.817 - i * 0.16
        if i == 0:
            ax.axhspan(y - 0.145, y, color="#fff1f3")
        ax.axhline(y, color="#dce5eb", lw=0.8)
        ax.plot([0.006, 0.006], [y - 0.107, y - 0.04], color=col, lw=3, solid_capstyle="round")
        for k, value in enumerate(
            [
                name,
                f"{imp[j].real:.2f}",
                f"{imp[j].imag:.2f}",
                f"{20*np.log10(abs(refl[j])):.2f}".replace("-", "−"),
            ]
        ):
            ax.text(
                xcols[k],
                y - 0.077,
                value,
                ha="right" if k else "left",
                va="center",
                fontsize=10.8,
                color=RED if not i else INK,
                weight="bold" if not i else "normal",
            )
    ax.axhline(0.025, color="#dce5eb", lw=0.8)


INK = "#112C40"
MUTED = "#415a70"
RED = "#C72F4B"
STYLES = {
    "CST": ("CST · two-point port", RED, "-", 2.35, 6),
    "line": ("DGTD · line", "#155DB0", (0, (5, 3)), 2.25, 4),
    "volume": ("DGTD · cylinder", "#E08B12", "-", 2.7, 3),
    "fdtd": ("FDTD · cylinder", "#78449D", (0, (1, 1.6)), 2.25, 5),
    "comsol": ("COMSOL · cylinder", "#08795F", "none", 1.8, 7),
}


@mpl.rc_context(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)
def draw(spectra, samples, output):
    fig, axs = plt.subplots(2, 2, figsize=(12.8, 8.7))
    fig.subplots_adjust(
        left=0.075, right=0.966, bottom=0.157, top=0.793, wspace=0.198, hspace=0.472
    )
    fig.text(0.047, 0.936, "50 mm PEC dipole", fontsize=22, fontweight="bold")
    fig.text(
        0.048,
        0.896,
        "Two 23 mm rods   ·   4 × 4 mm cross section   ·   4 mm vacuum gap   ·   50 Ω reference",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.965,
        0.942,
        "CST frequency-domain sweep",
        ha="right",
        fontsize=12,
        fontweight="bold",
        color=RED,
    )
    fig.text(
        0.965,
        0.898,
        "2–3 GHz   /   adaptive tetrahedral mesh",
        ha="right",
        fontsize=10,
        color=MUTED,
    )
    axes = list(axs.flat)[:3]
    keys = []
    for key, (name, col, ls, lw, order) in STYLES.items():
        freq, imp, refl = spectra[key]
        db = 20 * np.log10(abs(refl))
        for ax, y in zip(axes, (imp.real, imp.imag, db)):
            ax.plot(
                freq,
                y,
                color=col,
                ls=ls,
                lw=lw,
                zorder=order,
                marker="o" if key == "comsol" else None,
                ms=6.7,
                mfc="none",
                mew=1.6,
            )
            if key == "CST":
                ax.plot(
                    freq[samples], y[samples], "o", ms=6.6, mec="white", mew=1.0, mfc=col, zorder=8
                )
        keys.append(
            Line2D(
                [],
                [],
                lw=lw,
                ls=ls,
                color=col,
                marker="o" if key in ("CST", "comsol") else None,
                ms=6.2,
                mew=1.5,
                mfc="none" if key == "comsol" else col,
                label=name,
            )
        )
    fig.legend(
        handles=keys,
        loc="center",
        bbox_to_anchor=(0.511, 0.852),
        ncol=5,
        frameon=False,
        fontsize=10.7,
        handlelength=2.25,
        columnspacing=1.7,
    )
    for i, (ax, title, limits, ticks) in enumerate(
        zip(
            axes,
            ["Resistance (Ω)", "Reactance (Ω)", "Reflection  |S₁₁|  (dB)"],
            [(20, 125), (-75, 125), (-24, 0)],
            [np.arange(20, 121, 20), np.arange(-50, 101, 50), np.arange(-20, 1, 5)],
        )
    ):
        ax.set_title(title, loc="left", fontsize=12, pad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#adbfcd")
        ax.tick_params(length=0, pad=6)
        ax.set_yticks(ticks)
        ax.set_ylim(*limits)
        ax.set_xticks(np.arange(2, 3.01, 0.2))
        ax.set_xlim(1.985, 3.015)
        ax.grid(axis="y", color="#dce5eb", lw=0.85)
        ax.set_axisbelow(True)
        if i == 1:
            ax.axhline(0, color="#9aafbf", lw=1.05)
        ax.set_xlabel("Frequency (GHz)", labelpad=5)
    table(axs[1, 1], spectra, STYLES)
    fig.add_artist(
        Line2D([0.048, 0.965], [0.079, 0.079], color="#cddbe4", lw=0.9, transform=fig.transFigure)
    )
    count = "six" if len(samples) == 6 else str(len(samples))
    fig.text(
        0.048,
        0.047,
        f"Red dots mark the {count} frequencies solved by CST. The red curve is its adaptive sweep.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.048,
        0.019,
        "CST uses a line port defined by two points.",
        fontsize=10,
        color=RED,
        weight="bold",
    )
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line", type=Path, default=DATA / "line.csv")
    parser.add_argument("--volume", type=Path, default=DATA / "volume.csv")
    parser.add_argument("--fdtd", type=Path, default=DATA / "fdtd.csv")
    parser.add_argument("--comsol", type=Path, default=DATA / "comsol_1.csv")
    parser.add_argument("--cst", type=Path, default=DATA / "cst.csv")
    parser.add_argument("--output", type=Path, default=Path("dipole.png"))
    args = parser.parse_args()
    compare(args.line, args.volume, args.fdtd, args.comsol, args.output, cst=args.cst)
